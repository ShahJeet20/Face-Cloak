"""ui/src/worker.py

QThread workers for the FaceCloak UI:
  - PipelineWorker  : drives the video loop (real or mock)
  - ScorerWorker    : throttled ProtectionScorer background thread
  - RecordingController : wraps cv2.VideoWriter for demo recording
"""

from __future__ import annotations

import os
import queue
import time
import math
import threading
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal, QMutex, QMutexLocker

# ---------------------------------------------------------------------------
# Lazy real-module imports (graceful fallback to mock)
# ---------------------------------------------------------------------------


def _try_import_pipeline():
    """Return (CloakPipeline, FrameResult) or (None, None)."""
    try:
        import sys
        import pathlib
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from video_pipeline.src.pipeline import CloakPipeline, FrameResult  # type: ignore
        return CloakPipeline, FrameResult
    except Exception:
        return None, None


def _try_import_scorer():
    """Return ProtectionScorer or None."""
    try:
        import sys
        import pathlib
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from evaluation.src.protection_score import ProtectionScorer  # type: ignore
        return ProtectionScorer
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Synthetic frame generation (mock mode)
# ---------------------------------------------------------------------------

_FRAME_COUNTER = 0
_FRAME_LOCK = threading.Lock()


def _generate_synthetic_frame(width: int = 640, height: int = 480, t: float = 0.0) -> np.ndarray:
    """Return a BGR frame with an animated oval face-like blob."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark gradient background
    for y in range(height):
        frame[y, :] = [int(20 + 15 * (y / height))] * 3

    # Pulsing oval face region
    cx, cy = width // 2, height // 2
    rx, ry = int(width * 0.18), int(height * 0.25)
    # skin tone
    color = (80, 120, 200)  # BGR approximation of skin
    cv2.ellipse(frame, (cx, cy), (rx, ry), 0, 0, 360, color, -1)

    # Simple eyes
    eye_y = cy - ry // 4
    for ex in [cx - rx // 3, cx + rx // 3]:
        cv2.circle(frame, (ex, eye_y), rx // 8, (30, 30, 60), -1)

    # Animated noise overlay (simulates perturbation activity)
    noise = np.random.randint(0, 20, (height, width, 3), dtype=np.uint8)
    frame = cv2.add(frame, noise)

    # FaceCloak watermark
    cv2.putText(frame, "FaceCloak MOCK", (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 118), 1, cv2.LINE_AA)
    return frame


def _generate_perturbation_frame(width: int = 640, height: int = 480, strength: float = 1.0) -> np.ndarray:
    """Return a visualisation of the adversarial perturbation (amplified)."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Random perturbation pattern in face region
    cx, cy = width // 2, height // 2
    rx, ry = int(width * 0.18), int(height * 0.25)
    noise = np.random.randint(0, int(60 * strength) + 1, (height, width, 3), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    for c in range(3):
        frame[:, :, c] = np.where(mask > 0, noise[:, :, c], frame[:, :, c])
    cv2.putText(frame, "Perturbation", (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 50), 1, cv2.LINE_AA)
    return frame


def _generate_cloaked_frame(raw: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Return raw frame with subtle perturbation noise applied."""
    frame = raw.copy()
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    rx, ry = int(w * 0.18), int(h * 0.25)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    noise = np.random.randint(-int(8 * strength), int(8 * strength) + 1, (h, w, 3), dtype=np.int16)
    frame_i = frame.astype(np.int16)
    frame_i += np.where(mask[:, :, None] > 0, noise, 0)
    return np.clip(frame_i, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Lightweight FrameResult stand-in for mock mode
# ---------------------------------------------------------------------------

@dataclass
class _MockFrameResult:
    raw_frame: np.ndarray
    amplified_perturbation: Optional[np.ndarray]
    cloaked_frame: np.ndarray
    metrics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PipelineWorker
# ---------------------------------------------------------------------------

class PipelineWorker(QThread):
    """Video pipeline thread.

    Signals
    -------
    frame_ready(raw, amp, cloaked, metrics)
        Emitted each processed frame.  ``amp`` may be None when
        ``compute_amplified`` is False.
    fps_updated(float)
        Emitted ~once per second with rolling FPS.
    """

    frame_ready = Signal(object, object, object, dict)   # raw, amp, cloaked, metrics
    fps_updated = Signal(float)

    def __init__(
        self,
        mock: bool = False,
        no_vcam: bool = False,
        perturbation_path: Optional[str] = None,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: float = 30.0,
        strength: float = 1.0,
        mode: str = "mesh",
        anti_flicker: bool = True,
        max_faces: int = 1,
        adaptive_blend: bool = True,
        async_capture: bool = True,
        generator_path: Optional[str] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._mock = mock
        self._no_vcam = no_vcam
        self._perturbation_path = perturbation_path
        self._generator_path = generator_path
        self._camera_index = camera_index
        self._width = width
        self._height = height
        self._target_fps = target_fps
        self._strength = strength
        self._mode = mode if mode in ("bbox", "mesh") else "mesh"
        self._anti_flicker = bool(anti_flicker)
        self._max_faces = max(1, min(4, int(max_faces)))
        self._adaptive_blend = bool(adaptive_blend)
        self._async_capture = bool(async_capture)
        self._pending_mode: Optional[str] = None
        self._pending_max_faces: Optional[int] = None
        self._pending_async_capture: Optional[bool] = None
        self._pending_cloak_source: Optional[str] = None

        self._mutex = QMutex()
        self._enabled = True
        self._running = False
        self._t = 0.0  # mock time counter

        # Real pipeline (lazy)
        self._pipeline = None

    # ------------------------------------------------------------------
    # Control interface (thread-safe)
    # ------------------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        with QMutexLocker(self._mutex):
            self._enabled = enabled
        if self._pipeline is not None:
            try:
                self._pipeline.set_enabled(enabled)
            except Exception:
                pass

    def set_strength(self, strength: float) -> None:
        with QMutexLocker(self._mutex):
            self._strength = strength
        if self._pipeline is not None:
            try:
                self._pipeline.set_strength(strength)
            except Exception:
                pass

    def set_anti_flicker(self, enabled: bool) -> None:
        with QMutexLocker(self._mutex):
            self._anti_flicker = bool(enabled)
        if self._pipeline is not None:
            try:
                self._pipeline.set_anti_flicker(bool(enabled))
            except Exception:
                pass

    def set_mode(self, mode: str) -> None:
        if mode not in ("bbox", "mesh"):
            return
        with QMutexLocker(self._mutex):
            if mode != self._mode:
                self._mode = mode
                self._pending_mode = mode

    def set_max_faces(self, max_faces: int) -> None:
        clamped = max(1, min(4, int(max_faces)))
        with QMutexLocker(self._mutex):
            if clamped != self._max_faces:
                self._max_faces = clamped
                self._pending_max_faces = clamped

    def set_adaptive_blend(self, enabled: bool) -> None:
        with QMutexLocker(self._mutex):
            self._adaptive_blend = bool(enabled)
        if self._pipeline is not None:
            try:
                self._pipeline.set_adaptive_blend(bool(enabled))
            except Exception:
                pass

    def set_async_capture(self, enabled: bool) -> None:
        with QMutexLocker(self._mutex):
            val = bool(enabled)
            if val != self._async_capture:
                self._async_capture = val
                self._pending_async_capture = val

    def set_cloak_source(self, path: Optional[str]) -> None:
        if not path:
            return
        with QMutexLocker(self._mutex):
            if path.lower().endswith((".onnx", ".pt")):
                self._generator_path = path
            else:
                self._perturbation_path = path
                self._generator_path = None
            self._pending_cloak_source = path

    def toggle_enabled(self) -> None:
        with QMutexLocker(self._mutex):
            self._enabled = not self._enabled
        if self._pipeline is not None:
            try:
                self._pipeline.toggle_enabled()
            except Exception:
                pass

    @property
    def enabled(self) -> bool:
        with QMutexLocker(self._mutex):
            return self._enabled

    # ------------------------------------------------------------------
    # Thread body
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._running = True
        frame_interval = 1.0 / self._target_fps

        if self._mock:
            self._run_mock(frame_interval)
        else:
            self._run_real(frame_interval)

    def _run_mock(self, frame_interval: float) -> None:
        """Generate synthetic frames at target FPS."""
        t = 0.0
        fps_frames = 0
        fps_tick = time.perf_counter()
        frame_tick = time.perf_counter()

        while self._running:
            now = time.perf_counter()
            elapsed = now - frame_tick
            if elapsed < frame_interval:
                remaining = frame_interval - elapsed
                self.msleep(int(remaining * 1000 * 0.8))
                continue
            frame_tick = now

            with QMutexLocker(self._mutex):
                enabled = self._enabled
                strength = self._strength

            raw = _generate_synthetic_frame(self._width, self._height, t)

            if enabled:
                amp = _generate_perturbation_frame(self._width, self._height, strength)
                cloaked = _generate_cloaked_frame(raw, strength)
            else:
                amp = np.zeros_like(raw)
                cloaked = raw.copy()

            # Simulate timing metrics
            metrics = {
                "fps": 0.0,  # filled below
                "det_ms": 8.0 + 2.0 * math.sin(t),
                "app_ms": 3.0 + math.sin(t * 0.7),
                "vcam_ms": 0.0,
                "total_ms": 11.0 + 2.0 * math.sin(t * 0.5),
                "face_count": 1,
            }

            self.frame_ready.emit(raw, amp, cloaked, metrics)
            fps_frames += 1
            t += frame_interval

            # FPS telemetry
            if now - fps_tick >= 1.0:
                fps = fps_frames / (now - fps_tick)
                self.fps_updated.emit(fps)
                fps_frames = 0
                fps_tick = now

    def _run_real(self, frame_interval: float) -> None:
        """Drive the real CloakPipeline."""
        CloakPipeline, _FrameResult = _try_import_pipeline()
        if CloakPipeline is None:
            # Fallback to mock silently
            self._mock = True
            self._run_mock(frame_interval)
            return

        from video_pipeline.src.face_tracker import FaceTracker  # type: ignore

        with QMutexLocker(self._mutex):
            mode = self._mode
            anti_flicker = self._anti_flicker
            strength = self._strength
            enabled = self._enabled
            max_faces = self._max_faces
            adaptive_blend = self._adaptive_blend
            async_capture = self._async_capture
            generator_path = self._generator_path

        pert_kwargs: dict = {}
        if self._perturbation_path and os.path.isfile(self._perturbation_path):
            pert_kwargs["perturbation_path"] = self._perturbation_path
        else:
            pert_kwargs["perturbation_array"] = np.zeros((160, 160, 3), dtype=np.float32)

        if generator_path and os.path.isfile(generator_path):
            pert_kwargs["generator_path"] = generator_path

        try:
            self._pipeline = CloakPipeline(
                camera_index=self._camera_index,
                width=self._width,
                height=self._height,
                fps=max(1, int(round(self._target_fps))),
                no_vcam=self._no_vcam,
                strength=strength,
                enabled=enabled,
                mode=mode,
                anti_flicker=anti_flicker,
                max_faces=max_faces,
                adaptive_blend=adaptive_blend,
                async_capture=async_capture,
                **pert_kwargs,
            )
            self._pipeline.open()
        except Exception as exc:
            if mode == "mesh":
                try:
                    self._pipeline = CloakPipeline(
                        camera_index=self._camera_index,
                        width=self._width,
                        height=self._height,
                        fps=max(1, int(round(self._target_fps))),
                        no_vcam=self._no_vcam,
                        strength=strength,
                        enabled=enabled,
                        mode="bbox",
                        anti_flicker=anti_flicker,
                        max_faces=max_faces,
                        adaptive_blend=adaptive_blend,
                        async_capture=async_capture,
                        **pert_kwargs,
                    )
                    self._pipeline.open()
                    print(f"[PipelineWorker] Mesh mode unavailable ({exc}); running bbox mode.")
                except Exception as bbox_exc:
                    print(
                        f"[PipelineWorker] Failed to start CloakPipeline: {bbox_exc}. Falling back to mock."
                    )
                    self._mock = True
                    self._run_mock(frame_interval)
                    return
            else:
                print(f"[PipelineWorker] Failed to start CloakPipeline: {exc}. Falling back to mock.")
                self._mock = True
                self._run_mock(frame_interval)
                return

        fps_frames = 0
        fps_tick = time.perf_counter()
        frame_tick = time.perf_counter()

        try:
            while self._running:
                now = time.perf_counter()
                elapsed = now - frame_tick
                if elapsed < frame_interval:
                    self.msleep(max(1, int((frame_interval - elapsed) * 800)))
                    continue
                frame_tick = now

                with QMutexLocker(self._mutex):
                    new_mode = self._pending_mode
                    new_max_faces = self._pending_max_faces
                    new_async = self._pending_async_capture
                    new_source = self._pending_cloak_source
                    cur_mode = self._mode
                    cur_max_faces = self._max_faces
                    self._pending_mode = None
                    self._pending_max_faces = None
                    self._pending_async_capture = None
                    self._pending_cloak_source = None

                if (new_mode is not None or new_max_faces is not None) and self._pipeline is not None:
                    try:
                        new_tracker = FaceTracker(mode=cur_mode, max_faces=cur_max_faces)
                        old_tracker = self._pipeline.tracker
                        self._pipeline.tracker = new_tracker
                        self._pipeline.max_faces = cur_max_faces
                        old_tracker.close()
                    except Exception as exc:
                        print(f"[PipelineWorker] Failed to update tracker ({cur_mode}, {cur_max_faces}): {exc}")

                if new_async is not None and self._pipeline is not None:
                    try:
                        from video_pipeline.src.pipeline import ThreadedCamera  # type: ignore

                        self._pipeline.async_capture = bool(new_async)
                        if new_async and self._pipeline._cap is not None:
                            if self._pipeline._threaded_cam is None:
                                self._pipeline._threaded_cam = ThreadedCamera(self._pipeline._cap).start()
                        elif not new_async and self._pipeline._threaded_cam is not None:
                            self._pipeline._threaded_cam.stop()
                            self._pipeline._threaded_cam = None
                    except Exception as exc:
                        print(f"[PipelineWorker] Failed to toggle async capture: {exc}")

                if new_source is not None and self._pipeline is not None:
                    try:
                        if new_source.lower().endswith((".onnx", ".pt")):
                            from video_pipeline.src.pipeline import LiveGeneratorBackend  # type: ignore

                            self._pipeline._generator = LiveGeneratorBackend(new_source)
                            self._pipeline.generator_path = new_source
                        else:
                            self._pipeline._generator = None
                            self._pipeline.generator_path = None
                            self._pipeline.update_perturbation(new_source)
                    except Exception as exc:
                        print(f"[PipelineWorker] Failed to switch cloak source '{new_source}': {exc}")

                result = self._pipeline.process_frame(compute_amplified=True)
                if result is None:
                    self.msleep(5)
                    continue

                metrics = {}
                if hasattr(result, "metrics") and result.metrics is not None:
                    m = result.metrics
                    metrics = {
                        "fps": getattr(m, "fps", 0.0),
                        "det_ms": getattr(m, "detect_ms", getattr(m, "det_ms", 0.0)),
                        "app_ms": getattr(m, "apply_ms", getattr(m, "app_ms", 0.0)),
                        "vcam_ms": getattr(m, "vcam_ms", 0.0),
                        "total_ms": getattr(m, "total_ms", 0.0),
                        "face_count": getattr(
                            m, "face_count", 1 if getattr(m, "face_detected", False) else 0
                        ),
                    }

                self.frame_ready.emit(
                    result.raw_frame,
                    result.amplified_perturbation,
                    result.cloaked_frame,
                    metrics,
                )

                fps_frames += 1
                if now - fps_tick >= 1.0:
                    fps = fps_frames / (now - fps_tick)
                    self.fps_updated.emit(fps)
                    fps_frames = 0
                    fps_tick = now
        finally:
            if self._pipeline is not None:
                try:
                    self._pipeline.close()
                except Exception:
                    pass

    def stop(self) -> None:
        self._running = False
        self.wait(3000)


# ---------------------------------------------------------------------------
# ScorerWorker
# ---------------------------------------------------------------------------

class ScorerWorker(QThread):
    """Throttled ProtectionScorer background thread.

    Accepts frames via ``submit_frame()`` (non-blocking, drops if busy).
    Emits ``score_ready`` with a dict:
      cosine_similarity, protection_score, is_protected, inference_ms, ssim
    """

    score_ready = Signal(dict)

    def __init__(
        self,
        mock: bool = False,
        throttle_frames: int = 8,
        parent=None,
    ):
        super().__init__(parent)
        self._mock = mock
        self._throttle = throttle_frames
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._running = False
        self._frame_count = 0
        self._scorer = None

        # Mock state: simulate cloak effect
        self._mock_cloak_enabled = True
        self._mock_t = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit_frame(self, raw: np.ndarray, cloaked: np.ndarray, cloak_enabled: bool) -> None:
        """Non-blocking submit. Drops frame if worker is busy."""
        self._frame_count += 1
        if self._frame_count % self._throttle != 0:
            return
        self._mock_cloak_enabled = cloak_enabled
        try:
            self._queue.put_nowait((raw.copy(), cloaked.copy(), cloak_enabled))
        except queue.Full:
            pass  # Drop frame — scorer is still computing

    # ------------------------------------------------------------------
    # Thread body
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._running = True

        if not self._mock:
            ScorerClass = _try_import_scorer()
            if ScorerClass is not None:
                try:
                    self._scorer = ScorerClass()
                    self._has_reference = False
                except Exception:
                    self._scorer = None
            else:
                self._scorer = None

        while self._running:
            try:
                raw, cloaked, cloak_enabled = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if self._mock or self._scorer is None:
                result = self._mock_score(cloak_enabled)
            else:
                result = self._real_score(raw, cloaked)

            self.score_ready.emit(result)

    def _mock_score(self, cloak_enabled: bool) -> dict:
        """Simulate a realistic score trajectory."""
        self._mock_t += self._throttle / 30.0  # advance mock time
        if cloak_enabled:
            # Cosine similarity decays from 0.85 → 0.12 over ~5 s
            decay = max(0.12, 0.85 - 0.73 * min(1.0, self._mock_t / 5.0))
            # Add slight oscillation
            decay += 0.03 * math.sin(self._mock_t * 2.1)
            decay = max(0.0, min(1.0, decay))
        else:
            # Similarity recovers toward 0.85 when cloak is off
            decay = min(0.85, 0.12 + 0.73 * min(1.0, self._mock_t / 3.0))
            decay = max(0.0, min(1.0, decay))

        protection = max(0.0, min(100.0, (1.0 - decay) * 100.0))
        ssim_val = max(0.0, min(1.0, 1.0 - 0.15 * min(1.0, self._mock_t / 5.0))) if cloak_enabled else 1.0

        return {
            "cosine_similarity": round(decay, 4),
            "protection_score": round(protection, 1),
            "is_protected": decay < 0.60,
            "inference_ms": round(12.0 + 2.0 * math.sin(self._mock_t), 1),
            "ssim": round(ssim_val, 4),
        }

    def _real_score(self, raw: np.ndarray, cloaked: np.ndarray) -> dict:
        """Run the real ProtectionScorer."""
        try:
            if not getattr(self, "_has_reference", False):
                self._scorer.set_reference_frame(raw, face_bbox=None)
                self._has_reference = True

            result = self._scorer.score(
                cloaked,
                clean_frame_bgr=raw,
                face_bbox=None,
                compute_ssim_score=True,
            )
            ssim_val = getattr(result, "ssim", None)
            return {
                "cosine_similarity": float(result.cosine_similarity),
                "protection_score": float(result.protection_score),
                "is_protected": bool(result.is_protected),
                "inference_ms": float(result.inference_ms),
                "ssim": float(ssim_val) if ssim_val is not None else 1.0,
            }
        except Exception as exc:
            print(f"[ScorerWorker] score() error: {exc}")
            return {
                "cosine_similarity": 0.5,
                "protection_score": 50.0,
                "is_protected": False,
                "inference_ms": 0.0,
                "ssim": 1.0,
            }

    def reset_mock_timer(self) -> None:
        """Reset the mock timeline (call when cloak is toggled)."""
        self._mock_t = 0.0

    def stop(self) -> None:
        self._running = False
        self.wait(2000)


# ---------------------------------------------------------------------------
# RecordingController
# ---------------------------------------------------------------------------

class RecordingController:
    """Wraps cv2.VideoWriter for demo recording.

    Saves a 3-panel composite (Raw | Perturbation | Cloaked) to
    ``ui/recordings/demo_backup.mp4``.
    """

    def __init__(self, output_path: str = "ui/recordings/demo_backup.mp4",
                 fps: float = 30.0, panel_size: tuple[int, int] = (320, 240)):
        self._output_path = output_path
        self._fps = fps
        self._panel_w, self._panel_h = panel_size
        self._writer: Optional[cv2.VideoWriter] = None
        self._recording = False

    @property
    def recording(self) -> bool:
        return self._recording

    def toggle(self) -> bool:
        """Toggle recording. Returns new state."""
        if self._recording:
            self.stop()
        else:
            self.start()
        return self._recording

    def start(self) -> None:
        os.makedirs(os.path.dirname(self._output_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        composite_w = self._panel_w * 3
        self._writer = cv2.VideoWriter(
            self._output_path, fourcc, self._fps, (composite_w, self._panel_h)
        )
        self._recording = True
        print(f"[RecordingController] Recording → {self._output_path}")

    def stop(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self._recording = False
        print(f"[RecordingController] Recording stopped → {self._output_path}")

    def write_frame(
        self,
        raw: np.ndarray,
        amp: Optional[np.ndarray],
        cloaked: np.ndarray,
    ) -> None:
        """Composite 3 panels and write one frame."""
        if not self._recording or self._writer is None:
            return
        pw, ph = self._panel_w, self._panel_h
        p_raw = cv2.resize(raw, (pw, ph))
        p_amp = cv2.resize(amp if amp is not None else np.zeros_like(raw), (pw, ph))
        p_cloak = cv2.resize(cloaked, (pw, ph))
        composite = np.concatenate([p_raw, p_amp, p_cloak], axis=1)
        self._writer.write(composite)

    def release(self) -> None:
        self.stop()
