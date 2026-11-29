"""Core real-time adversarial face-cloaking pipeline and telemetry."""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, Optional, Tuple, Union

import cv2
import numpy as np

from .camera import ThreadedCamera
from .face_tracker import BBox, FaceRegion, FaceTracker
from .perturbation import LiveGeneratorBackend, PerturbationApplier, load_perturbation
from .virtual_cam import VirtualCameraOutput


@dataclass(slots=True)
class PipelineMetrics:
    """Real measured runtime telemetry for a single processed frame."""

    fps: float
    capture_ms: float
    detect_ms: float
    apply_ms: float
    vcam_ms: float
    total_ms: float
    avg_capture_ms: float
    avg_detect_ms: float
    avg_apply_ms: float
    avg_vcam_ms: float
    avg_total_ms: float
    face_detected: bool
    face_bbox: Optional[BBox]
    enabled: bool
    strength: float
    face_count: int = 0
    face_bboxes: Tuple[BBox, ...] = ()
    face_track_ids: Tuple[int, ...] = ()
    face_strengths: Tuple[float, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def format_summary(self, use_rolling: bool = True) -> str:
        """Return a concise one-line telemetry summary for terminal logging."""
        state = "ON" if self.enabled else "OFF"
        cap = self.avg_capture_ms if use_rolling else self.capture_ms
        det = self.avg_detect_ms if use_rolling else self.detect_ms
        app = self.avg_apply_ms if use_rolling else self.apply_ms
        vcam = self.avg_vcam_ms if use_rolling else self.vcam_ms
        tot = self.avg_total_ms if use_rolling else self.total_ms
        return (
            f"[Cloak {state} | str={self.strength:.2f} | faces={self.face_count}] "
            f"FPS: {self.fps:5.1f} | "
            f"cap: {cap:5.2f}ms | det: {det:5.2f}ms | "
            f"app: {app:5.2f}ms | vcam: {vcam:5.2f}ms | total: {tot:5.2f}ms"
        )


@dataclass(slots=True)
class FrameResult:
    """Output bundle returned by ``CloakPipeline.process_frame()`` for UI & vcam."""

    raw_frame: np.ndarray
    amplified_perturbation: Optional[np.ndarray]
    cloaked_frame: np.ndarray
    metrics: PipelineMetrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_frame": self.raw_frame,
            "amplified_perturbation": self.amplified_perturbation,
            "cloaked_frame": self.cloaked_frame,
            "metrics": self.metrics.to_dict(),
        }

    def __getitem__(self, key: str) -> Any:
        if key in ("raw_frame", "amplified_perturbation", "cloaked_frame", "metrics"):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> Tuple[str, ...]:
        return ("raw_frame", "amplified_perturbation", "cloaked_frame", "metrics")

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())


class _RollingTelemetry:
    """Tracks real wall-clock FPS and rolling stage latencies."""

    def __init__(self, window_size: int = 30) -> None:
        self._timestamps: Deque[float] = deque(maxlen=max(2, window_size))
        self._capture_ms: Deque[float] = deque(maxlen=window_size)
        self._detect_ms: Deque[float] = deque(maxlen=window_size)
        self._apply_ms: Deque[float] = deque(maxlen=window_size)
        self._vcam_ms: Deque[float] = deque(maxlen=window_size)
        self._total_ms: Deque[float] = deque(maxlen=window_size)

    def record(
        self,
        now: float,
        capture_ms: float,
        detect_ms: float,
        apply_ms: float,
        vcam_ms: float,
        total_ms: float,
    ) -> Tuple[float, float, float, float, float, float]:
        self._timestamps.append(now)
        self._capture_ms.append(capture_ms)
        self._detect_ms.append(detect_ms)
        self._apply_ms.append(apply_ms)
        self._vcam_ms.append(vcam_ms)
        self._total_ms.append(total_ms)

        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            fps = (len(self._timestamps) - 1) / elapsed if elapsed > 0.0 else 0.0
        else:
            fps = 0.0

        n = float(len(self._capture_ms))
        return (
            fps,
            sum(self._capture_ms) / n,
            sum(self._detect_ms) / n,
            sum(self._apply_ms) / n,
            sum(self._vcam_ms) / n,
            sum(self._total_ms) / n,
        )


class CloakPipeline:
    """End-to-end real-time adversarial face-cloaking pipeline.

    Designed to run standalone (via ``main.py``) or be embedded directly inside
    Person 4's UI loop by calling ``process_frame()`` and updating ``enabled``
    and ``strength`` safely across threads.
    """

    def __init__(
        self,
        perturbation_path: Optional[Union[str, Path]] = None,
        perturbation_array: Optional[np.ndarray] = None,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        strength: float = 1.0,
        enabled: bool = True,
        ema_alpha: float = 0.35,
        base_epsilon: float = 6.0,
        min_strength: float = 0.0,
        max_strength: float = 2.0,
        no_vcam: bool = False,
        mode: str = "bbox",
        anti_flicker: bool = False,
        temporal_alpha: float = 0.80,
        max_faces: int = 1,
        adaptive_blend: bool = False,
        async_capture: bool = False,
        auto_boost: bool = False,
        auto_boost_threshold: float = 0.50,
        auto_boost_max_strength: float = 1.50,
        generator_path: Optional[Union[str, Path]] = None,
        generator_backend: Optional[Any] = None,
        use_camera: bool = True,
        telemetry_window: int = 30,
        detect_max_width: int = 320,
        tracker: Optional[FaceTracker] = None,
        applier: Optional[PerturbationApplier] = None,
        vcam: Optional[VirtualCameraOutput] = None,
        capture: Optional[Any] = None,
    ) -> None:
        if generator_backend is not None:
            self.generator: Optional[Any] = generator_backend
        elif generator_path is not None:
            self.generator = LiveGeneratorBackend(generator_path)
        else:
            self.generator = None

        if applier is None:
            if perturbation_array is not None:
                applier = PerturbationApplier(
                    perturbation_bgr=perturbation_array,
                    strength=strength,
                    enabled=enabled,
                    base_epsilon=base_epsilon,
                    min_strength=min_strength,
                    max_strength=max_strength,
                    anti_flicker=anti_flicker,
                    temporal_alpha=temporal_alpha,
                    adaptive_blend=adaptive_blend,
                    auto_boost=auto_boost,
                    auto_boost_threshold=auto_boost_threshold,
                    auto_boost_max_strength=auto_boost_max_strength,
                )
            elif perturbation_path is not None:
                applier = PerturbationApplier.from_file(
                    perturbation_path,
                    input_color_space="RGB",
                    strength=strength,
                    enabled=enabled,
                    base_epsilon=base_epsilon,
                    min_strength=min_strength,
                    max_strength=max_strength,
                    anti_flicker=anti_flicker,
                    temporal_alpha=temporal_alpha,
                    adaptive_blend=adaptive_blend,
                    auto_boost=auto_boost,
                    auto_boost_threshold=auto_boost_threshold,
                    auto_boost_max_strength=auto_boost_max_strength,
                )
            elif self.generator is not None:
                applier = PerturbationApplier(
                    perturbation_bgr=np.zeros((160, 160, 3), dtype=np.float32),
                    strength=strength,
                    enabled=enabled,
                    base_epsilon=base_epsilon,
                    min_strength=min_strength,
                    max_strength=max_strength,
                    anti_flicker=anti_flicker,
                    temporal_alpha=temporal_alpha,
                    adaptive_blend=adaptive_blend,
                    auto_boost=auto_boost,
                    auto_boost_threshold=auto_boost_threshold,
                    auto_boost_max_strength=auto_boost_max_strength,
                )
            else:
                raise ValueError(
                    "Provide either 'perturbation_path', 'perturbation_array', 'generator_path', or 'applier'."
                )

        self.camera_index = int(camera_index)
        self.width = int(width)
        self.height = int(height)
        self.target_fps = int(fps)
        self.use_camera = bool(use_camera)
        self.async_capture = bool(async_capture)

        self.tracker = (
            tracker
            if tracker is not None
            else FaceTracker(
                mode=mode,
                ema_alpha=ema_alpha,
                detect_max_width=detect_max_width,
                max_faces=max_faces,
            )
        )
        self.applier = applier
        self.vcam = (
            vcam
            if vcam is not None
            else VirtualCameraOutput(
                width=self.width,
                height=self.height,
                fps=self.target_fps,
                enabled=not no_vcam,
            )
        )

        self._capture: Optional[Any] = capture
        self._owns_capture: bool = capture is None
        self._threaded_cam: Optional[ThreadedCamera] = None
        self._telemetry = _RollingTelemetry(window_size=telemetry_window)
        self._is_open = False

    # --- Thread-safe controls for Person 4's UI ---

    @property
    def enabled(self) -> bool:
        return self.applier.enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.applier.enabled = value

    def set_enabled(self, value: bool) -> None:
        self.applier.enabled = value

    def toggle_enabled(self) -> bool:
        return self.applier.toggle_enabled()

    @property
    def strength(self) -> float:
        return self.applier.strength

    @strength.setter
    def strength(self, value: float) -> None:
        self.applier.strength = value

    def set_strength(self, value: float) -> None:
        self.applier.strength = value

    @property
    def anti_flicker(self) -> bool:
        return self.applier.anti_flicker

    @anti_flicker.setter
    def anti_flicker(self, value: bool) -> None:
        self.applier.anti_flicker = value

    def set_anti_flicker(self, value: bool) -> None:
        self.applier.anti_flicker = value

    @property
    def adaptive_blend(self) -> bool:
        return self.applier.adaptive_blend

    @adaptive_blend.setter
    def adaptive_blend(self, value: bool) -> None:
        self.applier.adaptive_blend = value

    def set_adaptive_blend(self, value: bool) -> None:
        self.applier.adaptive_blend = value

    @property
    def auto_boost(self) -> bool:
        return self.applier.auto_boost

    @auto_boost.setter
    def auto_boost(self, value: bool) -> None:
        self.applier.auto_boost = value

    def set_auto_boost(self, value: bool) -> None:
        self.applier.set_auto_boost(value)

    def update_face_similarity(self, track_id: int, similarity: float) -> float:
        return self.applier.update_face_similarity(track_id, similarity)

    def get_face_strengths(self) -> Dict[int, float]:
        return self.applier.get_face_strengths()

    def update_perturbation(
        self,
        perturbation_or_path: Union[np.ndarray, str, Path],
        input_color_space: str = "RGB",
    ) -> None:
        """Hot-swap the perturbation tensor from disk or memory (thread-safe)."""
        if isinstance(perturbation_or_path, (str, Path)):
            self.applier.reload_from_file(perturbation_or_path, input_color_space=input_color_space)
        else:
            self.applier.set_perturbation(perturbation_or_path, input_color_space=input_color_space)

    # --- Lifecycle ---

    def _open_webcam(self) -> Any:
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Failed to open webcam at index {self.camera_index}. "
                "Check that the camera is connected and not in use by another app."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def open(self) -> None:
        """Open webcam capture (if enabled) and virtual camera output."""
        if self._is_open:
            return

        if self.use_camera and self._capture is None:
            self._capture = self._open_webcam()
            actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if actual_w > 0 and actual_h > 0:
                self.width = actual_w
                self.height = actual_h
                self.vcam.width = actual_w
                self.vcam.height = actual_h

        if self.async_capture and self._capture is not None and self._threaded_cam is None:
            self._threaded_cam = ThreadedCamera(
                capture=self._capture,
                owns_capture=self._owns_capture,
            ).start()

        self.vcam.open()
        self._is_open = True

    def close(self) -> None:
        """Release webcam, background capture thread, virtual camera, and tracker."""
        if self._threaded_cam is not None:
            self._threaded_cam.release()
            self._threaded_cam = None
            if self._owns_capture:
                self._capture = None
        elif self._capture is not None and self._owns_capture:
            self._capture.release()
            self._capture = None
        self.vcam.close()
        self.tracker.close()
        self._is_open = False

    def __enter__(self) -> "CloakPipeline":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # --- Frame Processing ---

    def process_frame(
        self,
        frame: Optional[np.ndarray] = None,
        compute_amplified: bool = True,
    ) -> FrameResult:
        """Capture (if ``frame`` is None), detect faces, apply cloak, and stream to vcam."""
        t_total_start = time.perf_counter()

        # 1. Capture stage
        if frame is None:
            t_cap_start = time.perf_counter()
            if self._threaded_cam is not None:
                ok, captured = self._threaded_cam.read(timeout=2.0)
            elif self._capture is not None:
                ok, captured = self._capture.read()
            else:
                raise RuntimeError("Pipeline camera is not open. Call open() or pass a frame.")
            if not ok or captured is None:
                raise RuntimeError("Failed to read frame from webcam.")
            raw_frame = captured
            capture_ms = (time.perf_counter() - t_cap_start) * 1000.0
        else:
            raw_frame = frame
            capture_ms = 0.0

        # 2. Face detection + per-face temporal smoothing stage
        t_det_start = time.perf_counter()
        if hasattr(self.tracker, "update_many"):
            regions = self.tracker.update_many(raw_frame)
        else:
            single = self.tracker.update(raw_frame)
            regions = [single] if single is not None else []
        detect_ms = (time.perf_counter() - t_det_start) * 1000.0

        primary_bbox = regions[0].bbox if regions else None

        # 3. Optional live generator + perturbation application stage
        t_app_start = time.perf_counter()
        per_face_perts: Optional[list[Optional[np.ndarray]]] = None
        if self.generator is not None and regions and self.applier.enabled and self.applier.strength > 0.0:
            frame_h, frame_w = raw_frame.shape[:2]
            valid_indices: list[int] = []
            valid_rois: list[np.ndarray] = []
            per_face_perts = [None] * len(regions)
            for idx, reg in enumerate(regions):
                rx, ry, rw, rh = reg.bbox
                x1 = max(0, rx)
                y1 = max(0, ry)
                x2 = min(frame_w, rx + rw)
                y2 = min(frame_h, ry + rh)
                if x2 > x1 and y2 > y1:
                    valid_indices.append(idx)
                    valid_rois.append(raw_frame[y1:y2, x1:x2])

            if valid_rois:
                if len(valid_rois) > 1 and hasattr(self.generator, "generate_batch_bgr"):
                    gen_outs = self.generator.generate_batch_bgr(valid_rois)
                else:
                    gen_outs = [self.generator.generate_bgr(roi) for roi in valid_rois]
                for idx, g_out in zip(valid_indices, gen_outs):
                    per_face_perts[idx] = g_out

        cloaked_frame, amplified_pert = self.applier.apply_many(
            raw_frame,
            regions,
            compute_amplified=compute_amplified,
            per_face_perturbations=per_face_perts,
        )
        apply_ms = (time.perf_counter() - t_app_start) * 1000.0

        # 4. Virtual camera output stage
        if self.vcam.enabled:
            t_vcam_start = time.perf_counter()
            self.vcam.send(cloaked_frame)
            vcam_ms = (time.perf_counter() - t_vcam_start) * 1000.0
        else:
            vcam_ms = 0.0

        now = time.perf_counter()
        total_ms = (now - t_total_start) * 1000.0

        fps, avg_cap, avg_det, avg_app, avg_vcam, avg_tot = self._telemetry.record(
            now=now,
            capture_ms=capture_ms,
            detect_ms=detect_ms,
            apply_ms=apply_ms,
            vcam_ms=vcam_ms,
            total_ms=total_ms,
        )

        metrics = PipelineMetrics(
            fps=fps,
            capture_ms=capture_ms,
            detect_ms=detect_ms,
            apply_ms=apply_ms,
            vcam_ms=vcam_ms,
            total_ms=total_ms,
            avg_capture_ms=avg_cap,
            avg_detect_ms=avg_det,
            avg_apply_ms=avg_app,
            avg_vcam_ms=avg_vcam,
            avg_total_ms=avg_tot,
            face_detected=bool(regions),
            face_bbox=primary_bbox,
            enabled=self.applier.enabled,
            strength=self.applier.strength,
            face_count=len(regions),
            face_bboxes=tuple(r.bbox for r in regions),
            face_track_ids=tuple(r.track_id for r in regions),
            face_strengths=tuple(self.applier.get_face_strength(r.track_id) for r in regions),
        )

        return FrameResult(
            raw_frame=raw_frame,
            amplified_perturbation=amplified_pert,
            cloaked_frame=cloaked_frame,
            metrics=metrics,
        )
