"""Face detection and EMA bounding-box smoothing for real-time cloaking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


@dataclass(slots=True)
class FaceRegion:
    """Detected and smoothed face region in pixel coordinates."""

    bbox: BBox
    confidence: float
    landmarks: Optional[np.ndarray] = None  # Reserved for Phase 2 mesh mode


def clip_bbox(bbox: Tuple[float, float, float, float], frame_w: int, frame_h: int) -> Optional[BBox]:
    """Clip a floating-point (x, y, w, h) box to image bounds.

    Returns ``None`` if the clipped box has zero or negative area.
    """
    x, y, w, h = bbox
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(frame_w, int(round(x + w)))
    y2 = min(frame_h, int(round(y + h)))

    clipped_w = x2 - x1
    clipped_h = y2 - y1
    if clipped_w <= 0 or clipped_h <= 0:
        return None
    return (x1, y1, clipped_w, clipped_h)


class FaceTracker:
    """Tracks the primary face in video frames using MediaPipe + EMA smoothing.

    Downscales frames to ``detect_max_width`` (default 320px) before running
    MediaPipe Face Detection and reuses preallocated RGB/BGR buffers so CPU
    detection stays fast and allocation-free.
    """

    def __init__(
        self,
        mode: str = "bbox",
        ema_alpha: float = 0.35,
        min_detection_confidence: float = 0.5,
        model_selection: int = 0,
        bbox_padding: float = 0.05,
        hold_frames: int = 5,
        detect_max_width: int = 320,
        detector_fn: Optional[
            Callable[[np.ndarray], Optional[Tuple[Tuple[float, float, float, float], float]]]
        ] = None,
    ) -> None:
        if mode not in ("bbox", "mesh"):
            raise ValueError(f"Unsupported tracker mode '{mode}'. Expected 'bbox' or 'mesh'.")
        if mode == "mesh":
            raise NotImplementedError(
                "Phase 2 ('--mode mesh') is not implemented yet. Use mode='bbox' for Phase 1."
            )
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}.")
        if bbox_padding < 0.0:
            raise ValueError(f"bbox_padding must be >= 0, got {bbox_padding}.")
        if hold_frames < 0:
            raise ValueError(f"hold_frames must be >= 0, got {hold_frames}.")
        if detect_max_width < 64:
            raise ValueError(f"detect_max_width must be >= 64, got {detect_max_width}.")

        self.mode = mode
        self.ema_alpha = float(ema_alpha)
        self.min_detection_confidence = float(min_detection_confidence)
        self.model_selection = int(model_selection)
        self.bbox_padding = float(bbox_padding)
        self.hold_frames = int(hold_frames)
        self.detect_max_width = int(detect_max_width)

        self._custom_detector_fn = detector_fn
        self._mp_detector: Any = None
        if self._custom_detector_fn is None:
            self._mp_detector = self._init_mediapipe_detector()

        # Scalar EMA state avoids per-frame NumPy array allocations.
        self._ema_x: Optional[float] = None
        self._ema_y: float = 0.0
        self._ema_w: float = 0.0
        self._ema_h: float = 0.0
        self._last_confidence: float = 0.0
        self._missed_frames: int = 0

        # Reusable scratch buffers for downscaled detection.
        self._det_bgr_buf: Optional[np.ndarray] = None
        self._det_rgb_buf: Optional[np.ndarray] = None

    def _init_mediapipe_detector(self) -> Any:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required for FaceTracker. Install dependencies from requirements.txt."
            ) from exc

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
            raise RuntimeError(
                "Installed mediapipe package does not expose 'mp.solutions.face_detection'. "
                "Install 'mediapipe==0.10.21' as specified in requirements.txt."
            )

        return mp.solutions.face_detection.FaceDetection(
            model_selection=self.model_selection,
            min_detection_confidence=self.min_detection_confidence,
        )

    def _prepare_rgb_for_detection(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Downscale (if larger than detect_max_width) and convert BGR->RGB in-place."""
        frame_h, frame_w = frame_bgr.shape[:2]
        if frame_w > self.detect_max_width:
            det_w = self.detect_max_width
            det_h = max(1, int(round(frame_h * (det_w / float(frame_w)))))
            if self._det_bgr_buf is None or self._det_bgr_buf.shape[:2] != (det_h, det_w):
                self._det_bgr_buf = np.empty((det_h, det_w, 3), dtype=np.uint8)
                self._det_rgb_buf = np.empty((det_h, det_w, 3), dtype=np.uint8)
            cv2.resize(
                frame_bgr, (det_w, det_h), dst=self._det_bgr_buf, interpolation=cv2.INTER_LINEAR
            )
            cv2.cvtColor(self._det_bgr_buf, cv2.COLOR_BGR2RGB, dst=self._det_rgb_buf)
            return self._det_rgb_buf  # type: ignore[return-value]

        if self._det_rgb_buf is None or self._det_rgb_buf.shape[:2] != (frame_h, frame_w):
            self._det_rgb_buf = np.empty((frame_h, frame_w, 3), dtype=np.uint8)
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=self._det_rgb_buf)
        return self._det_rgb_buf

    def _detect_raw(
        self, frame_bgr: np.ndarray
    ) -> Optional[Tuple[Tuple[float, float, float, float], float]]:
        """Run raw face detection on downscaled frame and scale bbox back to full resolution."""
        if self._custom_detector_fn is not None:
            return self._custom_detector_fn(frame_bgr)

        frame_h, frame_w = frame_bgr.shape[:2]
        rgb = self._prepare_rgb_for_detection(frame_bgr)
        rgb.flags.writeable = False
        try:
            results = self._mp_detector.process(rgb)
        finally:
            rgb.flags.writeable = True

        if not results.detections:
            return None

        # Pick the largest face (closest / primary user in a video call).
        best_det = max(
            results.detections,
            key=lambda d: (
                max(0.0, d.location_data.relative_bounding_box.width)
                * max(0.0, d.location_data.relative_bounding_box.height)
            ),
        )
        rel = best_det.location_data.relative_bounding_box
        confidence = float(best_det.score[0]) if best_det.score else 0.0

        # MediaPipe relative coordinates are normalized in [0, 1] -> scale to full frame size.
        raw_w = float(rel.width) * frame_w
        raw_h = float(rel.height) * frame_h
        raw_x = float(rel.xmin) * frame_w
        raw_y = float(rel.ymin) * frame_h

        if raw_w <= 1.0 or raw_h <= 1.0:
            return None

        if self.bbox_padding > 0.0:
            pad_x = raw_w * self.bbox_padding
            pad_y = raw_h * self.bbox_padding
            raw_x -= pad_x
            raw_y -= pad_y
            raw_w += 2.0 * pad_x
            raw_h += 2.0 * pad_y

        return (raw_x, raw_y, raw_w, raw_h), confidence

    def update(self, frame_bgr: np.ndarray) -> Optional[FaceRegion]:
        """Detect face in ``frame_bgr`` and return the EMA-smoothed FaceRegion."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        frame_h, frame_w = frame_bgr.shape[:2]
        detection = self._detect_raw(frame_bgr)

        if detection is None:
            self._missed_frames += 1
            if self._ema_x is not None and self._missed_frames <= self.hold_frames:
                clipped = clip_bbox(
                    (self._ema_x, self._ema_y, self._ema_w, self._ema_h), frame_w, frame_h
                )
                if clipped is not None:
                    return FaceRegion(bbox=clipped, confidence=self._last_confidence)
            self.reset()
            return None

        (rx, ry, rw, rh), confidence = detection
        self._missed_frames = 0
        self._last_confidence = confidence

        if self._ema_x is None:
            self._ema_x = float(rx)
            self._ema_y = float(ry)
            self._ema_w = float(rw)
            self._ema_h = float(rh)
        else:
            a = self.ema_alpha
            b = 1.0 - a
            self._ema_x = a * rx + b * self._ema_x
            self._ema_y = a * ry + b * self._ema_y
            self._ema_w = a * rw + b * self._ema_w
            self._ema_h = a * rh + b * self._ema_h

        clipped = clip_bbox((self._ema_x, self._ema_y, self._ema_w, self._ema_h), frame_w, frame_h)
        if clipped is None:
            self.reset()
            return None

        return FaceRegion(bbox=clipped, confidence=confidence)

    def reset(self) -> None:
        """Clear EMA smoothing state (e.g., after face leaves the frame)."""
        self._ema_x = None
        self._ema_y = 0.0
        self._ema_w = 0.0
        self._ema_h = 0.0
        self._last_confidence = 0.0
        self._missed_frames = 0

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._mp_detector is not None and hasattr(self._mp_detector, "close"):
            self._mp_detector.close()
            self._mp_detector = None
        self._det_bgr_buf = None
        self._det_rgb_buf = None

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
