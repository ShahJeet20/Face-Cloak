"""Face detection, MediaPipe Face Mesh, multi-face tracking, and smoothing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]  # (x, y, w, h)

# Canonical 36-point subset of MediaPipe's 468 Face Mesh landmarks:
# first 18 points trace the outer face oval contour, followed by 18 interior anchor points
# (eyebrows, eyes, nose, mouth) for fast CPU piecewise affine warping.
NUM_OVAL_LANDMARKS = 18
CANONICAL_MESH_INDICES: Tuple[int, ...] = (
    # Outer face oval (18 points)
    10, 109, 103, 21, 127, 234, 132, 172, 150, 152, 379, 397, 361, 454, 356, 251, 332, 338,
    # Eyebrows (6 points)
    70, 105, 107, 336, 334, 300,
    # Eyes (4 points)
    33, 133, 362, 263,
    # Nose (4 points)
    168, 1, 98, 327,
    # Mouth (4 points)
    61, 0, 291, 17,
)

# Canonical normalized (u, v) positions in [0, 1] x [0, 1] matching a 160x160 aligned face crop.
CANONICAL_MESH_UV = np.array(
    [
        # Outer face oval (18 points)
        [0.50, 0.08],
        [0.36, 0.10],
        [0.24, 0.16],
        [0.14, 0.27],
        [0.10, 0.40],
        [0.09, 0.52],
        [0.12, 0.64],
        [0.18, 0.76],
        [0.28, 0.86],
        [0.50, 0.94],
        [0.72, 0.86],
        [0.82, 0.76],
        [0.88, 0.64],
        [0.91, 0.52],
        [0.90, 0.40],
        [0.86, 0.27],
        [0.76, 0.16],
        [0.64, 0.10],
        # Eyebrows (6 points)
        [0.21, 0.34],
        [0.30, 0.31],
        [0.40, 0.33],
        [0.60, 0.33],
        [0.70, 0.31],
        [0.79, 0.34],
        # Eyes (4 points)
        [0.24, 0.41],
        [0.39, 0.42],
        [0.61, 0.42],
        [0.76, 0.41],
        # Nose (4 points)
        [0.50, 0.40],
        [0.50, 0.57],
        [0.42, 0.60],
        [0.58, 0.60],
        # Mouth (4 points)
        [0.36, 0.73],
        [0.50, 0.70],
        [0.64, 0.73],
        [0.50, 0.79],
    ],
    dtype=np.float32,
)


@dataclass(slots=True)
class FaceRegion:
    """Detected and smoothed face region in pixel coordinates."""

    bbox: BBox
    confidence: float
    landmarks: Optional[np.ndarray] = None  # (K, 2) float32 pixel landmarks in mesh mode
    track_id: int = 0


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


class OneEuroFilter:
    """Vectorized One-Euro low-pass filter for suppressing landmark jitter with low lag."""

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._last_ts: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._last_ts = None

    def filter(self, x: np.ndarray, timestamp: Optional[float] = None) -> np.ndarray:
        val = np.asarray(x, dtype=np.float32)
        now = float(timestamp) if timestamp is not None else time.perf_counter()

        if self._x_prev is None or self._last_ts is None or self._x_prev.shape != val.shape:
            self._x_prev = val.copy()
            self._dx_prev = np.zeros_like(val)
            self._last_ts = now
            return val.copy()

        raw_dt = now - self._last_ts
        dt = max(raw_dt, 1e-4) if timestamp is not None else max(raw_dt, 1.0 / 30.0)
        self._last_ts = now

        dx = (val - self._x_prev) / dt
        a_d = float(self._alpha(self.d_cutoff, dt))
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev  # type: ignore[operator]

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * val + (1.0 - a) * self._x_prev

        self._x_prev = x_hat.astype(np.float32, copy=True)
        self._dx_prev = dx_hat.astype(np.float32, copy=True)
        return self._x_prev.copy()


def extract_canonical_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Normalize a (468, 2) or (36, 2) landmark array to the canonical (36, 2) subset."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"Expected landmarks of shape (N, 2+), got {pts.shape}.")
    pts_2d = pts[:, :2]
    if pts_2d.shape[0] >= 468:
        return np.ascontiguousarray(pts_2d[list(CANONICAL_MESH_INDICES)], dtype=np.float32)
    if pts_2d.shape[0] == len(CANONICAL_MESH_INDICES):
        return np.ascontiguousarray(pts_2d, dtype=np.float32)
    raise ValueError(
        f"Expected 468 or {len(CANONICAL_MESH_INDICES)} landmarks, got {pts_2d.shape[0]}."
    )


@dataclass
class _FaceTrackState:
    """Per-face temporal smoothing state for multi-face tracking."""

    track_id: int
    ema_x: float
    ema_y: float
    ema_w: float
    ema_h: float
    last_confidence: float = 1.0
    missed_frames: int = 0
    landmark_filter: OneEuroFilter = field(default_factory=OneEuroFilter)
    last_landmarks: Optional[np.ndarray] = None

    @property
    def center(self) -> Tuple[float, float]:
        return (self.ema_x + 0.5 * self.ema_w, self.ema_y + 0.5 * self.ema_h)


class FaceTracker:
    """Tracks up to ``max_faces`` (1..4) faces using MediaPipe + per-face smoothing.

    Supports:
    - ``mode='bbox'``: MediaPipe Face Detection + scalar EMA bbox smoothing.
    - ``mode='mesh'``: MediaPipe Face Mesh (``refine_landmarks=False``) + One-Euro
      landmark smoothing per tracked face ID.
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
        detector_fn: Optional[Callable[[np.ndarray], Any]] = None,
        one_euro_min_cutoff: float = 1.5,
        one_euro_beta: float = 0.02,
        max_faces: int = 1,
    ) -> None:
        if mode not in ("bbox", "mesh"):
            raise ValueError(f"Unsupported tracker mode '{mode}'. Expected 'bbox' or 'mesh'.")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}.")
        if bbox_padding < 0.0:
            raise ValueError(f"bbox_padding must be >= 0, got {bbox_padding}.")
        if hold_frames < 0:
            raise ValueError(f"hold_frames must be >= 0, got {hold_frames}.")
        if detect_max_width < 64:
            raise ValueError(f"detect_max_width must be >= 64, got {detect_max_width}.")
        if not 1 <= int(max_faces) <= 4:
            raise ValueError(f"max_faces must be in [1, 4], got {max_faces}.")

        self.mode = mode
        self.ema_alpha = float(ema_alpha)
        self.min_detection_confidence = float(min_detection_confidence)
        self.model_selection = int(model_selection)
        self.bbox_padding = float(bbox_padding)
        self.hold_frames = int(hold_frames)
        self.detect_max_width = int(detect_max_width)
        self.max_faces = int(max_faces)
        self.one_euro_min_cutoff = float(one_euro_min_cutoff)
        self.one_euro_beta = float(one_euro_beta)

        self._custom_detector_fn = detector_fn
        self._mp_detector: Any = None
        if self._custom_detector_fn is None:
            self._mp_detector = self._init_mediapipe_detector()

        # Active per-face tracks keyed by monotonic track_id.
        self._tracks: List[_FaceTrackState] = []
        self._next_track_id: int = 1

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

        if self.mode == "mesh":
            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
                raise RuntimeError(
                    "Installed mediapipe package does not expose 'mp.solutions.face_mesh'. "
                    "Install 'mediapipe==0.10.21' as specified in requirements.txt."
                )
            return mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=self.max_faces,
                refine_landmarks=False,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_detection_confidence,
            )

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

    def _bbox_from_landmarks(self, landmarks: np.ndarray) -> Tuple[float, float, float, float]:
        x_min, y_min = landmarks.min(axis=0)
        x_max, y_max = landmarks.max(axis=0)
        raw_w = float(x_max - x_min)
        raw_h = float(y_max - y_min)
        raw_x = float(x_min)
        raw_y = float(y_min)
        if self.bbox_padding > 0.0:
            pad_x = raw_w * self.bbox_padding
            pad_y = raw_h * self.bbox_padding
            raw_x -= pad_x
            raw_y -= pad_y
            raw_w += 2.0 * pad_x
            raw_h += 2.0 * pad_y
        return (raw_x, raw_y, raw_w, raw_h)

    @staticmethod
    def _normalize_custom_bbox_result(
        raw: Any,
    ) -> List[Tuple[Tuple[float, float, float, float], float]]:
        if raw is None:
            return []
        if isinstance(raw, list):
            items = raw
        elif (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[0], (tuple, list))
            and len(raw[0]) == 4
            and isinstance(raw[1], (int, float))
        ):
            items = [raw]
        else:
            items = list(raw)

        out: List[Tuple[Tuple[float, float, float, float], float]] = []
        for item in items:
            bbox, conf = item
            out.append(((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])), float(conf)))
        return out

    @staticmethod
    def _normalize_custom_mesh_result(raw: Any) -> List[Tuple[np.ndarray, float]]:
        if raw is None:
            return []
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, tuple) and len(raw) in (2, 3) and not isinstance(raw[0], tuple):
            items = [raw]
        elif (
            isinstance(raw, tuple)
            and len(raw) == 3
            and isinstance(raw[0], (tuple, list))
            and len(raw[0]) == 4
        ):
            items = [raw]
        else:
            items = list(raw)

        out: List[Tuple[np.ndarray, float]] = []
        for item in items:
            if len(item) == 3:
                _bbox, conf, lms = item
            elif len(item) == 2:
                lms, conf = item
            else:
                raise ValueError(
                    "Custom mesh detector_fn must return (landmarks, conf) or (bbox, conf, landmarks)."
                )
            out.append((extract_canonical_landmarks(lms), float(conf)))
        return out

    def _detect_raw_bboxes(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[Tuple[float, float, float, float], float]]:
        """Run raw face detection and return up to ``max_faces`` boxes sorted by area."""
        if self._custom_detector_fn is not None:
            dets = self._normalize_custom_bbox_result(self._custom_detector_fn(frame_bgr))
            dets.sort(key=lambda d: max(0.0, d[0][2]) * max(0.0, d[0][3]), reverse=True)
            return dets[: self.max_faces]

        frame_h, frame_w = frame_bgr.shape[:2]
        rgb = self._prepare_rgb_for_detection(frame_bgr)
        rgb.flags.writeable = False
        try:
            results = self._mp_detector.process(rgb)
        finally:
            rgb.flags.writeable = True

        if not results.detections:
            return []

        dets: List[Tuple[Tuple[float, float, float, float], float]] = []
        sorted_dets = sorted(
            results.detections,
            key=lambda d: (
                max(0.0, d.location_data.relative_bounding_box.width)
                * max(0.0, d.location_data.relative_bounding_box.height)
            ),
            reverse=True,
        )
        for det in sorted_dets[: self.max_faces]:
            rel = det.location_data.relative_bounding_box
            confidence = float(det.score[0]) if det.score else 0.0
            raw_w = float(rel.width) * frame_w
            raw_h = float(rel.height) * frame_h
            raw_x = float(rel.xmin) * frame_w
            raw_y = float(rel.ymin) * frame_h
            if raw_w <= 1.0 or raw_h <= 1.0:
                continue
            # Match MTCNN's forehead/chin framing so ml_core perturbations align accurately.
            raw_y -= 0.10 * raw_h
            raw_h *= 1.12
            if self.bbox_padding > 0.0:
                pad_x = raw_w * self.bbox_padding
                pad_y = raw_h * self.bbox_padding
                raw_x -= pad_x
                raw_y -= pad_y
                raw_w += 2.0 * pad_x
                raw_h += 2.0 * pad_y
            dets.append(((raw_x, raw_y, raw_w, raw_h), confidence))
        return dets

    def _detect_raw_meshes(self, frame_bgr: np.ndarray) -> List[Tuple[np.ndarray, float]]:
        """Run Face Mesh and return up to ``max_faces`` canonical (36, 2) pixel arrays."""
        if self._custom_detector_fn is not None:
            meshes = self._normalize_custom_mesh_result(self._custom_detector_fn(frame_bgr))
            meshes.sort(
                key=lambda m: (
                    max(0.0, float(m[0][:, 0].max() - m[0][:, 0].min()))
                    * max(0.0, float(m[0][:, 1].max() - m[0][:, 1].min()))
                ),
                reverse=True,
            )
            return meshes[: self.max_faces]

        frame_h, frame_w = frame_bgr.shape[:2]
        rgb = self._prepare_rgb_for_detection(frame_bgr)
        rgb.flags.writeable = False
        try:
            results = self._mp_detector.process(rgb)
        finally:
            rgb.flags.writeable = True

        multi = getattr(results, "multi_face_landmarks", None)
        if not multi:
            return []

        meshes: List[Tuple[np.ndarray, float]] = []
        for face_obj in multi[: self.max_faces]:
            face_lms = face_obj.landmark
            pts = np.empty((len(CANONICAL_MESH_INDICES), 2), dtype=np.float32)
            for out_idx, lm_idx in enumerate(CANONICAL_MESH_INDICES):
                lm = face_lms[lm_idx]
                pts[out_idx, 0] = lm.x * frame_w
                pts[out_idx, 1] = lm.y * frame_h
            meshes.append((pts, 1.0))

        meshes.sort(
            key=lambda m: (
                max(0.0, float(m[0][:, 0].max() - m[0][:, 0].min()))
                * max(0.0, float(m[0][:, 1].max() - m[0][:, 1].min()))
            ),
            reverse=True,
        )
        return meshes

    def _match_tracks(
        self,
        det_boxes: List[Tuple[float, float, float, float]],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Greedy centroid-distance matching between active tracks and detections."""
        if not self._tracks or not det_boxes:
            return [], list(range(len(self._tracks))), list(range(len(det_boxes)))

        pairs: List[Tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            tcx, tcy = track.center
            for d_idx, (dx, dy, dw, dh) in enumerate(det_boxes):
                dcx = dx + 0.5 * dw
                dcy = dy + 0.5 * dh
                dist = math.hypot(dcx - tcx, dcy - tcy)
                max_gate = 1.6 * max(track.ema_w, track.ema_h, dw, dh, 20.0)
                if dist <= max_gate:
                    pairs.append((dist, t_idx, d_idx))

        pairs.sort(key=lambda item: item[0])
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        matched: List[Tuple[int, int]] = []
        for _dist, t_idx, d_idx in pairs:
            if t_idx not in used_tracks and d_idx not in used_dets:
                used_tracks.add(t_idx)
                used_dets.add(d_idx)
                matched.append((t_idx, d_idx))

        unmatched_tracks = [i for i in range(len(self._tracks)) if i not in used_tracks]
        unmatched_dets = [i for i in range(len(det_boxes)) if i not in used_dets]
        return matched, unmatched_tracks, unmatched_dets

    def _new_track_state(
        self,
        bbox: Tuple[float, float, float, float],
        confidence: float,
    ) -> _FaceTrackState:
        tid = self._next_track_id
        self._next_track_id += 1
        return _FaceTrackState(
            track_id=tid,
            ema_x=float(bbox[0]),
            ema_y=float(bbox[1]),
            ema_w=float(bbox[2]),
            ema_h=float(bbox[3]),
            last_confidence=float(confidence),
            missed_frames=0,
            landmark_filter=OneEuroFilter(
                min_cutoff=self.one_euro_min_cutoff,
                beta=self.one_euro_beta,
                d_cutoff=1.0,
            ),
        )

    def update_many(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> List[FaceRegion]:
        """Detect up to ``max_faces`` faces and return per-track smoothed FaceRegions."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        frame_h, frame_w = frame_bgr.shape[:2]

        if self.mode == "mesh":
            raw_meshes = self._detect_raw_meshes(frame_bgr)
            det_boxes = [self._bbox_from_landmarks(pts) for pts, _c in raw_meshes]
            matched, unmatched_tracks, unmatched_dets = self._match_tracks(det_boxes)

            surviving: List[_FaceTrackState] = []
            # Update matched tracks with independent One-Euro landmark filters.
            for t_idx, d_idx in matched:
                track = self._tracks[t_idx]
                raw_pts, conf = raw_meshes[d_idx]
                smoothed = track.landmark_filter.filter(raw_pts, timestamp=timestamp)
                bx, by, bw, bh = self._bbox_from_landmarks(smoothed)
                track.ema_x, track.ema_y, track.ema_w, track.ema_h = bx, by, bw, bh
                track.last_landmarks = smoothed
                track.last_confidence = conf
                track.missed_frames = 0
                surviving.append(track)

            # Hold unmatched tracks briefly up to hold_frames.
            for t_idx in unmatched_tracks:
                track = self._tracks[t_idx]
                track.missed_frames += 1
                if track.last_landmarks is not None and track.missed_frames <= self.hold_frames:
                    surviving.append(track)

            # Allocate new tracks for unmatched faces up to max_faces.
            for d_idx in unmatched_dets:
                if len(surviving) >= self.max_faces:
                    break
                raw_pts, conf = raw_meshes[d_idx]
                track = self._new_track_state(det_boxes[d_idx], conf)
                smoothed = track.landmark_filter.filter(raw_pts, timestamp=timestamp)
                bx, by, bw, bh = self._bbox_from_landmarks(smoothed)
                track.ema_x, track.ema_y, track.ema_w, track.ema_h = bx, by, bw, bh
                track.last_landmarks = smoothed
                surviving.append(track)

            self._tracks = surviving
            regions: List[FaceRegion] = []
            kept_tracks: List[_FaceTrackState] = []
            for track in self._tracks:
                clipped = clip_bbox((track.ema_x, track.ema_y, track.ema_w, track.ema_h), frame_w, frame_h)
                if clipped is not None and track.last_landmarks is not None:
                    kept_tracks.append(track)
                    regions.append(
                        FaceRegion(
                            bbox=clipped,
                            confidence=track.last_confidence,
                            landmarks=track.last_landmarks.copy(),
                            track_id=track.track_id,
                        )
                    )
            self._tracks = kept_tracks
            regions.sort(key=lambda r: r.bbox[2] * r.bbox[3], reverse=True)
            return regions[: self.max_faces]

        # --- BBox mode ---
        raw_bboxes = self._detect_raw_bboxes(frame_bgr)
        det_boxes = [b for b, _c in raw_bboxes]
        matched, unmatched_tracks, unmatched_dets = self._match_tracks(det_boxes)

        surviving = []
        a = self.ema_alpha
        b = 1.0 - a
        for t_idx, d_idx in matched:
            track = self._tracks[t_idx]
            (rx, ry, rw, rh), conf = raw_bboxes[d_idx]
            track.ema_x = a * rx + b * track.ema_x
            track.ema_y = a * ry + b * track.ema_y
            track.ema_w = a * rw + b * track.ema_w
            track.ema_h = a * rh + b * track.ema_h
            track.last_confidence = conf
            track.missed_frames = 0
            surviving.append(track)

        for t_idx in unmatched_tracks:
            track = self._tracks[t_idx]
            track.missed_frames += 1
            if track.missed_frames <= self.hold_frames:
                surviving.append(track)

        for d_idx in unmatched_dets:
            if len(surviving) >= self.max_faces:
                break
            bbox, conf = raw_bboxes[d_idx]
            surviving.append(self._new_track_state(bbox, conf))

        self._tracks = surviving
        regions = []
        kept_tracks = []
        for track in self._tracks:
            clipped = clip_bbox((track.ema_x, track.ema_y, track.ema_w, track.ema_h), frame_w, frame_h)
            if clipped is not None:
                kept_tracks.append(track)
                regions.append(
                    FaceRegion(
                        bbox=clipped,
                        confidence=track.last_confidence,
                        track_id=track.track_id,
                    )
                )
        self._tracks = kept_tracks
        regions.sort(key=lambda r: r.bbox[2] * r.bbox[3], reverse=True)
        return regions[: self.max_faces]

    def update(
        self, frame_bgr: np.ndarray, timestamp: Optional[float] = None
    ) -> Optional[FaceRegion]:
        """Detect primary face in ``frame_bgr`` and return the smoothed FaceRegion."""
        regions = self.update_many(frame_bgr, timestamp=timestamp)
        return regions[0] if regions else None

    def reset(self) -> None:
        """Clear all temporal smoothing state."""
        self._tracks.clear()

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
