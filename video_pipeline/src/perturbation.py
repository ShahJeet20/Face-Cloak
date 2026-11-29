"""Perturbation loading, ROI scaling/blending, and amplified visualization."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from .face_tracker import BBox


def normalize_perturbation_array(
    arr: np.ndarray,
    input_color_space: str = "RGB",
) -> np.ndarray:
    """Validate and convert a perturbation array into (H, W, 3) float32 BGR.

    Supports ``(H, W, 3)``, ``(3, H, W)``, and ``(1, 3, H, W)`` layouts so
    PyTorch tensors exported by Person 2 (ML Core) plug in directly.
    """
    data = np.asarray(arr, dtype=np.float32)

    if data.ndim == 4 and data.shape[0] == 1 and data.shape[1] == 3:
        data = np.transpose(data[0], (1, 2, 0))
    elif data.ndim == 3 and data.shape[0] == 3 and data.shape[2] != 3:
        data = np.transpose(data, (1, 2, 0))
    elif data.ndim != 3 or data.shape[2] != 3:
        raise ValueError(
            f"Expected perturbation shape (H, W, 3), (3, H, W), or (1, 3, H, W); got {data.shape}."
        )

    if not np.isfinite(data).all():
        raise ValueError("Perturbation array contains NaN or Inf values.")

    color_space = input_color_space.upper()
    if color_space == "RGB":
        data = data[:, :, ::-1]
    elif color_space != "BGR":
        raise ValueError(f"Unsupported input_color_space '{input_color_space}'. Use 'RGB' or 'BGR'.")

    return np.ascontiguousarray(data, dtype=np.float32)


def load_perturbation(
    path: Union[str, Path],
    input_color_space: str = "RGB",
) -> np.ndarray:
    """Load a ``.npy`` perturbation file from disk and normalize its layout."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Perturbation file not found: {file_path}")

    raw = np.load(file_path, allow_pickle=False)
    return normalize_perturbation_array(raw, input_color_space=input_color_space)


def build_feather_mask(width: int, height: int, feather_ratio: float) -> Optional[np.ndarray]:
    """Create a separable 2D cosine-tapered blend mask of shape (height, width, 1)."""
    if feather_ratio <= 0.0 or width < 4 or height < 4:
        return None

    fx = int(round(width * feather_ratio))
    fy = int(round(height * feather_ratio))

    wx = np.ones(width, dtype=np.float32)
    if fx > 0 and 2 * fx < width:
        ramp_x = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fx, dtype=np.float32)))
        wx[:fx] = ramp_x
        wx[-fx:] = ramp_x[::-1]

    wy = np.ones(height, dtype=np.float32)
    if fy > 0 and 2 * fy < height:
        ramp_y = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fy, dtype=np.float32)))
        wy[:fy] = ramp_y
        wy[-fy:] = ramp_y[::-1]

    return (wy[:, None] * wx[None, :])[:, :, None]


class PerturbationApplier:
    """Thread-safe adversarial perturbation applicator and visualizer.

    Pre-feathers the perturbation tensor at load/update time and performs
    in-place float32 arithmetic strictly on the clipped face ROI slice so
    full-frame float32 conversions and per-frame mask regeneration are avoided.
    """

    def __init__(
        self,
        perturbation_bgr: np.ndarray,
        strength: float = 1.0,
        enabled: bool = True,
        base_epsilon: float = 20.0,
        min_strength: float = 0.0,
        max_strength: float = 2.0,
        amplification_gain: float = 4.0,
        feather_ratio: float = 0.08,
    ) -> None:
        if min_strength < 0.0 or max_strength < min_strength:
            raise ValueError("Invalid strength bounds.")
        if base_epsilon < 0.0:
            raise ValueError(f"base_epsilon must be >= 0, got {base_epsilon}.")

        self._lock = threading.RLock()
        self.base_epsilon = float(base_epsilon)
        self.min_strength = float(min_strength)
        self.max_strength = float(max_strength)
        self.amplification_gain = float(amplification_gain)
        self.feather_ratio = float(feather_ratio)

        self._perturbation_bgr = self._prepare_perturbation(
            normalize_perturbation_array(perturbation_bgr, input_color_space="BGR")
        )
        self._strength = self._clamp_strength(strength)
        self._enabled = bool(enabled)

        # Reusable ROI scratch buffers (sized to current ROI when needed, never returned directly).
        self._delta_buf: Optional[np.ndarray] = None
        self._roi_f32_buf: Optional[np.ndarray] = None

    def _prepare_perturbation(self, pert_bgr: np.ndarray) -> np.ndarray:
        """Apply cosine feather mask once onto the canonical perturbation tensor."""
        h, w = pert_bgr.shape[:2]
        mask = build_feather_mask(w, h, self.feather_ratio)
        if mask is None:
            return pert_bgr
        return np.ascontiguousarray(pert_bgr * mask, dtype=np.float32)

    @classmethod
    def from_file(
        cls,
        path: Union[str, Path],
        input_color_space: str = "RGB",
        **kwargs: object,
    ) -> "PerturbationApplier":
        """Construct a PerturbationApplier directly from a ``.npy`` file."""
        pert_bgr = load_perturbation(path, input_color_space=input_color_space)
        return cls(perturbation_bgr=pert_bgr, **kwargs)  # type: ignore[arg-type]

    def _clamp_strength(self, value: float) -> float:
        return max(self.min_strength, min(self.max_strength, float(value)))

    @property
    def strength(self) -> float:
        with self._lock:
            return self._strength

    @strength.setter
    def strength(self, value: float) -> None:
        with self._lock:
            self._strength = self._clamp_strength(value)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        with self._lock:
            self._enabled = bool(value)

    def toggle_enabled(self) -> bool:
        with self._lock:
            self._enabled = not self._enabled
            return self._enabled

    def set_perturbation(
        self,
        perturbation: np.ndarray,
        input_color_space: str = "RGB",
    ) -> None:
        """Hot-swap the active perturbation array safely from another thread."""
        normalized = normalize_perturbation_array(perturbation, input_color_space=input_color_space)
        prepared = self._prepare_perturbation(normalized)
        with self._lock:
            self._perturbation_bgr = prepared

    def reload_from_file(
        self,
        path: Union[str, Path],
        input_color_space: str = "RGB",
    ) -> None:
        """Reload the perturbation tensor from disk safely."""
        pert_bgr = load_perturbation(path, input_color_space=input_color_space)
        prepared = self._prepare_perturbation(pert_bgr)
        with self._lock:
            self._perturbation_bgr = prepared

    def apply(
        self,
        frame_bgr: np.ndarray,
        bbox: Optional[BBox],
        compute_amplified: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply the perturbation onto ``bbox`` and return (cloaked_bgr, amplified_vis_bgr).

        Operates strictly on the ``(h, w, 3)`` face ROI slice using preallocated
        float32 scratch buffers. When ``compute_amplified=False`` (e.g. headless
        mode), skips allocating the visualization canvas and returns ``None`` for
        the second element.
        """
        with self._lock:
            enabled = self._enabled
            strength = self._strength
            pert = self._perturbation_bgr
            scale = self.base_epsilon * strength

        amplified_vis: Optional[np.ndarray] = (
            np.zeros(frame_bgr.shape, dtype=np.uint8) if compute_amplified else None
        )

        if not enabled or bbox is None or scale <= 0.0:
            return frame_bgr.copy(), amplified_vis

        x, y, w, h = bbox
        frame_h, frame_w = frame_bgr.shape[:2]
        if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h or w <= 0 or h <= 0:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame_w, x + w)
            y2 = min(frame_h, y + h)
            w = x2 - x1
            h = y2 - y1
            x, y = x1, y1
            if w <= 0 or h <= 0:
                return frame_bgr.copy(), amplified_vis

        if self._delta_buf is None or self._delta_buf.shape[:2] != (h, w):
            self._delta_buf = np.empty((h, w, 3), dtype=np.float32)
            self._roi_f32_buf = np.empty((h, w, 3), dtype=np.float32)

        delta = self._delta_buf
        roi_f32 = self._roi_f32_buf

        cv2.resize(pert, (w, h), dst=delta, interpolation=cv2.INTER_LINEAR)
        delta *= scale

        cloaked = frame_bgr.copy()
        roi_slice = cloaked[y : y + h, x : x + w]
        np.copyto(roi_f32, roi_slice)
        roi_f32 += delta
        np.clip(roi_f32, 0.0, 255.0, out=roi_f32)
        roi_slice[:] = roi_f32

        if amplified_vis is not None:
            # Reuse delta buffer in-place for amplified visualization.
            delta *= self.amplification_gain
            delta += 128.0
            np.clip(delta, 0.0, 255.0, out=delta)
            amplified_vis[y : y + h, x : x + w] = delta

        return cloaked, amplified_vis
