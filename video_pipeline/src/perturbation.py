"""Perturbation loading, mesh warping, adaptive blending, anti-flicker, and live generator."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from .face_tracker import (
    CANONICAL_MESH_UV,
    NUM_OVAL_LANDMARKS,
    BBox,
    FaceRegion,
    extract_canonical_landmarks,
)


def _build_canonical_triangles() -> Tuple[Tuple[int, int, int], ...]:
    """Compute a fixed Delaunay triangulation on the canonical 36-point face mesh once."""
    subdiv = cv2.Subdiv2D((0, 0, 1000, 1000))
    scaled = np.round(CANONICAL_MESH_UV * 999.0).astype(np.float32)
    for pt in scaled:
        subdiv.insert((float(pt[0]), float(pt[1])))

    tris: list[Tuple[int, int, int]] = []
    seen: set[Tuple[int, int, int]] = set()
    for raw_tri in subdiv.getTriangleList():
        idxs: list[int] = []
        for k in range(3):
            dists = np.hypot(scaled[:, 0] - raw_tri[2 * k], scaled[:, 1] - raw_tri[2 * k + 1])
            nearest = int(np.argmin(dists))
            if dists[nearest] < 1.5:
                idxs.append(nearest)
        if len(idxs) == 3 and len(set(idxs)) == 3:
            key = tuple(sorted(idxs))
            if key not in seen:
                seen.add(key)  # type: ignore[arg-type]
                tris.append((idxs[0], idxs[1], idxs[2]))
    return tuple(tris)


CANONICAL_TRIANGLES: Tuple[Tuple[int, int, int], ...] = _build_canonical_triangles()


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


def build_contour_feather_mask(
    oval_pts_roi: np.ndarray,
    width: int,
    height: int,
    feather_ratio: float,
    out_u8: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rasterize and feather the outer face-oval polygon mask inside a (height, width) ROI."""
    mask_u8 = (
        out_u8
        if (out_u8 is not None and out_u8.shape == (height, width))
        else np.empty((height, width), dtype=np.uint8)
    )
    mask_u8.fill(0)

    poly = np.round(oval_pts_roi).astype(np.int32)
    cv2.fillPoly(mask_u8, [poly], 255)

    if feather_ratio <= 0.0 or width < 4 or height < 4:
        return (mask_u8 > 0).astype(np.float32)

    feather_px = max(2.0, min(width, height) * feather_ratio)
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 3)
    alpha = np.clip(dist / feather_px, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * alpha)).astype(np.float32)


def compute_adaptive_blend_weights(roi_bgr: np.ndarray) -> np.ndarray:
    """Compute spatial luminance & edge/texture modulation weights in [0.14, 1.0].

    Attenuates perturbations on smooth skin and bright highlights while preserving
    perturbation energy in textured facial regions (eyes, brows, mouth, edges).
    """
    gray_u8 = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float32) * (1.0 / 255.0)

    # Mid-tone weighting: peak 1.0 at mid-gray (0.5), tapered to 0.35 at 0.0 and 1.0.
    lum_weight = 1.0 - 0.65 * (np.abs(2.0 * gray - 1.0) ** 1.5)

    # Local edge/texture energy via 3x3 Sobel gradient magnitude + 5x5 local smoothing.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = cv2.magnitude(gx, gy)
    edge_energy = cv2.blur(edge_mag, (5, 5))
    tex_weight = edge_energy / (edge_energy + 0.15)

    weights = lum_weight * (0.40 + 0.60 * tex_weight)
    return np.clip(weights, 0.14, 1.0).astype(np.float32)[:, :, None]


def warp_perturbation_to_mesh(
    pert_bgr: np.ndarray,
    landmarks_roi: np.ndarray,
    roi_w: int,
    roi_h: int,
    out_delta: np.ndarray,
    contour_mask_u8: Optional[np.ndarray] = None,
    feather_ratio: float = 0.08,
) -> np.ndarray:
    """Piecewise-affine warp ``pert_bgr`` onto ``landmarks_roi`` inside a (roi_h, roi_w) ROI."""
    pert_h, pert_w = pert_bgr.shape[:2]
    src_pts = CANONICAL_MESH_UV * np.array([pert_w - 1.0, pert_h - 1.0], dtype=np.float32)
    dst_pts = extract_canonical_landmarks(landmarks_roi)

    out_delta.fill(0.0)

    for i0, i1, i2 in CANONICAL_TRIANGLES:
        st = np.array([src_pts[i0], src_pts[i1], src_pts[i2]], dtype=np.float32)
        dt = np.array([dst_pts[i0], dst_pts[i1], dst_pts[i2]], dtype=np.float32)

        area_dst = abs(
            (dt[1, 0] - dt[0, 0]) * (dt[2, 1] - dt[0, 1])
            - (dt[2, 0] - dt[0, 0]) * (dt[1, 1] - dt[0, 1])
        )
        if area_dst < 0.5:
            continue

        sx, sy, sw, sh = cv2.boundingRect(st)
        dx, dy, dw, dh = cv2.boundingRect(dt)
        sx2 = min(pert_w, sx + sw)
        sy2 = min(pert_h, sy + sh)
        sx1 = max(0, sx)
        sy1 = max(0, sy)

        dx2 = min(roi_w, dx + dw)
        dy2 = min(roi_h, dy + dh)
        dx1 = max(0, dx)
        dy1 = max(0, dy)

        sw_c = sx2 - sx1
        sh_c = sy2 - sy1
        dw_c = dx2 - dx1
        dh_c = dy2 - dy1
        if sw_c <= 0 or sh_c <= 0 or dw_c <= 0 or dh_c <= 0:
            continue

        st_off = st - np.array([sx1, sy1], dtype=np.float32)
        dt_off = dt - np.array([dx1, dy1], dtype=np.float32)
        mat = cv2.getAffineTransform(st_off, dt_off)
        patch = cv2.warpAffine(
            pert_bgr[sy1:sy2, sx1:sx2],
            mat,
            (dw_c, dh_c),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        tri_mask = np.zeros((dh_c, dw_c), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round(dt_off).astype(np.int32), 255)
        dst_slice = out_delta[dy1:dy2, dx1:dx2]
        mask_bool = tri_mask > 0
        dst_slice[mask_bool] = patch[mask_bool]

    alpha = build_contour_feather_mask(
        dst_pts[:NUM_OVAL_LANDMARKS],
        width=roi_w,
        height=roi_h,
        feather_ratio=feather_ratio,
        out_u8=contour_mask_u8,
    )
    out_delta *= alpha[:, :, None]
    return out_delta


class LiveGeneratorBackend:
    """Optional Phase 3 per-frame perturbation generator (.onnx or PyTorch .pt/.pth)."""

    def __init__(
        self,
        model_path: Union[str, Path],
        eps: Optional[float] = None,
        input_size: int = 160,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Generator model not found: {self.model_path}")

        self.input_size = int(input_size)
        if eps is not None:
            self.eps = float(eps)
        else:
            meta_path = self.model_path.with_name("metadata.json")
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.eps = float(meta.get("eps", 16.0 / 255.0))
            else:
                self.eps = 16.0 / 255.0

        self.backend_name: str = ""
        self._session: Any = None
        self._input_name: str = ""
        self._torch_model: Any = None
        self._torch: Any = None
        self._device: Any = None

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            self._init_onnx()
        else:
            self._init_torch()

    def _init_onnx(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required to run '.onnx' generators. "
                "Install 'onnxruntime' or provide a PyTorch '.pt' checkpoint."
            ) from exc

        available = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(str(self.model_path), providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        self.backend_name = f"onnxruntime({providers[0]})"

    def _init_torch(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError(
                "Neither onnxruntime nor PyTorch ('torch') is installed for '--generator'. "
                "Install PyTorch or export the generator to ONNX and install onnxruntime."
            ) from exc

        self._torch = torch
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        class _LocalGeneratorNet(nn.Module):
            """Matches ml_core.src.optimizer.PerturbationGenerator layout."""

            def __init__(self, eps: float, base_channels: int = 24) -> None:
                super().__init__()
                self.eps = float(eps)
                c = int(base_channels)
                self.enc1 = nn.Sequential(
                    nn.Conv2d(3, c, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                )
                self.enc2 = nn.Sequential(
                    nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
                    nn.ReLU(inplace=True),
                )
                self.bottleneck = nn.Sequential(
                    nn.Conv2d(c * 2, c * 2, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                )
                self.dec = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(c * 2, c, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                )
                self.head = nn.Conv2d(c, 3, kernel_size=3, stride=1, padding=1)

            def forward(self, images_01: torch.Tensor) -> torch.Tensor:
                e1 = self.enc1(images_01)
                e2 = self.enc2(e1)
                b = self.bottleneck(e2)
                d = self.dec(b) + e1
                return self.eps * torch.tanh(self.head(d))

        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)
        except Exception:
            try:
                ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            except Exception:
                ckpt = torch.jit.load(str(self.model_path), map_location="cpu")

        if isinstance(ckpt, nn.Module):
            model = ckpt
        elif isinstance(ckpt, dict):
            state = ckpt.get("state_dict", ckpt)
            model = _LocalGeneratorNet(eps=self.eps)
            model.load_state_dict(state, strict=True)
        else:
            raise ValueError(f"Unsupported checkpoint format in {self.model_path}")

        model.eval().to(self._device)
        self._torch_model = model
        self.backend_name = f"pytorch({self._device})"

    def generate_bgr(self, face_roi_bgr: np.ndarray) -> np.ndarray:
        """Generate a normalized (160, 160, 3) float32 BGR perturbation in [-1.0, 1.0]."""
        resized = cv2.resize(
            face_roi_bgr,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb_01 = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        nchw = np.transpose(rgb_01, (2, 0, 1))[None, ...].astype(np.float32)

        if self._session is not None:
            raw_out = self._session.run(None, {self._input_name: nchw})[0]
        else:
            assert self._torch is not None and self._torch_model is not None
            with self._torch.no_grad():
                tensor_in = self._torch.from_numpy(nchw).to(self._device)
                raw_out = self._torch_model(tensor_in).detach().cpu().numpy()

        norm_scale = self.eps if self.eps > 1e-8 else 1.0
        bgr = normalize_perturbation_array(raw_out, input_color_space="RGB")
        # Normalize [-eps, eps] output to [-1, 1] if model outputs bounded [-eps, eps] deltas.
        if float(np.max(np.abs(bgr))) <= norm_scale * 1.05:
            bgr = bgr / norm_scale
        return np.clip(bgr, -1.0, 1.0).astype(np.float32)


class PerturbationApplier:
    """Thread-safe adversarial perturbation applicator and visualizer.

    Supports single- and multi-face application, rectangular ROI blending (``bbox``),
    piecewise-affine landmark mesh warping with feathered face-contour masking (``mesh``),
    spatial luminance/texture-aware blending (``adaptive_blend``), and per-track
    temporal anti-flicker stabilization.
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
        anti_flicker: bool = False,
        temporal_alpha: float = 0.65,
        adaptive_blend: bool = False,
    ) -> None:
        if min_strength < 0.0 or max_strength < min_strength:
            raise ValueError("Invalid strength bounds.")
        if base_epsilon < 0.0:
            raise ValueError(f"base_epsilon must be >= 0, got {base_epsilon}.")
        if not 0.0 < temporal_alpha <= 1.0:
            raise ValueError(f"temporal_alpha must be in (0, 1], got {temporal_alpha}.")

        self._lock = threading.RLock()
        self.base_epsilon = float(base_epsilon)
        self.min_strength = float(min_strength)
        self.max_strength = float(max_strength)
        self.amplification_gain = float(amplification_gain)
        self.feather_ratio = float(feather_ratio)

        normalized = normalize_perturbation_array(perturbation_bgr, input_color_space="BGR")
        self._perturbation_raw_bgr = normalized
        self._perturbation_bgr = self._prepare_perturbation(normalized)
        self._strength = self._clamp_strength(strength)
        self._enabled = bool(enabled)
        self._anti_flicker = bool(anti_flicker)
        self._temporal_alpha = float(temporal_alpha)
        self._adaptive_blend = bool(adaptive_blend)

        # Reusable ROI scratch buffers (sized to current ROI when needed, never returned directly).
        self._delta_buf: Optional[np.ndarray] = None
        self._roi_f32_buf: Optional[np.ndarray] = None
        self._contour_mask_u8: Optional[np.ndarray] = None

        # Per-track anti-flicker state: {track_id: (bbox, scaled_delta_f32)}.
        self._prev_roi_states: Dict[int, Tuple[BBox, np.ndarray]] = {}

    def _prepare_perturbation(self, pert_bgr: np.ndarray) -> np.ndarray:
        """Apply cosine feather mask once onto the canonical perturbation tensor for bbox mode."""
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
            if not self._enabled:
                self._prev_roi_states.clear()

    @property
    def anti_flicker(self) -> bool:
        with self._lock:
            return self._anti_flicker

    @anti_flicker.setter
    def anti_flicker(self, value: bool) -> None:
        with self._lock:
            self._anti_flicker = bool(value)
            if not self._anti_flicker:
                self._prev_roi_states.clear()

    @property
    def adaptive_blend(self) -> bool:
        with self._lock:
            return self._adaptive_blend

    @adaptive_blend.setter
    def adaptive_blend(self, value: bool) -> None:
        with self._lock:
            self._adaptive_blend = bool(value)

    @property
    def temporal_alpha(self) -> float:
        with self._lock:
            return self._temporal_alpha

    @temporal_alpha.setter
    def temporal_alpha(self, value: float) -> None:
        if not 0.0 < value <= 1.0:
            raise ValueError(f"temporal_alpha must be in (0, 1], got {value}.")
        with self._lock:
            self._temporal_alpha = float(value)

    def toggle_enabled(self) -> bool:
        with self._lock:
            self._enabled = not self._enabled
            if not self._enabled:
                self._prev_roi_states.clear()
            return self._enabled

    def reset_temporal_state(self) -> None:
        with self._lock:
            self._prev_roi_states.clear()

    def set_perturbation(
        self,
        perturbation: np.ndarray,
        input_color_space: str = "RGB",
    ) -> None:
        """Hot-swap the active perturbation array safely from another thread."""
        normalized = normalize_perturbation_array(perturbation, input_color_space=input_color_space)
        prepared = self._prepare_perturbation(normalized)
        with self._lock:
            self._perturbation_raw_bgr = normalized
            self._perturbation_bgr = prepared
            self._prev_roi_states.clear()

    def reload_from_file(
        self,
        path: Union[str, Path],
        input_color_space: str = "RGB",
    ) -> None:
        """Reload the perturbation tensor from disk safely."""
        pert_bgr = load_perturbation(path, input_color_space=input_color_space)
        prepared = self._prepare_perturbation(pert_bgr)
        with self._lock:
            self._perturbation_raw_bgr = pert_bgr
            self._perturbation_bgr = prepared
            self._prev_roi_states.clear()

    def _stabilize_roi_delta(
        self,
        track_id: int,
        bbox: BBox,
        curr_delta: np.ndarray,
        alpha: float,
    ) -> None:
        """Blend current ROI perturbation with the previous frame's field for ``track_id``."""
        with self._lock:
            prev_entry = self._prev_roi_states.get(track_id)
            if prev_entry is not None:
                (px, py, pw, ph), prev_delta = prev_entry
                x, y, w, h = bbox
                ix1 = max(x, px)
                iy1 = max(y, py)
                ix2 = min(x + w, px + pw)
                iy2 = min(y + h, py + ph)
                if ix2 > ix1 and iy2 > iy1:
                    c_slice = curr_delta[iy1 - y : iy2 - y, ix1 - x : ix2 - x]
                    p_slice = prev_delta[iy1 - py : iy2 - py, ix1 - px : ix2 - px]
                    c_slice *= alpha
                    c_slice += (1.0 - alpha) * p_slice

            if prev_entry is not None and prev_entry[1].shape == curr_delta.shape:
                np.copyto(prev_entry[1], curr_delta)
                self._prev_roi_states[track_id] = (bbox, prev_entry[1])
            else:
                self._prev_roi_states[track_id] = (bbox, curr_delta.copy())

    def _apply_single_roi(
        self,
        cloaked: np.ndarray,
        amplified_vis: Optional[np.ndarray],
        bbox: BBox,
        landmarks: Optional[np.ndarray],
        track_id: int,
        pert_raw: np.ndarray,
        pert_bbox: np.ndarray,
        scale: float,
        anti_flicker: bool,
        temporal_alpha: float,
        adaptive_blend: bool,
    ) -> None:
        x, y, w, h = bbox
        frame_h, frame_w = cloaked.shape[:2]
        if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h or w <= 0 or h <= 0:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame_w, x + w)
            y2 = min(frame_h, y + h)
            w = x2 - x1
            h = y2 - y1
            x, y = x1, y1
            if w <= 0 or h <= 0:
                return

        if self._delta_buf is None or self._delta_buf.shape[:2] != (h, w):
            self._delta_buf = np.empty((h, w, 3), dtype=np.float32)
            self._roi_f32_buf = np.empty((h, w, 3), dtype=np.float32)
            self._contour_mask_u8 = np.empty((h, w), dtype=np.uint8)

        delta = self._delta_buf
        roi_f32 = self._roi_f32_buf

        if landmarks is not None and w >= 8 and h >= 8:
            landmarks_roi = landmarks[:, :2] - np.array([float(x), float(y)], dtype=np.float32)
            warp_perturbation_to_mesh(
                pert_bgr=pert_raw,
                landmarks_roi=landmarks_roi,
                roi_w=w,
                roi_h=h,
                out_delta=delta,
                contour_mask_u8=self._contour_mask_u8,
                feather_ratio=self.feather_ratio,
            )
        else:
            cv2.resize(pert_bbox, (w, h), dst=delta, interpolation=cv2.INTER_LINEAR)

        roi_slice = cloaked[y : y + h, x : x + w]
        if adaptive_blend and w >= 4 and h >= 4:
            delta *= compute_adaptive_blend_weights(roi_slice)

        delta *= scale

        if anti_flicker:
            self._stabilize_roi_delta(track_id, (x, y, w, h), delta, alpha=temporal_alpha)

        np.copyto(roi_f32, roi_slice)
        roi_f32 += delta
        np.clip(roi_f32, 0.0, 255.0, out=roi_f32)
        roi_slice[:] = roi_f32

        if amplified_vis is not None:
            delta *= self.amplification_gain
            delta += 128.0
            np.clip(delta, 0.0, 255.0, out=delta)
            amplified_vis[y : y + h, x : x + w] = delta

    def apply(
        self,
        frame_bgr: np.ndarray,
        bbox: Optional[BBox],
        compute_amplified: bool = True,
        landmarks: Optional[np.ndarray] = None,
        track_id: int = 0,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply the perturbation onto a single ``bbox`` (or ``landmarks`` mesh)."""
        regions = (
            [FaceRegion(bbox=bbox, confidence=1.0, landmarks=landmarks, track_id=track_id)]
            if bbox is not None
            else []
        )
        return self.apply_many(frame_bgr, regions, compute_amplified=compute_amplified)

    def apply_many(
        self,
        frame_bgr: np.ndarray,
        regions: Sequence[FaceRegion],
        compute_amplified: bool = True,
        per_face_perturbations: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply perturbation across all tracked ``FaceRegion`` instances in ``frame_bgr``."""
        with self._lock:
            enabled = self._enabled
            strength = self._strength
            pert_bbox_default = self._perturbation_bgr
            pert_raw_default = self._perturbation_raw_bgr
            scale = self.base_epsilon * strength
            anti_flicker = self._anti_flicker
            temporal_alpha = self._temporal_alpha
            adaptive_blend = self._adaptive_blend

        amplified_vis: Optional[np.ndarray] = (
            np.zeros(frame_bgr.shape, dtype=np.uint8) if compute_amplified else None
        )

        if not enabled or not regions or scale <= 0.0:
            self.reset_temporal_state()
            return frame_bgr.copy(), amplified_vis

        cloaked = frame_bgr.copy()
        active_ids: set[int] = set()

        for idx, region in enumerate(regions):
            active_ids.add(region.track_id)
            override = (
                per_face_perturbations[idx]
                if (per_face_perturbations is not None and idx < len(per_face_perturbations))
                else None
            )
            if override is not None:
                pert_raw = normalize_perturbation_array(override, input_color_space="BGR")
                pert_bbox = self._prepare_perturbation(pert_raw)
            else:
                pert_raw = pert_raw_default
                pert_bbox = pert_bbox_default

            self._apply_single_roi(
                cloaked=cloaked,
                amplified_vis=amplified_vis,
                bbox=region.bbox,
                landmarks=region.landmarks,
                track_id=region.track_id,
                pert_raw=pert_raw,
                pert_bbox=pert_bbox,
                scale=scale,
                anti_flicker=anti_flicker,
                temporal_alpha=temporal_alpha,
                adaptive_blend=adaptive_blend,
            )

        if anti_flicker:
            with self._lock:
                stale = [tid for tid in self._prev_roi_states if tid not in active_ids]
                for tid in stale:
                    del self._prev_roi_states[tid]

        return cloaked, amplified_vis
