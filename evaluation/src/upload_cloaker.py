"""Reusable single-photo upload cloaker for Face-Cloak (Person 3 Phase 2)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image

from .protection_score import ProtectionScorer, compute_ssim
from .recognizer import IMAGE_EXTENSIONS, VictimRecognizer, resolve_device

EVAL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EPS = 16.0 / 255.0

_DETECTOR_CACHE: Dict[str, Any] = {}


@dataclass(slots=True)
class UploadCloakResult:
    """Structured evaluation result returned by ``cloak_uploaded_photo()``."""

    output_path: Optional[str]
    cosine_similarity: float
    protection_score: float
    ssim: float
    is_protected: bool
    face_detected: bool = False
    strength: float = 1.0
    used_ml_core: bool = False
    perturbation_source: str = "synthetic"
    face_count: int = 1
    per_face_results: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def keys(self) -> Iterable[str]:
        return self.to_dict().keys()

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


def generate_synthetic_perturbation(size: Tuple[int, int] = (160, 160)) -> np.ndarray:
    """Create a deterministic (H, W, 3) float32 RGB fallback perturbation in [-1.0, 1.0]."""
    h, w = size
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    r = 0.55 * np.sin(2.0 * np.pi * (14.0 * x + 9.0 * y)) + 0.45 * np.cos(
        2.0 * np.pi * (23.0 * x - 17.0 * y)
    )
    g = 0.55 * np.cos(2.0 * np.pi * (11.0 * x - 15.0 * y)) + 0.45 * np.sin(
        2.0 * np.pi * (21.0 * x + 19.0 * y)
    )
    b = 0.55 * np.sin(2.0 * np.pi * (17.0 * x + 13.0 * y)) - 0.45 * np.cos(
        2.0 * np.pi * (19.0 * x - 23.0 * y)
    )

    pert_rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    return np.clip(pert_rgb, -1.0, 1.0)


def _detect_face_boxes_bgr(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Detect face bounding boxes (x1, y1, x2, y2) via MTCNN with Haar cascade fallback."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    if "mtcnn" not in _DETECTOR_CACHE:
        try:
            from facenet_pytorch import MTCNN

            _DETECTOR_CACHE["mtcnn"] = MTCNN(
                image_size=160,
                margin=14,
                min_face_size=40,
                thresholds=[0.6, 0.7, 0.7],
                post_process=False,
                keep_all=False,
                device=torch.device("cpu"),
            )
        except Exception:
            _DETECTOR_CACHE["mtcnn"] = None

    mtcnn = _DETECTOR_CACHE.get("mtcnn")
    if mtcnn is not None:
        try:
            boxes, probs = mtcnn.detect(rgb)
            if boxes is not None and len(boxes) > 0:
                valid = [b for b, p in zip(boxes, probs) if p is not None and float(p) >= 0.7]
                if valid:
                    return np.array(valid, dtype=np.float32)
        except Exception:
            pass

    if "haar" not in _DETECTOR_CACHE:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        _DETECTOR_CACHE["haar"] = cascade if not cascade.empty() else None

    haar = _DETECTOR_CACHE.get("haar")
    if haar is not None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        rects = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(rects) > 0:
            return np.array(
                [[x, y, x + w, y + h] for (x, y, w, h) in rects],
                dtype=np.float32,
            )

    return None


def _load_perturbation_and_eps(
    perturbation_path: Optional[Path],
    eps_override: Optional[float],
) -> Tuple[np.ndarray, float, str, bool]:
    """Load perturbation.npy (+ metadata.json eps/scale_format) or synthesize a fallback."""
    if perturbation_path is None:
        pert_rgb = generate_synthetic_perturbation((160, 160))
        eps = float(eps_override) if eps_override is not None else DEFAULT_EPS
        return pert_rgb, eps, "synthetic", False

    pert_rgb = np.load(perturbation_path, allow_pickle=False).astype(np.float32)
    if pert_rgb.ndim != 3 or pert_rgb.shape[2] != 3:
        raise ValueError(f"Expected perturbation shape (H, W, 3), got {pert_rgb.shape}.")

    meta: Dict[str, Any] = {}
    meta_path = perturbation_path.with_name("metadata.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if eps_override is not None:
        eps = float(eps_override)
    else:
        eps = float(meta.get("eps", DEFAULT_EPS))

    max_abs = float(np.max(np.abs(pert_rgb))) if pert_rgb.size > 0 else 0.0
    fmt = str(meta.get("scale_format", "")).lower()
    if fmt == "bounded_01":
        is_bounded_01 = True
    elif "normalized to [-1.0, 1.0]" in str(meta.get("scale_note", "")).lower():
        is_bounded_01 = False
    else:
        is_bounded_01 = 0.0 < max_abs <= 0.25

    return pert_rgb, eps, str(perturbation_path), is_bounded_01


def _blend_perturbation_standalone(
    image_bgr: np.ndarray,
    pert_rgb: np.ndarray,
    eps: float,
    strength: float,
    detect_face: bool,
    balanced_cap: bool = True,
    is_bounded_01: bool = False,
) -> np.ndarray:
    """Standalone perturbation blender when Person 2's ml_core is unavailable."""
    s = max(0.0, float(strength))
    if is_bounded_01:
        scale_255 = 255.0 * s
        cap_255 = max(255.0, float(eps) * 255.0 * max(1.0, s))
    elif balanced_cap:
        base_255 = min(float(eps) * 255.0, 6.5)
        curved_s = s if s <= 1.0 else (1.0 + 0.65 * (s - 1.0))
        scale_255 = min(10.5, base_255 * curved_s)
        cap_255 = 10.5
    else:
        scale_255 = float(eps) * 255.0 * s
        cap_255 = 255.0

    if scale_255 <= 0.0:
        return image_bgr.copy()

    pert_bgr = pert_rgb[:, :, ::-1]
    out = image_bgr.copy()
    frame_h, frame_w = out.shape[:2]

    boxes = _detect_face_boxes_bgr(out) if detect_face else None
    if boxes is None:
        if not detect_face or (frame_h == 160 and frame_w == 160):
            resized = cv2.resize(pert_bgr, (frame_w, frame_h), interpolation=cv2.INTER_CUBIC)
            delta = np.clip(resized * scale_255, -cap_255, cap_255)
            blended = np.clip(out.astype(np.float32) + delta, 0.0, 255.0)
            return blended.astype(np.uint8)
        return out

    for box in boxes:
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(frame_w, int(round(box[2])))
        y2 = min(frame_h, int(round(box[3])))
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        resized = cv2.resize(pert_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
        delta = np.clip(resized * scale_255, -cap_255, cap_255)
        if w >= 16 and h >= 16:
            fx = max(1, int(round(w * 0.06)))
            fy = max(1, int(round(h * 0.06)))
            wx = np.ones(w, dtype=np.float32)
            wy = np.ones(h, dtype=np.float32)
            rx = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fx, dtype=np.float32)))
            ry = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fy, dtype=np.float32)))
            wx[:fx], wx[-fx:] = rx, rx[::-1]
            wy[:fy], wy[-fy:] = ry, ry[::-1]
            delta *= (wy[:, None] * wx[None, :])[:, :, None]
        roi = out[y1:y2, x1:x2].astype(np.float32)
        out[y1:y2, x1:x2] = np.clip(roi + delta, 0.0, 255.0).astype(np.uint8)

    return out


def _resolve_perturbation_path(perturbation_path: Optional[Union[str, Path]]) -> Optional[Path]:
    """Validate explicit perturbation path or check default Person 2 export location."""
    if perturbation_path is not None:
        explicit = Path(perturbation_path)
        if not explicit.is_file():
            raise FileNotFoundError(f"Perturbation file not found: {explicit}")
        return explicit

    default_path = EVAL_DIR.parent / "ml_core" / "outputs" / "perturbation.npy"
    if default_path.is_file():
        return default_path
    return None


def _apply_generator_cloak_bgr(
    image_bgr: np.ndarray,
    model_path: Path,
    strength: float = 1.0,
    eps: Optional[float] = None,
    detect_face: bool = True,
) -> np.ndarray:
    """Run an exported neural generator (.onnx/.pt) per face cleanly in [0, 1] residual space."""
    meta_path = model_path.with_name("metadata.json")
    eff_eps = float(eps) if eps is not None else DEFAULT_EPS
    if eps is None and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eff_eps = float(meta.get("eps", DEFAULT_EPS))

    s = max(0.0, float(strength))
    if s <= 0.0:
        return image_bgr.copy()

    repo_root = EVAL_DIR.parent
    if (repo_root / "video_pipeline").is_dir() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    session = None
    backend = None
    if model_path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        key = f"onnx:{model_path.resolve()}"
        if key not in _DETECTOR_CACHE:
            _DETECTOR_CACHE[key] = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        session = _DETECTOR_CACHE[key]
        input_name = session.get_inputs()[0].name
    else:
        from video_pipeline.src.perturbation import LiveGeneratorBackend

        key = f"gen:{model_path.resolve()}"
        if key not in _DETECTOR_CACHE:
            _DETECTOR_CACHE[key] = LiveGeneratorBackend(model_path, eps=eff_eps)
        backend = _DETECTOR_CACHE[key]

    out = image_bgr.copy()
    frame_h, frame_w = out.shape[:2]
    boxes = _detect_face_boxes_bgr(out) if detect_face else None
    if boxes is None:
        if not detect_face or (frame_h == 160 and frame_w == 160):
            boxes = np.array([[0.0, 0.0, float(frame_w), float(frame_h)]], dtype=np.float32)
        else:
            return out

    for box in boxes:
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(frame_w, int(round(box[2])))
        y2 = min(frame_h, int(round(box[3])))
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        roi_bgr = out[y1:y2, x1:x2]
        if backend is not None:
            pert_bgr = backend.generate_bgr(roi_bgr)
        else:
            resized_160 = cv2.resize(roi_bgr, (160, 160), interpolation=cv2.INTER_CUBIC)
            rgb_01 = cv2.cvtColor(resized_160, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            nchw = np.transpose(rgb_01, (2, 0, 1))[None, ...].astype(np.float32)
            raw_out = session.run(None, {input_name: nchw})[0]
            pert_rgb = np.transpose(raw_out[0], (1, 2, 0)).astype(np.float32)
            max_abs = float(np.max(np.abs(pert_rgb)))
            if max_abs > 1.5:
                pert_rgb = pert_rgb / 255.0
            elif max_abs > max(0.25, eff_eps * 1.5):
                pert_rgb = pert_rgb * eff_eps
            pert_bgr = np.clip(pert_rgb[:, :, ::-1], -eff_eps, eff_eps).astype(np.float32)

        # Residual is already bounded in [-eps, +eps] [0, 1] space: apply clean + strength * delta * 255.
        delta = cv2.resize(pert_bgr, (w, h), interpolation=cv2.INTER_CUBIC) * (255.0 * s)
        if w >= 16 and h >= 16:
            fx = max(1, int(round(w * 0.06)))
            fy = max(1, int(round(h * 0.06)))
            wx = np.ones(w, dtype=np.float32)
            wy = np.ones(h, dtype=np.float32)
            rx = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fx, dtype=np.float32)))
            ry = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fy, dtype=np.float32)))
            wx[:fx], wx[-fx:] = rx, rx[::-1]
            wy[:fy], wy[-fy:] = ry, ry[::-1]
            delta *= (wy[:, None] * wx[None, :])[:, :, None]
        roi = roi_bgr.astype(np.float32)
        out[y1:y2, x1:x2] = np.clip(roi + delta, 0.0, 255.0).astype(np.uint8)

    return out


def apply_face_cloak_bgr(
    image_bgr: np.ndarray,
    perturbation_path: Optional[Union[str, Path]] = None,
    strength: float = 1.0,
    eps: Optional[float] = None,
    detect_face: bool = True,
) -> Tuple[np.ndarray, bool, str]:
    """Apply Person 2's ``ml_core`` cloak if importable, else standalone fallback.

    Returns ``(cloaked_bgr, used_ml_core, perturbation_source)``.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr must be a non-empty uint8 BGR image.")

    resolved_pert = _resolve_perturbation_path(perturbation_path)

    if resolved_pert is not None and resolved_pert.suffix.lower() in (".onnx", ".pt"):
        cloaked = _apply_generator_cloak_bgr(
            image_bgr=image_bgr,
            model_path=resolved_pert,
            strength=strength,
            eps=eps,
            detect_face=detect_face,
        )
        return cloaked, False, str(resolved_pert)

    if resolved_pert is not None:
        repo_root = EVAL_DIR.parent
        if (repo_root / "ml_core").is_dir() and str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        try:
            from ml_core.src.optimizer import cloak_image

            cloaked = cloak_image(
                image_bgr,
                resolved_pert,
                strength=strength,
                eps=eps,
                detect_face=detect_face,
            )
            return cloaked, True, str(resolved_pert)
        except ImportError:
            pass

    pert_rgb, eff_eps, source, is_bounded_01 = _load_perturbation_and_eps(
        resolved_pert, eps_override=eps
    )
    cloaked = _blend_perturbation_standalone(
        image_bgr=image_bgr,
        pert_rgb=pert_rgb,
        eps=eff_eps,
        strength=strength,
        detect_face=detect_face,
        balanced_cap=(eps is None),
        is_bounded_01=is_bounded_01,
    )
    return cloaked, False, source


def _read_bgr_image(input_path: Path) -> np.ndarray:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")
    if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{input_path.suffix}'. "
            f"Supported: {sorted(IMAGE_EXTENSIONS)}"
        )

    img_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if img_bgr is not None:
        return img_bgr

    # Fallback via Pillow for paths OpenCV cannot decode directly on Windows.
    with Image.open(input_path) as pil_img:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _write_bgr_image(output_path: Path, image_bgr: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if cv2.imwrite(str(output_path), image_bgr):
        return
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb, mode="RGB").save(output_path)


def cloak_bgr_image(
    image_bgr: np.ndarray,
    perturbation_path: Optional[Union[str, Path]] = None,
    strength: float = 1.0,
    *,
    eps: Optional[float] = None,
    detect_face: bool = True,
    recognizer: Optional[VictimRecognizer] = None,
    facenet_threshold: float = 0.60,
    enable_arcface: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, UploadCloakResult]:
    """Cloak an in-memory BGR image and evaluate before/after protection metrics."""
    cloaked_bgr, used_ml_core, pert_source = apply_face_cloak_bgr(
        image_bgr=image_bgr,
        perturbation_path=perturbation_path,
        strength=strength,
        eps=eps,
        detect_face=detect_face,
    )

    active_rec = (
        recognizer
        if recognizer is not None
        else VictimRecognizer(
            facenet_threshold=facenet_threshold,
            enable_arcface=enable_arcface,
            device=device if device is not None else resolve_device("auto"),
            verbose=False,
        )
    )
    scorer = ProtectionScorer(recognizer=active_rec, threshold=active_rec.facenet_threshold)
    detected_boxes = _detect_face_boxes_bgr(image_bgr) if detect_face else None
    xywh_boxes: List[Tuple[int, int, int, int]] = []
    if detected_boxes is not None and len(detected_boxes) > 0:
        for b in detected_boxes:
            x1 = max(0, int(round(b[0])))
            y1 = max(0, int(round(b[1])))
            x2 = min(image_bgr.shape[1], int(round(b[2])))
            y2 = min(image_bgr.shape[0], int(round(b[3])))
            if x2 - x1 > 0 and y2 - y1 > 0:
                xywh_boxes.append((x1, y1, x2 - x1, y2 - y1))
        # Primary face (largest box) first
        xywh_boxes.sort(key=lambda box: box[2] * box[3], reverse=True)

    if len(xywh_boxes) > 1:
        per_face = scorer.score_multi_face(
            cloaked_bgr,
            clean_frame_bgr=image_bgr,
            face_bboxes=xywh_boxes,
            detect_face=False,
            compute_ssim_score=True,
        )
        score_res = per_face[0]
        per_face_dicts = [r.to_dict() for r in per_face]
        face_count = len(per_face)
    else:
        score_res = scorer.score(
            cloaked_bgr,
            clean_frame_bgr=image_bgr,
            face_bbox=xywh_boxes[0] if len(xywh_boxes) == 1 else None,
            detect_face=detect_face if not xywh_boxes else False,
            compute_ssim_score=True,
        )
        per_face_dicts = [score_res.to_dict()]
        face_count = len(xywh_boxes) if xywh_boxes else (1 if score_res.face_detected else 0)

    ssim_val = (
        float(score_res.ssim)
        if score_res.ssim is not None
        else compute_ssim(image_bgr, cloaked_bgr)
    )

    result = UploadCloakResult(
        output_path=None,
        cosine_similarity=float(score_res.cosine_similarity),
        protection_score=float(score_res.protection_score),
        ssim=ssim_val,
        is_protected=bool(score_res.is_protected),
        face_detected=bool(score_res.face_detected),
        strength=float(strength),
        used_ml_core=used_ml_core,
        perturbation_source=pert_source,
        face_count=face_count,
        per_face_results=per_face_dicts,
    )
    return cloaked_bgr, result


def cloak_uploaded_photo(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    perturbation_path: Optional[Union[str, Path]] = None,
    strength: float = 1.0,
    *,
    eps: Optional[float] = None,
    detect_face: bool = True,
    recognizer: Optional[VictimRecognizer] = None,
    facenet_threshold: float = 0.60,
    enable_arcface: bool = False,
    device: Optional[torch.device] = None,
) -> UploadCloakResult:
    """Load a photo, apply Face-Cloak, score before/after identity similarity, and save.

    Designed for direct import by Person 4's ``ui/src/upload_tab.py`` as well as CLI usage.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)

    clean_bgr = _read_bgr_image(in_path)
    cloaked_bgr, result = cloak_bgr_image(
        clean_bgr,
        perturbation_path=perturbation_path,
        strength=strength,
        eps=eps,
        detect_face=detect_face,
        recognizer=recognizer,
        facenet_threshold=facenet_threshold,
        enable_arcface=enable_arcface,
        device=device,
    )
    _write_bgr_image(out_path, cloaked_bgr)
    result.output_path = str(out_path)
    return result
