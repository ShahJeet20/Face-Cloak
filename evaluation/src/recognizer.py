"""Victim face recognizer wrappers (FaceNet + optional ArcFace) and folder evaluator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, otherwise CPU."""
    arg = device_arg.lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda), but no CUDA GPU is available.")
    return torch.device(arg)


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1-D embedding vectors."""
    a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


@dataclass(slots=True)
class ComparisonResult:
    """Verification similarity and match verdicts for a clean vs. cloaked pair."""

    facenet_similarity: Optional[float]
    facenet_match: Optional[bool]
    arcface_similarity: Optional[float]
    arcface_match: Optional[bool]
    clean_face_detected: bool
    cloaked_face_detected: bool
    facenet_threshold: float
    arcface_threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RecognizerTransferResult:
    """Per-model clean vs. cloaked similarity and protection score."""

    recognizer: str
    status: str  # "ok" | "skipped_unavailable" | "no_face_detected"
    clean_similarity: Optional[float]
    cloaked_similarity: Optional[float]
    protection_score: Optional[float]
    is_protected: Optional[bool]
    threshold: float
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TargetedEvalResult:
    """Targeted identity cloaking evaluation: source evasion + target decoy alignment."""

    source_clean_similarity: Optional[float]
    source_cloaked_similarity: Optional[float]
    source_evasion_drop: Optional[float]
    source_protection_score: Optional[float]
    source_is_protected: Optional[bool]
    target_clean_similarity: Optional[float]
    target_cloaked_similarity: Optional[float]
    target_alignment_gain: Optional[float]
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FaceNetBackend:
    """Normalized 512-D embedding extractor backed by InceptionResnetV1 + MTCNN."""

    def __init__(
        self,
        pretrained: str = "vggface2",
        device: Optional[torch.device] = None,
        backbone: Optional[nn.Module] = None,
        mtcnn: Optional[Any] = None,
        use_mtcnn: bool = True,
    ) -> None:
        self.device = device if device is not None else resolve_device("auto")
        self.use_mtcnn = bool(use_mtcnn)

        if backbone is not None:
            self.backbone = backbone
        else:
            from facenet_pytorch import InceptionResnetV1

            self.backbone = InceptionResnetV1(pretrained=pretrained)

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.to(self.device)

        self._mtcnn = mtcnn
        if self._mtcnn is None and self.use_mtcnn:
            from facenet_pytorch import MTCNN

            self._mtcnn = MTCNN(
                image_size=160,
                margin=14,
                min_face_size=40,
                thresholds=[0.6, 0.7, 0.7],
                post_process=False,
                keep_all=False,
                device=self.device,
            )

    def _align_to_160_rgb(
        self,
        image_bgr: np.ndarray,
        detect_face: bool = True,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Extract a (160, 160, 3) uint8 RGB face crop from ``image_bgr``."""
        if image_bgr is None or image_bgr.size == 0:
            return None, False

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if detect_face and self._mtcnn is not None:
            aligned = self._mtcnn(rgb)
            if aligned is not None:
                crop = aligned.detach().cpu().permute(1, 2, 0).numpy()
                return np.clip(np.round(crop), 0, 255).astype(np.uint8), True
            # Fallback if the image is already a tight 160x160 crop.
            if rgb.shape[0] == 160 and rgb.shape[1] == 160:
                return rgb, False
            return None, False

        resized = (
            rgb
            if rgb.shape[:2] == (160, 160)
            else cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
        )
        return resized, True

    @torch.no_grad()
    def extract_embedding(
        self,
        image_bgr: np.ndarray,
        detect_face: bool = True,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """Return (512-D unit float32 embedding, face_detected)."""
        crop_rgb, detected = self._align_to_160_rgb(image_bgr, detect_face=detect_face)
        if crop_rgb is None:
            return None, False

        # Match facenet-pytorch fixed_image_standardization: (x - 127.5) / 128.0
        tensor = (
            torch.from_numpy(crop_rgb.astype(np.float32))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        standardized = (tensor - 127.5) / 128.0
        emb = self.backbone(standardized)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        return emb[0].detach().cpu().numpy().astype(np.float32), detected


class ArcFaceBackend:
    """Optional InsightFace ArcFace embedding extractor with graceful fallback."""

    def __init__(self, model_name: str = "buffalo_l", det_size: Tuple[int, int] = (320, 320)) -> None:
        self.available: bool = False
        self.status_message: str = ""
        self._app: Any = None

        try:
            import insightface
            from insightface.app import FaceAnalysis
        except ImportError:
            self.status_message = (
                "ArcFace disabled: 'insightface' not installed (falling back to FaceNet-only)."
            )
            return

        try:
            providers = ["CPUExecutionProvider"]
            if torch.cuda.is_available():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            app = FaceAnalysis(name=model_name, providers=providers)
            ctx_id = 0 if torch.cuda.is_available() else -1
            app.prepare(ctx_id=ctx_id, det_size=det_size)
            self._app = app
            self.available = True
            self.status_message = f"ArcFace enabled (insightface {insightface.__version__}, {model_name})."
        except Exception as exc:
            self.status_message = f"ArcFace disabled (init failed: {exc}; falling back to FaceNet-only)."

    def extract_embedding(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self.available or self._app is None or image_bgr is None or image_bgr.size == 0:
            return None

        faces = self._app.get(image_bgr)
        if not faces and min(image_bgr.shape[:2]) <= 200:
            # Pad tight 160x160 crops so RetinaFace detector inside buffalo_l can trigger.
            padded = cv2.copyMakeBorder(image_bgr, 48, 48, 48, 48, cv2.BORDER_REPLICATE)
            faces = self._app.get(padded)

        if not faces:
            return None

        best_face = max(
            faces,
            key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
        )
        emb = np.asarray(best_face.normed_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        return (emb / norm) if norm > 1e-12 else emb


class ONNXArcFaceBackend:
    """Optional ONNX Runtime ArcFace embedding extractor (112x112 RGB [-1, 1])."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None) -> None:
        self.available: bool = False
        self.status_message: str = ""
        self._session: Any = None
        self._input_name: str = ""

        try:
            import onnxruntime as ort
        except ImportError:
            self.status_message = "ONNX ArcFace disabled: 'onnxruntime' is not installed."
            return

        resolved: Optional[Path] = Path(model_path) if model_path is not None else None
        if resolved is None:
            eval_dir = Path(__file__).resolve().parent.parent
            candidates = [
                eval_dir.parent / "ml_core" / "weights" / "w600k_r50.onnx",
                Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx",
            ]
            resolved = next((p for p in candidates if p.is_file()), None)

        if resolved is None or not resolved.is_file():
            self.status_message = "ONNX ArcFace disabled: no local ArcFace .onnx model found."
            return

        try:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._session = ort.InferenceSession(str(resolved), providers=providers)
            self._input_name = self._session.get_inputs()[0].name
            self.available = True
            self.status_message = f"ONNX ArcFace enabled ({resolved.name})."
        except Exception as exc:
            self.status_message = f"ONNX ArcFace disabled (init failed: {exc})."

    def extract_embedding(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        if not self.available or self._session is None or image_bgr is None or image_bgr.size == 0:
            return None
        resized = cv2.resize(image_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        normed = (rgb - 127.5) / 127.5
        nchw = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
        out = self._session.run(None, {self._input_name: nchw})[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-12 else vec


class VictimRecognizer:
    """Evaluates clean vs. cloaked face recognition similarity on FaceNet (+ optional ArcFace)."""

    def __init__(
        self,
        facenet_threshold: float = 0.60,
        arcface_threshold: float = 0.35,
        enable_arcface: bool = True,
        device: Optional[torch.device] = None,
        facenet_backend: Optional[FaceNetBackend] = None,
        arcface_backend: Optional[ArcFaceBackend] = None,
        verbose: bool = True,
    ) -> None:
        self.facenet_threshold = float(facenet_threshold)
        self.arcface_threshold = float(arcface_threshold)
        self.device = device if device is not None else resolve_device("auto")

        self.facenet = (
            facenet_backend
            if facenet_backend is not None
            else FaceNetBackend(device=self.device)
        )

        if arcface_backend is not None:
            self.arcface: Optional[ArcFaceBackend] = arcface_backend
        elif enable_arcface:
            self.arcface = ArcFaceBackend()
            if verbose and self.arcface.status_message:
                print(self.arcface.status_message)
        else:
            self.arcface = None

    @property
    def arcface_available(self) -> bool:
        return self.arcface is not None and self.arcface.available

    def extract_facenet_embedding(
        self,
        image_bgr: np.ndarray,
        detect_face: bool = True,
    ) -> Tuple[Optional[np.ndarray], bool]:
        return self.facenet.extract_embedding(image_bgr, detect_face=detect_face)

    def compare_images(
        self,
        clean_bgr: np.ndarray,
        cloaked_bgr: np.ndarray,
        detect_face: bool = True,
    ) -> ComparisonResult:
        """Compare a single clean/cloaked BGR pair across active recognizers."""
        clean_emb, clean_det = self.facenet.extract_embedding(clean_bgr, detect_face=detect_face)
        cloak_emb, cloak_det = self.facenet.extract_embedding(cloaked_bgr, detect_face=detect_face)

        fn_sim: Optional[float] = None
        fn_match: Optional[bool] = None
        if clean_emb is not None and cloak_emb is not None:
            fn_sim = cosine_similarity(clean_emb, cloak_emb)
            fn_match = fn_sim >= self.facenet_threshold

        af_sim: Optional[float] = None
        af_match: Optional[bool] = None
        if self.arcface_available and self.arcface is not None:
            af_clean = self.arcface.extract_embedding(clean_bgr)
            af_cloak = self.arcface.extract_embedding(cloaked_bgr)
            if af_clean is not None and af_cloak is not None:
                af_sim = cosine_similarity(af_clean, af_cloak)
                af_match = af_sim >= self.arcface_threshold

        return ComparisonResult(
            facenet_similarity=fn_sim,
            facenet_match=fn_match,
            arcface_similarity=af_sim,
            arcface_match=af_match,
            clean_face_detected=clean_det,
            cloaked_face_detected=cloak_det,
            facenet_threshold=self.facenet_threshold,
            arcface_threshold=self.arcface_threshold,
        )

    def compare_folders(
        self,
        clean_dir: Union[str, Path],
        cloaked_dir: Union[str, Path],
        detect_face: bool = True,
    ) -> pd.DataFrame:
        """Evaluate matching image pairs across ``clean_dir`` and ``cloaked_dir``."""
        c_dir = Path(clean_dir)
        k_dir = Path(cloaked_dir)
        if not c_dir.is_dir():
            raise FileNotFoundError(f"Clean directory not found: {c_dir}")
        if not k_dir.is_dir():
            raise FileNotFoundError(f"Cloaked directory not found: {k_dir}")

        clean_files = sorted(
            p for p in c_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        cloak_map = {
            p.stem: p
            for p in k_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }

        pairs: List[Tuple[Path, Path]] = []
        for cp in clean_files:
            if cp.stem in cloak_map:
                pairs.append((cp, cloak_map[cp.stem]))

        if not pairs:
            cloak_files = sorted(
                p for p in k_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if len(clean_files) == len(cloak_files) and len(clean_files) > 0:
                pairs = list(zip(clean_files, cloak_files))

        if not pairs:
            raise FileNotFoundError(
                f"No matching image pairs found between '{c_dir}' and '{k_dir}'."
            )

        rows: List[Dict[str, Any]] = []
        for clean_path, cloak_path in pairs:
            clean_bgr = cv2.imread(str(clean_path))
            cloak_bgr = cv2.imread(str(cloak_path))
            if clean_bgr is None or cloak_bgr is None:
                continue
            res = self.compare_images(clean_bgr, cloak_bgr, detect_face=detect_face)
            rows.append(
                {
                    "clean_file": clean_path.name,
                    "cloaked_file": cloak_path.name,
                    **res.to_dict(),
                }
            )

        return pd.DataFrame(rows)

    def evaluate_transferability(
        self,
        clean_bgr: np.ndarray,
        cloaked_bgr: np.ndarray,
        recognizers: Tuple[str, ...] = ("facenet", "arcface"),
        detect_face: bool = True,
        onnx_arcface_backend: Optional[ONNXArcFaceBackend] = None,
    ) -> List[RecognizerTransferResult]:
        """Evaluate clean vs. cloaked similarity & protection across multiple recognizers."""
        from .protection_score import map_similarity_to_protection

        results: List[RecognizerTransferResult] = []
        onnx_backend = onnx_arcface_backend

        for rec_name in recognizers:
            key = rec_name.lower().strip()
            if key == "facenet":
                c_emb, _ = self.facenet.extract_embedding(clean_bgr, detect_face=detect_face)
                k_emb, _ = self.facenet.extract_embedding(cloaked_bgr, detect_face=detect_face)
                if c_emb is None or k_emb is None:
                    results.append(
                        RecognizerTransferResult(
                            recognizer="FaceNet",
                            status="no_face_detected",
                            clean_similarity=None,
                            cloaked_similarity=None,
                            protection_score=None,
                            is_protected=None,
                            threshold=self.facenet_threshold,
                            note="Face not detected by MTCNN",
                        )
                    )
                else:
                    clean_sim = cosine_similarity(c_emb, c_emb)
                    cloak_sim = cosine_similarity(c_emb, k_emb)
                    prot = map_similarity_to_protection(cloak_sim, threshold=self.facenet_threshold)
                    results.append(
                        RecognizerTransferResult(
                            recognizer="FaceNet",
                            status="ok",
                            clean_similarity=clean_sim,
                            cloaked_similarity=cloak_sim,
                            protection_score=prot,
                            is_protected=bool(cloak_sim < self.facenet_threshold),
                            threshold=self.facenet_threshold,
                        )
                    )
            elif key == "arcface":
                if self.arcface is None:
                    self.arcface = ArcFaceBackend()
                if not self.arcface.available:
                    results.append(
                        RecognizerTransferResult(
                            recognizer="ArcFace",
                            status="skipped_unavailable",
                            clean_similarity=None,
                            cloaked_similarity=None,
                            protection_score=None,
                            is_protected=None,
                            threshold=self.arcface_threshold,
                            note=self.arcface.status_message,
                        )
                    )
                    continue
                c_emb = self.arcface.extract_embedding(clean_bgr)
                k_emb = self.arcface.extract_embedding(cloaked_bgr)
                if c_emb is None or k_emb is None:
                    results.append(
                        RecognizerTransferResult(
                            recognizer="ArcFace",
                            status="no_face_detected",
                            clean_similarity=None,
                            cloaked_similarity=None,
                            protection_score=None,
                            is_protected=None,
                            threshold=self.arcface_threshold,
                            note="Face not detected by InsightFace",
                        )
                    )
                else:
                    clean_sim = cosine_similarity(c_emb, c_emb)
                    cloak_sim = cosine_similarity(c_emb, k_emb)
                    prot = map_similarity_to_protection(cloak_sim, threshold=self.arcface_threshold)
                    results.append(
                        RecognizerTransferResult(
                            recognizer="ArcFace",
                            status="ok",
                            clean_similarity=clean_sim,
                            cloaked_similarity=cloak_sim,
                            protection_score=prot,
                            is_protected=bool(cloak_sim < self.arcface_threshold),
                            threshold=self.arcface_threshold,
                        )
                    )
            elif key in ("onnx", "onnx_arcface"):
                if onnx_backend is None:
                    onnx_backend = ONNXArcFaceBackend()
                if not onnx_backend.available:
                    results.append(
                        RecognizerTransferResult(
                            recognizer="ONNX-ArcFace",
                            status="skipped_unavailable",
                            clean_similarity=None,
                            cloaked_similarity=None,
                            protection_score=None,
                            is_protected=None,
                            threshold=self.arcface_threshold,
                            note=onnx_backend.status_message,
                        )
                    )
                    continue
                c_emb = onnx_backend.extract_embedding(clean_bgr)
                k_emb = onnx_backend.extract_embedding(cloaked_bgr)
                if c_emb is None or k_emb is None:
                    results.append(
                        RecognizerTransferResult(
                            recognizer="ONNX-ArcFace",
                            status="no_face_detected",
                            clean_similarity=None,
                            cloaked_similarity=None,
                            protection_score=None,
                            is_protected=None,
                            threshold=self.arcface_threshold,
                        )
                    )
                else:
                    clean_sim = cosine_similarity(c_emb, c_emb)
                    cloak_sim = cosine_similarity(c_emb, k_emb)
                    prot = map_similarity_to_protection(cloak_sim, threshold=self.arcface_threshold)
                    results.append(
                        RecognizerTransferResult(
                            recognizer="ONNX-ArcFace",
                            status="ok",
                            clean_similarity=clean_sim,
                            cloaked_similarity=cloak_sim,
                            protection_score=prot,
                            is_protected=bool(cloak_sim < self.arcface_threshold),
                            threshold=self.arcface_threshold,
                        )
                    )
            else:
                raise ValueError(f"Unsupported recognizer '{rec_name}'.")

        return results

    def evaluate_targeted(
        self,
        clean_bgr: np.ndarray,
        cloaked_bgr: np.ndarray,
        target_bgr: np.ndarray,
        detect_face: bool = True,
    ) -> TargetedEvalResult:
        """Score targeted cloaking: source identity evasion + decoy target alignment."""
        from .protection_score import map_similarity_to_protection

        c_emb, _ = self.facenet.extract_embedding(clean_bgr, detect_face=detect_face)
        k_emb, _ = self.facenet.extract_embedding(cloaked_bgr, detect_face=detect_face)
        t_emb, _ = self.facenet.extract_embedding(target_bgr, detect_face=detect_face)

        src_clean: Optional[float] = None
        src_cloak: Optional[float] = None
        src_drop: Optional[float] = None
        src_prot: Optional[float] = None
        src_is_prot: Optional[bool] = None
        if c_emb is not None and k_emb is not None:
            src_clean = cosine_similarity(c_emb, c_emb)
            src_cloak = cosine_similarity(c_emb, k_emb)
            src_drop = float(src_clean - src_cloak)
            src_prot = map_similarity_to_protection(src_cloak, threshold=self.facenet_threshold)
            src_is_prot = bool(src_cloak < self.facenet_threshold)

        tgt_clean: Optional[float] = cosine_similarity(c_emb, t_emb) if (c_emb is not None and t_emb is not None) else None
        tgt_cloak: Optional[float] = cosine_similarity(k_emb, t_emb) if (k_emb is not None and t_emb is not None) else None
        tgt_gain: Optional[float] = (
            float(tgt_cloak - tgt_clean) if (tgt_clean is not None and tgt_cloak is not None) else None
        )

        return TargetedEvalResult(
            source_clean_similarity=src_clean,
            source_cloaked_similarity=src_cloak,
            source_evasion_drop=src_drop,
            source_protection_score=src_prot,
            source_is_protected=src_is_prot,
            target_clean_similarity=tgt_clean,
            target_cloaked_similarity=tgt_cloak,
            target_alignment_gain=tgt_gain,
            threshold=self.facenet_threshold,
        )
