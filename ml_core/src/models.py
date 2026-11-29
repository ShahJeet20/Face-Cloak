"""Frozen face recognition model wrappers (FaceNet + ArcFace) and ensemble encoder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Auto-detect CUDA when available unless an explicit device is requested."""
    arg = device_arg.lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda), but no CUDA GPU is available.")
    return torch.device(arg)


class FaceEncoder(ABC, nn.Module):
    """Base interface for differentiable frozen face recognition models."""

    name: str

    @abstractmethod
    def embed(self, images_01: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized embeddings for (B, 3, H, W) RGB images in [0, 1]."""

    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        return self.embed(images_01)

    @torch.no_grad()
    def compute_centroid(
        self,
        images_01: torch.Tensor,
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Compute L2-normalized mean embedding across clean enrollment images."""
        if images_01.ndim != 4 or images_01.shape[0] == 0:
            raise ValueError(f"Expected non-empty (N, 3, H, W) batch, got {tuple(images_01.shape)}.")

        embeddings = []
        model_device = next(self.parameters()).device
        for start in range(0, images_01.shape[0], batch_size):
            batch = images_01[start : start + batch_size].to(model_device)
            emb = self.embed(batch)
            embeddings.append(emb)

        all_emb = torch.cat(embeddings, dim=0)
        mean_emb = all_emb.mean(dim=0, keepdim=True)
        return F.normalize(mean_emb, p=2, dim=1)

    @torch.no_grad()
    def compute_per_sample_embeddings(
        self,
        images_01: torch.Tensor,
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Compute clean L2-normalized (N, D) identity embeddings for each input image."""
        if images_01.ndim != 4 or images_01.shape[0] == 0:
            raise ValueError(f"Expected non-empty (N, 3, H, W) batch, got {tuple(images_01.shape)}.")

        embeddings = []
        model_device = next(self.parameters()).device
        for start in range(0, images_01.shape[0], batch_size):
            batch = images_01[start : start + batch_size].to(model_device)
            embeddings.append(self.embed(batch))
        return torch.cat(embeddings, dim=0)


class FaceNetWrapper(FaceEncoder):
    """Frozen InceptionResnetV1 (VGGFace2) wrapper producing 512-D unit embeddings."""

    def __init__(
        self,
        pretrained: str = "vggface2",
        device: Optional[torch.device] = None,
        backbone: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.name = f"FaceNet({pretrained})"
        self.device = device if device is not None else resolve_device("auto")

        if backbone is not None:
            self.backbone = backbone
        else:
            from facenet_pytorch import InceptionResnetV1

            self.backbone = InceptionResnetV1(pretrained=pretrained)

        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.to(self.device)

    @staticmethod
    def _preprocess(images_01: torch.Tensor) -> torch.Tensor:
        """Match facenet-pytorch fixed_image_standardization differentiably."""
        if images_01.shape[-2:] != (160, 160):
            images_01 = F.interpolate(
                images_01, size=(160, 160), mode="bilinear", align_corners=False
            )
        # fixed_image_standardization maps [0, 255] -> (x - 127.5) / 128.0
        return (images_01 * 255.0 - 127.5) / 128.0

    def embed(self, images_01: torch.Tensor) -> torch.Tensor:
        standardized = self._preprocess(images_01)
        raw_emb = self.backbone(standardized)
        return F.normalize(raw_emb, p=2, dim=1)


class _SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block used in IR-SE50 ArcFace."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, padding=0, bias=True)
        self.prelu = nn.PReLU(hidden)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = self.fc1(scale)
        scale = self.prelu(scale)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class _IRSEBottleneck(nn.Module):
    """Residual IR-SE unit compatible with standard PyTorch ArcFace checkpoints."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True) -> None:
        super().__init__()
        if in_ch == out_ch and stride == 1:
            self.shortcut_layer: nn.Module = nn.Identity()
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers: List[nn.Module] = [
            nn.BatchNorm2d(in_ch),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PReLU(out_ch),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if use_se:
            layers.append(_SEBlock(out_ch))
        self.res_layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


class IRSE50Backbone(nn.Module):
    """Differentiable IR-SE50 ArcFace backbone accepting (B, 3, 112, 112) inputs."""

    def __init__(self, emb_dim: int = 512, use_se: bool = True) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        stages = [
            (64, 64, 3),
            (64, 128, 4),
            (128, 256, 14),
            (256, 512, 3),
        ]
        blocks: List[nn.Module] = []
        for in_ch, out_ch, num_units in stages:
            blocks.append(_IRSEBottleneck(in_ch, out_ch, stride=2, use_se=use_se))
            for _ in range(1, num_units):
                blocks.append(_IRSEBottleneck(out_ch, out_ch, stride=1, use_se=use_se))
        self.body = nn.Sequential(*blocks)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(0.0),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.input_layer(x)
        feat = self.body(feat)
        return self.output_layer(feat)


class _LightweightArcFaceFallback(nn.Module):
    """Fast deterministic CNN surrogate on 112x112 inputs when ArcFace weights are absent."""

    def __init__(self, emb_dim: int = 512, seed: int = 1337) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.PReLU(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.PReLU(128),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, emb_dim),
        )
        # Initialize Conv/Linear weights deterministically without mutating global RNG or zeroing BN gamma.
        gen = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(mod.weight, generator=gen)
                    if mod.bias is not None:
                        mod.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


def _find_default_arcface_weights() -> Optional[Path]:
    """Search common local locations for pretrained PyTorch/ONNX ArcFace weights."""
    ml_core_dir = Path(__file__).resolve().parent.parent
    candidates = [
        ml_core_dir / "weights" / "arcface_ir_se50.pth",
        ml_core_dir / "weights" / "arcface_r50.pth",
        ml_core_dir / "weights" / "model_ir_se50.pth",
        ml_core_dir / "weights" / "w600k_r50.onnx",
        Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


class ArcFaceWrapper(FaceEncoder):
    """Differentiable ArcFace wrapper producing 512-D unit embeddings from [0, 1] RGB.

    Handles differentiable bilinear resizing to ``112x112`` and ``[-1, 1]``
    normalization inside ``embed()`` so gradients flow cleanly back to ``160x160``
    perturbations. Gracefully falls back to a lightweight deterministic CNN
    surrogate if local ArcFace weights are unavailable and ``allow_fallback=True``.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
        backbone: Optional[nn.Module] = None,
        allow_fallback: bool = True,
    ) -> None:
        super().__init__()
        self.device = device if device is not None else resolve_device("auto")
        self.using_fallback: bool = False
        self.status_message: str = ""

        if backbone is not None:
            self.backbone = backbone
            self.name = "ArcFace(custom)"
            self.status_message = "ArcFace initialized with custom differentiable backbone."
        else:
            resolved_weights = (
                Path(weights_path) if weights_path is not None else _find_default_arcface_weights()
            )
            if weights_path is not None and (resolved_weights is None or not resolved_weights.is_file()):
                if not allow_fallback:
                    raise FileNotFoundError(f"ArcFace weights file not found: {weights_path}")
                resolved_weights = None

            loaded = self._try_load_backbone(resolved_weights)
            if loaded is not None:
                self.backbone = loaded
                self.name = f"ArcFace({resolved_weights.name})"  # type: ignore[union-attr]
                self.status_message = f"ArcFace weights loaded from '{resolved_weights}'."
            else:
                if not allow_fallback:
                    raise FileNotFoundError(
                        "No local ArcFace weights found (expected e.g. ml_core/weights/arcface_ir_se50.pth "
                        "or ~/.insightface/models/buffalo_l/w600k_r50.onnx) and allow_fallback=False."
                    )
                self.backbone = _LightweightArcFaceFallback(emb_dim=512)
                self.using_fallback = True
                self.name = "ArcFace(fallback-surrogate)"
                self.status_message = (
                    "ArcFace weights not found locally; using lightweight deterministic "
                    "differentiable surrogate on 112x112 inputs."
                )

        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.to(self.device)

    @staticmethod
    def _try_load_backbone(weights_path: Optional[Path]) -> Optional[nn.Module]:
        if weights_path is None or not weights_path.is_file():
            return None

        if weights_path.suffix.lower() == ".onnx":
            try:
                import onnx
                from onnx2torch import convert

                onnx_model = onnx.load(str(weights_path))
                return convert(onnx_model)
            except Exception:
                return None

        try:
            ckpt: Any = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception:
            try:
                ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            except Exception:
                return None

        if isinstance(ckpt, nn.Module):
            return ckpt

        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else None
        if not isinstance(state_dict, dict):
            return None

        cleaned = {
            (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
        }
        model = IRSE50Backbone(emb_dim=512, use_se=True)
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        if len(missing) > len(model.state_dict()) * 0.5:
            return None
        _ = unexpected
        return model

    @staticmethod
    def _preprocess(images_01: torch.Tensor) -> torch.Tensor:
        """Differentiably resize RGB [0, 1] to 112x112 and normalize to [-1, 1]."""
        if images_01.shape[-2:] != (112, 112):
            images_01 = F.interpolate(
                images_01, size=(112, 112), mode="bilinear", align_corners=False
            )
        return images_01 * 2.0 - 1.0

    def embed(self, images_01: torch.Tensor) -> torch.Tensor:
        standardized = self._preprocess(images_01)
        raw_emb = self.backbone(standardized)
        return F.normalize(raw_emb, p=2, dim=1)


class EnsembleFaceEncoder(FaceEncoder):
    """Joint multi-model differentiable ensemble (e.g., FaceNet + ArcFace)."""

    def __init__(
        self,
        encoders: Sequence[FaceEncoder],
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        if not encoders:
            raise ValueError("EnsembleFaceEncoder requires at least one FaceEncoder.")
        self.encoders = nn.ModuleList(encoders)

        if weights is None:
            raw_w = [1.0 / len(encoders)] * len(encoders)
        else:
            if len(weights) != len(encoders):
                raise ValueError("weights length must match encoders length.")
            total = float(sum(weights))
            if total <= 0.0:
                raise ValueError("weights sum must be > 0.")
            raw_w = [float(w) / total for w in weights]

        self.weights: Tuple[float, ...] = tuple(raw_w)
        self.name = "Ensemble(" + "+".join(enc.name for enc in encoders) + ")"

    def embed_per_model(self, images_01: torch.Tensor) -> List[torch.Tensor]:
        return [enc.embed(images_01) for enc in self.encoders]

    @torch.no_grad()
    def compute_centroids(
        self,
        images_01: torch.Tensor,
        batch_size: int = 16,
    ) -> List[torch.Tensor]:
        return [enc.compute_centroid(images_01, batch_size=batch_size) for enc in self.encoders]

    @torch.no_grad()
    def compute_per_sample_embeddings(
        self,
        images_01: torch.Tensor,
        batch_size: int = 16,
    ) -> List[torch.Tensor]:
        return [enc.compute_per_sample_embeddings(images_01, batch_size=batch_size) for enc in self.encoders]

    def embed(self, images_01: torch.Tensor) -> torch.Tensor:
        """Return weighted concatenated unit embedding across all ensemble models."""
        parts = [
            (w**0.5) * enc.embed(images_01)
            for enc, w in zip(self.encoders, self.weights)
        ]
        return F.normalize(torch.cat(parts, dim=1), p=2, dim=1)

    def weighted_cosine_similarity(
        self,
        images_01: torch.Tensor,
        centroids: Sequence[torch.Tensor],
        adaptive: bool = False,
        temperature: float = 3.0,
        balance_identities: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute weighted mean cosine similarity and per-model cosine similarities.

        When ``adaptive=True``, dynamically concentrates gradient weight onto whichever
        model currently has higher cosine similarity (harder to fool). When
        ``balance_identities=True``, puts smooth extra pressure on faces with higher
        residual similarity so all identities are pushed below threshold together.
        """
        per_model: Dict[str, torch.Tensor] = {}
        sims: List[torch.Tensor] = []
        for enc, centroid in zip(self.encoders, centroids):
            emb = enc.embed(images_01)
            per_face = (emb * centroid.to(emb.device)).sum(dim=1)
            if balance_identities and per_face.numel() > 1:
                id_weights = torch.softmax(per_face.detach() * 4.0, dim=0)
                cos = 0.65 * per_face.mean() + 0.35 * (id_weights * per_face).sum()
            else:
                cos = per_face.mean()
            per_model[enc.name] = cos
            sims.append(cos)

        if adaptive and len(sims) > 1:
            with torch.no_grad():
                scores = torch.stack([s.detach() for s in sims])
                dyn_weights = torch.softmax(scores * float(temperature), dim=0)
            total = sum(w * s for w, s in zip(dyn_weights, sims))
        else:
            total = sum(w * s for w, s in zip(self.weights, sims))

        return total, per_model
