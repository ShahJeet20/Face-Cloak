"""Frozen face recognition model wrappers and identity centroid computation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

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
    """Base interface for differentiable frozen face recognition models.

    Designed for Phase 2 ensemble support (FaceNet + ArcFace).
    """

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
