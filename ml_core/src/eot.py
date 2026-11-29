"""Differentiable Expectation over Transformation (EoT) augmentation pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class EoTConfig:
    """Hyperparameters for differentiable physical/call-channel augmentations."""

    brightness_jitter: float = 0.12
    contrast_jitter: float = 0.15
    max_rotation_deg: float = 12.0
    scale_range: Tuple[float, float] = (0.94, 1.06)
    max_translate: float = 0.04
    blur_prob: float = 0.5
    blur_kernel_size: int = 5
    blur_sigma_range: Tuple[float, float] = (0.25, 1.15)
    max_noise_std: float = 0.025


def _gaussian_kernel_2d(
    kernel_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a normalized depthwise 2D Gaussian kernel of shape (3, 1, k, k)."""
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * max(sigma, 1e-4) ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)


class EoTPipeline(nn.Module):
    """Applies randomized differentiable transforms to (B, 3, H, W) images in [0, 1]."""

    def __init__(self, config: EoTConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else EoTConfig()
        if self.config.blur_kernel_size % 2 == 0 or self.config.blur_kernel_size < 3:
            raise ValueError("blur_kernel_size must be an odd integer >= 3.")

    def _random_brightness_contrast(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        cfg = self.config
        contrast = 1.0 + (
            torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        ) * cfg.contrast_jitter
        brightness = (
            torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        ) * cfg.brightness_jitter
        return torch.clamp((x - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)

    def _random_gaussian_blur(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if cfg.blur_prob <= 0.0:
            return x
        sigma_lo, sigma_hi = cfg.blur_sigma_range
        sigma = float(
            sigma_lo + torch.rand(1, device=x.device).item() * (sigma_hi - sigma_lo)
        )
        kernel = _gaussian_kernel_2d(
            cfg.blur_kernel_size, sigma, device=x.device, dtype=x.dtype
        )
        pad = cfg.blur_kernel_size // 2
        blurred = F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), kernel, groups=3)

        apply_mask = (
            torch.rand((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype) < cfg.blur_prob
        ).to(x.dtype)
        return apply_mask * blurred + (1.0 - apply_mask) * x

    def _random_affine(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        cfg = self.config
        max_rad = math.radians(cfg.max_rotation_deg)
        angles = (
            torch.rand((b,), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        ) * max_rad
        s_lo, s_hi = cfg.scale_range
        scales = s_lo + torch.rand((b,), device=x.device, dtype=x.dtype) * (s_hi - s_lo)
        tx = (
            torch.rand((b,), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        ) * cfg.max_translate
        ty = (
            torch.rand((b,), device=x.device, dtype=x.dtype) * 2.0 - 1.0
        ) * cfg.max_translate

        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales

        theta = torch.zeros((b, 2, 3), device=x.device, dtype=x.dtype)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=(b, 3, h, w), align_corners=False)
        return F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

    def _random_gaussian_noise(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.max_noise_std <= 0.0:
            return x
        b = x.shape[0]
        std = (
            torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype)
            * self.config.max_noise_std
        )
        noise = torch.randn_like(x) * std
        return torch.clamp(x + noise, 0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._random_affine(x)
        x = self._random_gaussian_blur(x)
        x = self._random_brightness_contrast(x)
        x = self._random_gaussian_noise(x)
        return torch.clamp(x, 0.0, 1.0)
