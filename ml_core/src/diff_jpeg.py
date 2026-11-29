"""Self-contained differentiable JPEG (DiffJPEG) module in PyTorch."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard ITU-T.81 luminance & chrominance 8x8 quantization tables.
_LUMA_Q_TABLE = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
]

_CHROMA_Q_TABLE = [
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
]


def _build_dct_matrix(n: int = 8) -> torch.Tensor:
    """Return the orthonormal n x n 1D Type-II DCT transform matrix."""
    mat = torch.zeros((n, n), dtype=torch.float32)
    for u in range(n):
        alpha = math.sqrt(1.0 / n) if u == 0 else math.sqrt(2.0 / n)
        for x in range(n):
            mat[u, x] = alpha * math.cos(math.pi * (2 * x + 1) * u / (2 * n))
    return mat


def _differentiable_round(x: torch.Tensor, mode: str = "ste") -> torch.Tensor:
    """Quantization rounding supporting Straight-Through Estimator or Shin's cubic."""
    rounded = torch.round(x)
    if mode == "ste":
        return x + (rounded - x).detach()
    if mode == "shin":
        return rounded + (x - rounded) ** 3
    raise ValueError(f"Unsupported rounding mode '{mode}'. Expected 'ste' or 'shin'.")


class DiffJPEG(nn.Module):
    """Differentiable JPEG compression layer (RGB -> YCbCr -> 8x8 DCT -> Quant -> IDCT -> RGB).

    Supports randomized JPEG quality ``Q`` in ``quality_range`` (default ``[50, 95]``)
    so adversarial perturbations remain robust after social-media / messaging compression.
    """

    def __init__(
        self,
        quality_range: Tuple[int, int] = (50, 95),
        fixed_quality: Optional[int] = None,
        rounding_mode: str = "ste",
    ) -> None:
        super().__init__()
        q_lo, q_hi = quality_range
        if not (1 <= q_lo <= q_hi <= 100):
            raise ValueError(f"quality_range must be within [1, 100], got {quality_range}.")
        if fixed_quality is not None and not (1 <= fixed_quality <= 100):
            raise ValueError(f"fixed_quality must be within [1, 100], got {fixed_quality}.")

        self.quality_range = (int(q_lo), int(q_hi))
        self.fixed_quality = int(fixed_quality) if fixed_quality is not None else None
        self.rounding_mode = rounding_mode

        self.register_buffer("dct_mat", _build_dct_matrix(8))
        self.register_buffer("luma_q", torch.tensor(_LUMA_Q_TABLE, dtype=torch.float32))
        self.register_buffer("chroma_q", torch.tensor(_CHROMA_Q_TABLE, dtype=torch.float32))

    def _scaled_q_table(self, base_table: torch.Tensor, quality: int) -> torch.Tensor:
        scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
        return torch.floor((base_table * scale + 50.0) / 100.0).clamp(1.0, 255.0)

    @staticmethod
    def _rgb_to_ycbcr(rgb_255: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = rgb_255[:, 0:1]
        g = rgb_255[:, 1:2]
        b = rgb_255[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
        return y, cb, cr

    @staticmethod
    def _ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
        cb_shift = cb - 128.0
        cr_shift = cr - 128.0
        r = y + 1.402 * cr_shift
        g = y - 0.344136 * cb_shift - 0.714136 * cr_shift
        b = y + 1.772 * cb_shift
        return torch.cat([r, g, b], dim=1)

    def _block_dct_quant_idct(
        self,
        channel: torch.Tensor,
        q_table: torch.Tensor,
    ) -> torch.Tensor:
        """Process a (B, 1, H, W) channel (H, W divisible by 8) via 8x8 DCT + quant."""
        b, _, h, w = channel.shape
        nh, nw = h // 8, w // 8

        blocks = (channel - 128.0).view(b, nh, 8, nw, 8).permute(0, 1, 3, 2, 4)
        c = self.dct_mat.to(dtype=channel.dtype)
        # Forward 2D DCT: C @ block @ C^T
        dct = torch.matmul(torch.matmul(c, blocks), c.t())

        q = q_table.to(dtype=channel.dtype).view(1, 1, 1, 8, 8)
        quantized = _differentiable_round(dct / q, mode=self.rounding_mode)
        dequantized = quantized * q

        # Inverse 2D DCT: C^T @ deq @ C
        rec_blocks = torch.matmul(torch.matmul(c.t(), dequantized), c) + 128.0
        return rec_blocks.permute(0, 1, 3, 2, 4).contiguous().view(b, 1, h, w)

    def forward(self, x_01: torch.Tensor, quality: Optional[int] = None) -> torch.Tensor:
        """Compress and decompress ``x_01`` of shape (B, 3, H, W) in [0, 1]."""
        if quality is None:
            if self.fixed_quality is not None:
                q_val = self.fixed_quality
            else:
                q_lo, q_hi = self.quality_range
                q_val = int(torch.randint(q_lo, q_hi + 1, (1,), device=x_01.device).item())
        else:
            q_val = int(quality)

        _, _, orig_h, orig_w = x_01.shape
        pad_h = (16 - (orig_h % 16)) % 16
        pad_w = (16 - (orig_w % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            x_01 = F.pad(x_01, (0, pad_w, 0, pad_h), mode="replicate")

        rgb_255 = torch.clamp(x_01, 0.0, 1.0) * 255.0
        y, cb, cr = self._rgb_to_ycbcr(rgb_255)

        # 4:2:0 chroma subsampling
        cb_sub = F.avg_pool2d(cb, kernel_size=2, stride=2)
        cr_sub = F.avg_pool2d(cr, kernel_size=2, stride=2)

        q_luma = self._scaled_q_table(self.luma_q, q_val)
        q_chroma = self._scaled_q_table(self.chroma_q, q_val)

        y_rec = self._block_dct_quant_idct(y, q_luma)
        cb_rec_sub = self._block_dct_quant_idct(cb_sub, q_chroma)
        cr_rec_sub = self._block_dct_quant_idct(cr_sub, q_chroma)

        cb_rec = F.interpolate(
            cb_rec_sub, size=y_rec.shape[-2:], mode="bilinear", align_corners=False
        )
        cr_rec = F.interpolate(
            cr_rec_sub, size=y_rec.shape[-2:], mode="bilinear", align_corners=False
        )

        rgb_rec = self._ycbcr_to_rgb(y_rec, cb_rec, cr_rec) / 255.0
        if pad_h > 0 or pad_w > 0:
            rgb_rec = rgb_rec[:, :, :orig_h, :orig_w]
        return torch.clamp(rgb_rec, 0.0, 1.0)
