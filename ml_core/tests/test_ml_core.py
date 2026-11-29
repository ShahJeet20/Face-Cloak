"""Offline unit tests for Phase 1 ml_core modules using synthetic tensors."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ML_CORE_DIR = Path(__file__).resolve().parent.parent
if str(ML_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_CORE_DIR))

from src.diff_jpeg import DiffJPEG  # noqa: E402
from src.eot import EoTConfig, EoTPipeline  # noqa: E402
from src.models import FaceNetWrapper  # noqa: E402
from src.optimizer import (  # noqa: E402
    AdversarialOptimizer,
    OptimizationConfig,
    cloak_image,
)


class _DummyBackbone(nn.Module):
    """Lightweight deterministic CNN standing in for InceptionResnetV1 in fast tests."""

    def __init__(self, emb_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TestEoTAndDiffJPEG(unittest.TestCase):
    def test_eot_preserves_shape_range_and_gradients(self) -> None:
        torch.manual_seed(0)
        eot = EoTPipeline(EoTConfig())
        x = torch.rand((2, 3, 160, 160), requires_grad=True)
        out = eot(x)

        self.assertEqual(out.shape, (2, 3, 160, 160))
        self.assertGreaterEqual(float(out.min().item()), 0.0)
        self.assertLessEqual(float(out.max().item()), 1.0)

        loss = out.mean()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)

    def test_diff_jpeg_is_differentiable_and_approximates_identity_at_high_q(self) -> None:
        jpeg = DiffJPEG(fixed_quality=95)
        # Use a smooth synthetic image: 4:2:0 chroma subsampling intentionally
        # averages 2x2 chroma neighborhoods and does not preserve pixelwise white noise.
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, 160),
            torch.linspace(0.0, 1.0, 160),
            indexing="ij",
        )
        base = torch.stack(
            [
                0.5 + 0.4 * torch.sin(3.0 * xx) * torch.cos(2.0 * yy),
                0.5 + 0.4 * torch.cos(2.0 * xx + yy),
                0.5 + 0.4 * torch.sin(2.5 * yy),
            ],
            dim=0,
        )
        x = base.unsqueeze(0).repeat(2, 1, 1, 1).clone().detach().requires_grad_(True)
        out = jpeg(x)

        self.assertEqual(out.shape, (2, 3, 160, 160))
        self.assertGreaterEqual(float(out.min().item()), 0.0)
        self.assertLessEqual(float(out.max().item()), 1.0)

        mae = float((out - x).abs().mean().item())
        self.assertLess(mae, 0.05)

        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)


class TestPGDOptimizerAndExports(unittest.TestCase):
    def test_pgd_decreases_loss_and_exports_valid_artifacts(self) -> None:
        torch.manual_seed(42)
        encoder = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        images = torch.rand((4, 3, 160, 160))

        # Use SSIM perceptual constraint & stub LPIPS evaluation so test runs offline fast.
        eps = 16.0 / 255.0
        cfg = OptimizationConfig(
            eps=eps,
            steps=20,
            batch_size=4,
            lr=0.01,
            perceptual_metric="ssim",
            perceptual_weight=0.2,
            use_diff_jpeg=True,
            seed=42,
        )

        dummy_lpips = lambda a, b: (a - b).abs().mean(dim=(1, 2, 3))
        opt = AdversarialOptimizer(
            encoder=encoder,
            config=cfg,
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            res = opt.optimize(
                images,
                output_dir=out_dir,
                show_progress=False,
                eval_lpips=True,
            )

            # Loss & similarity dropped
            self.assertLess(res.loss_history[-1], res.loss_history[0])
            self.assertLess(res.cloaked_cosine_similarity, res.clean_cosine_similarity)

            # L_inf bound respected
            self.assertLessEqual(float(res.perturbation_tensor.abs().max().item()), eps + 1e-6)

            # Output .npy matches Person 1 contract: (160, 160, 3) float32 in [-1.0, 1.0]
            self.assertTrue((out_dir / "perturbation.npy").exists())
            self.assertTrue((out_dir / "metadata.json").exists())
            self.assertTrue((out_dir / "preview.png").exists())

            loaded = np.load(out_dir / "perturbation.npy")
            self.assertEqual(loaded.shape, (160, 160, 3))
            self.assertEqual(loaded.dtype, np.float32)
            self.assertGreaterEqual(float(loaded.min()), -1.0 - 1e-6)
            self.assertLessEqual(float(loaded.max()), 1.0 + 1e-6)

            meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
            for key in (
                "clean_cosine_similarity",
                "cloaked_cosine_similarity",
                "final_ssim",
                "final_lpips",
                "eps",
                "runtime_sec",
            ):
                self.assertIn(key, meta)

            # Verify Person 3 single-image hook
            img_bgr = np.full((160, 160, 3), 128, dtype=np.uint8)
            cloaked_bgr = cloak_image(
                img_bgr,
                out_dir / "perturbation.npy",
                strength=1.0,
                detect_face=False,
            )
            self.assertEqual(cloaked_bgr.shape, img_bgr.shape)
            self.assertEqual(cloaked_bgr.dtype, np.uint8)
            self.assertFalse(np.array_equal(cloaked_bgr, img_bgr))


if __name__ == "__main__":
    unittest.main()
