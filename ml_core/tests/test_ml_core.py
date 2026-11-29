"""Offline unit tests for Phase 1 ml_core modules using synthetic tensors."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

ML_CORE_DIR = Path(__file__).resolve().parent.parent
if str(ML_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_CORE_DIR))

from src.diff_jpeg import DiffJPEG  # noqa: E402
from src.eot import EoTConfig, EoTPipeline  # noqa: E402
from src.generator import CloakGenerator, export_generator_onnx, verify_generator_onnx  # noqa: E402
from src.models import ArcFaceWrapper, EnsembleFaceEncoder, FaceNetWrapper  # noqa: E402
from src.optimizer import (  # noqa: E402
    AdversarialOptimizer,
    OptimizationConfig,
    cloak_image,
    compute_total_variation_loss,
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


class TestPhase2EnsembleAndGenerator(unittest.TestCase):
    def test_arcface_wrapper_resizes_112_normalizes_and_flows_gradients(self) -> None:
        torch.manual_seed(0)
        # Fallback mode when no weights exist on disk
        arcface = ArcFaceWrapper(weights_path=None, device=torch.device("cpu"), allow_fallback=True)
        self.assertTrue(arcface.using_fallback)

        # Verify strict error if allow_fallback=False and weights missing
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                ArcFaceWrapper(
                    weights_path=Path(tmpdir) / "missing.pth",
                    device=torch.device("cpu"),
                    allow_fallback=False,
                )

            # Verify loading a custom backbone/checkpoint from disk
            custom_ckpt = Path(tmpdir) / "arcface_custom.pth"
            torch.save(arcface.backbone, custom_ckpt)
            loaded_af = ArcFaceWrapper(
                weights_path=custom_ckpt,
                device=torch.device("cpu"),
                allow_fallback=False,
            )
            self.assertFalse(loaded_af.using_fallback)

        # Verify differentiable 160x160 -> 112x112 preprocessing & gradient flow
        x = torch.rand((2, 3, 160, 160), requires_grad=True)
        emb = arcface.embed(x)
        self.assertEqual(emb.shape, (2, 512))
        norms = emb.norm(p=2, dim=1)
        torch.testing.assert_close(norms, torch.ones(2), atol=1e-4, rtol=1e-4)

        emb.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)

    def test_ensemble_facenet_plus_arcface_and_generator_mode(self) -> None:
        torch.manual_seed(7)
        facenet = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        arcface = ArcFaceWrapper(device=torch.device("cpu"), allow_fallback=True)
        ensemble = EnsembleFaceEncoder([facenet, arcface], weights=[0.5, 0.5])

        # Smooth synthetic face-like patterns avoid DiffJPEG white-noise variance.
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 160),
            torch.linspace(-1.0, 1.0, 160),
            indexing="ij",
        )
        images = torch.stack(
            [
                torch.clamp(
                    torch.stack(
                        [
                            0.5 + 0.35 * torch.sin((2.0 + 0.4 * k) * xx + yy),
                            0.5 + 0.35 * torch.cos((1.8 + 0.3 * k) * yy - xx),
                            0.4 + 0.30 * torch.exp(-((xx - 0.1 * k) ** 2 + yy**2) * 2.0),
                        ],
                        dim=0,
                    ),
                    0.0,
                    1.0,
                )
                for k in range(4)
            ],
            dim=0,
        )
        eps = 16.0 / 255.0
        dummy_lpips = lambda a, b: (a - b).abs().mean(dim=(1, 2, 3))

        # 1) Joint FaceNet + ArcFace PGD ensemble optimization
        cfg_ens = OptimizationConfig(
            eps=eps,
            steps=20,
            batch_size=4,
            lr=0.01,
            perceptual_metric="ssim",
            perceptual_weight=0.1,
            use_diff_jpeg=True,
            seed=7,
            mode="pgd",
        )
        opt_ens = AdversarialOptimizer(
            encoder=ensemble,
            config=cfg_ens,
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            res = opt_ens.optimize(images, output_dir=out_dir, show_progress=False, eval_lpips=True)
            self.assertLess(res.loss_history[-1], res.loss_history[0])
            self.assertLess(res.cloaked_cosine_similarity, res.clean_cosine_similarity)
            self.assertIsNotNone(res.model_metrics)
            self.assertEqual(len(res.model_metrics), 2)
            self.assertLessEqual(float(res.perturbation_tensor.abs().max().item()), eps + 1e-6)
            loaded = np.load(out_dir / "perturbation.npy")
            self.assertEqual(loaded.shape, (160, 160, 3))
            self.assertEqual(loaded.dtype, np.float32)

        # 2) Neural generator mode (--mode generator)
        cfg_gen = OptimizationConfig(
            eps=eps,
            steps=10,
            batch_size=4,
            lr=0.005,
            perceptual_metric="ssim",
            perceptual_weight=0.1,
            use_diff_jpeg=False,
            seed=7,
            mode="generator",
        )
        opt_gen = AdversarialOptimizer(
            encoder=facenet,
            config=cfg_gen,
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            res_gen = opt_gen.optimize(images, output_dir=out_dir, show_progress=False, eval_lpips=True)
            self.assertLess(res_gen.loss_history[-1], res_gen.loss_history[0])
            self.assertLessEqual(float(res_gen.perturbation_tensor.abs().max().item()), eps + 1e-6)
            self.assertTrue((out_dir / "perturbation.npy").exists())
            self.assertTrue((out_dir / "generator.pt").exists())


class TestPhase3Features(unittest.TestCase):
    def test_targeted_optimization_increases_target_similarity(self) -> None:
        torch.manual_seed(11)
        encoder = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 160),
            torch.linspace(-1.0, 1.0, 160),
            indexing="ij",
        )
        # Enrolled images: warm top-left pattern
        base_user = torch.clamp(
            torch.stack(
                [
                    0.7 * (xx < 0).float() + 0.1,
                    0.5 * (yy < 0).float() + 0.1,
                    0.15 * torch.ones_like(xx),
                ],
                dim=0,
            ),
            0.0,
            1.0,
        )
        images = torch.stack([torch.clamp(base_user + 0.02 * k, 0.0, 1.0) for k in range(4)], dim=0)
        # Distinct decoy target: cool bottom-right pattern
        target_decoy = torch.clamp(
            torch.stack(
                [
                    0.15 * torch.ones_like(xx),
                    0.6 * (yy > 0).float() + 0.1,
                    0.8 * (xx > 0).float() + 0.1,
                ],
                dim=0,
            ).unsqueeze(0),
            0.0,
            1.0,
        )

        identity_eot = EoTPipeline(
            EoTConfig(
                brightness_jitter=0.0,
                contrast_jitter=0.0,
                max_rotation_deg=0.0,
                scale_range=(1.0, 1.0),
                max_translate=0.0,
                blur_prob=0.0,
                max_noise_std=0.0,
            )
        )
        cfg = OptimizationConfig(
            eps=16.0 / 255.0,
            steps=25,
            batch_size=4,
            lr=0.015,
            perceptual_metric="ssim",
            perceptual_weight=0.05,
            use_diff_jpeg=False,
            target_weight=2.0,
            seed=11,
        )
        dummy_lpips = lambda a, b: (a - b).abs().mean(dim=(1, 2, 3))
        opt = AdversarialOptimizer(
            encoder=encoder,
            config=cfg,
            eot=identity_eot,
            diff_jpeg=None,
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            res = opt.optimize(
                images,
                output_dir=Path(tmpdir),
                show_progress=False,
                eval_lpips=True,
                target_image_01=target_decoy,
            )
            self.assertIsNotNone(res.target_clean_sim)
            self.assertIsNotNone(res.target_cloaked_sim)
            self.assertGreater(res.target_cloaked_sim, res.target_clean_sim)
            self.assertLess(res.cloaked_cosine_similarity, res.clean_cosine_similarity)
            meta = json.loads((Path(tmpdir) / "metadata.json").read_text(encoding="utf-8"))
            self.assertIn("target_clean_sim", meta)
            self.assertIn("target_cloaked_sim", meta)

    def test_tv_regularization_gradients_and_lower_roughness(self) -> None:
        torch.manual_seed(3)
        eps = 16.0 / 255.0

        # Direct gradient & checkerboard vs smooth check
        delta = (torch.rand((1, 3, 32, 32)) * 2.0 - 1.0) * eps
        delta.requires_grad_(True)
        tv = compute_total_variation_loss(delta, eps=eps)
        tv.backward()
        self.assertIsNotNone(delta.grad)
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertGreater(float(delta.grad.abs().sum().item()), 0.0)

        yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
        checker = (((yy + xx) % 2) * 2.0 - 1.0).float().view(1, 1, 32, 32).repeat(1, 3, 1, 1) * eps
        smooth = torch.ones_like(checker) * (0.5 * eps)
        self.assertGreater(
            float(compute_total_variation_loss(checker, eps=eps).item()),
            float(compute_total_variation_loss(smooth, eps=eps).item()) * 10.0,
        )

        # Optimizer TV penalty lowers spatial roughness
        encoder = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        images = torch.rand((4, 3, 160, 160))
        dummy_lpips = lambda a, b: (a - b).abs().mean(dim=(1, 2, 3))
        identity_eot = EoTPipeline(
            EoTConfig(
                brightness_jitter=0.0,
                contrast_jitter=0.0,
                max_rotation_deg=0.0,
                scale_range=(1.0, 1.0),
                max_translate=0.0,
                blur_prob=0.0,
                max_noise_std=0.0,
            )
        )
        res_no_tv = AdversarialOptimizer(
            encoder=encoder,
            config=OptimizationConfig(
                eps=eps, steps=15, batch_size=4, lr=0.01, perceptual_metric="ssim",
                perceptual_weight=0.1, use_diff_jpeg=False, tv_weight=0.0, seed=5,
            ),
            eot=identity_eot,
            diff_jpeg=None,
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        ).optimize(images, show_progress=False, eval_lpips=False)

        res_tv = AdversarialOptimizer(
            encoder=encoder,
            config=OptimizationConfig(
                eps=eps, steps=15, batch_size=4, lr=0.01, perceptual_metric="ssim",
                perceptual_weight=0.1, use_diff_jpeg=False, tv_weight=0.2, seed=5,
            ),
            eot=identity_eot,
            diff_jpeg=None,
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        ).optimize(images, show_progress=False, eval_lpips=False)

        tv_before = float(compute_total_variation_loss(res_no_tv.perturbation_tensor, eps=eps).item())
        tv_after = float(compute_total_variation_loss(res_tv.perturbation_tensor, eps=eps).item())
        self.assertLess(tv_after, tv_before)

    def test_adaptive_ensemble_and_onnx_export_verification(self) -> None:
        torch.manual_seed(9)
        facenet = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        arcface = ArcFaceWrapper(device=torch.device("cpu"), allow_fallback=True)
        ensemble = EnsembleFaceEncoder([facenet, arcface])
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 160),
            torch.linspace(-1.0, 1.0, 160),
            indexing="ij",
        )
        images = torch.clamp(
            torch.stack([torch.sin(2.0 * xx + k) * 0.4 + 0.5 for k in range(3)], dim=0).unsqueeze(0).repeat(4, 1, 1, 1),
            0.0,
            1.0,
        )
        dummy_lpips = lambda a, b: (a - b).abs().mean(dim=(1, 2, 3))

        res = AdversarialOptimizer(
            encoder=ensemble,
            config=OptimizationConfig(
                eps=16.0 / 255.0,
                steps=12,
                batch_size=4,
                lr=0.01,
                perceptual_metric="ssim",
                perceptual_weight=0.1,
                use_diff_jpeg=False,
                adaptive_ensemble=True,
                seed=9,
            ),
            device=torch.device("cpu"),
            lpips_fn=dummy_lpips,
        ).optimize(images, show_progress=False, eval_lpips=False)
        self.assertLess(res.loss_history[-1], res.loss_history[0])

        gen = CloakGenerator(eps=16.0 / 255.0).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = Path(tmpdir) / "generator.onnx"
            if importlib.util.find_spec("onnx") is not None:
                out = export_generator_onnx(gen, onnx_path, opset_version=17)
                self.assertTrue(out.is_file())
                self.assertGreater(out.stat().st_size, 0)
                ver = verify_generator_onnx(gen, out, num_benchmark_runs=3)
                self.assertGreater(ver["torch_cpu_latency_ms"], 0.0)
                if importlib.util.find_spec("onnxruntime") is not None:
                    self.assertTrue(ver["parity_passed"])
            else:
                with self.assertRaises(ImportError):
                    export_generator_onnx(gen, onnx_path, opset_version=17)

                def _fake_export(_m, _x, f_path, **_kwargs):
                    Path(f_path).write_bytes(b"ONNX_MOCK")

                with mock.patch("torch.onnx.export", side_effect=_fake_export) as mock_exp:
                    out = export_generator_onnx(gen, onnx_path, opset_version=17)
                    self.assertTrue(out.is_file())
                    self.assertEqual(mock_exp.call_args.kwargs["opset_version"], 17)
                    self.assertEqual(
                        mock_exp.call_args.kwargs["dynamic_axes"]["input"], {0: "batch_size"}
                    )

                class _FakeOrtSession:
                    def __init__(self, *_a, **_kw):
                        pass

                    def get_inputs(self):
                        return [SimpleNamespace(name="input")]

                    def run(self, _out, feed):
                        with torch.no_grad():
                            return [gen(torch.from_numpy(feed["input"])).numpy()]

                fake_ort = SimpleNamespace(InferenceSession=_FakeOrtSession)
                with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                    ver = verify_generator_onnx(gen, out, num_benchmark_runs=3)
                    self.assertTrue(ver["onnxruntime_available"])
                    self.assertTrue(ver["parity_passed"])
                    self.assertGreaterEqual(ver["onnx_cpu_latency_ms"], 0.0)

    def test_universal_multi_identity_optimization_and_cli_flag(self):
        from main import build_parser
        from src.enrollment import load_enrollment_images

        parser = build_parser()
        args = parser.parse_args(["optimize", "--universal", "--synthetic"])
        self.assertTrue(args.universal)

        # Distinct spatial/spectral identity patterns on CPU
        gen = torch.Generator().manual_seed(7)
        faces = []
        for idx in range(4):
            base = torch.rand((3, 160, 160), generator=gen)
            if idx % 2 == 0:
                base[0, :80, :] *= 0.2
            else:
                base[2, 80:, :] *= 0.2
            faces.append(base)
        images_01 = torch.stack(faces, dim=0)

        # Also verify nested subfolder loading in load_enrollment_images
        with tempfile.TemporaryDirectory() as tmp:
            import cv2
            p1 = Path(tmp) / "person_a" / "a.png"
            p2 = Path(tmp) / "person_b" / "b.png"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p2.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((160, 160, 3), 128, dtype=np.uint8)
            cv2.imwrite(str(p1), img)
            cv2.imwrite(str(p2), img)
            loaded = load_enrollment_images(tmp, align=False)
            self.assertEqual(tuple(loaded.shape), (2, 3, 160, 160))

        enc = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        cfg = OptimizationConfig(
            eps=16.0 / 255.0,
            steps=16,
            lr=0.05,
            perceptual_metric="ssim",
            perceptual_weight=0.05,
            use_diff_jpeg=False,
            universal_multi_identity=True,
        )
        identity_eot = EoTPipeline(
            EoTConfig(
                brightness_jitter=0.0,
                contrast_jitter=0.0,
                max_rotation_deg=0.0,
                scale_range=(1.0, 1.0),
                max_translate=0.0,
                blur_prob=0.0,
                max_noise_std=0.0,
            )
        )
        simple_ssim = lambda a, b: 1.0 - (a - b).abs().mean()
        opt = AdversarialOptimizer(
            encoder=enc,
            config=cfg,
            eot=identity_eot,
            ssim_fn=simple_ssim,
            device=torch.device("cpu"),
        )
        res = opt.optimize(images_01, show_progress=False, eval_lpips=False)
        self.assertIsNotNone(res.multi_identity_stats)
        assert res.multi_identity_stats is not None
        self.assertEqual(res.multi_identity_stats["num_faces"], 4)
        self.assertLess(res.cloaked_cosine_similarity, res.clean_cosine_similarity)
        self.assertLess(res.multi_identity_stats["max_cloaked_similarity"], 0.99)

    def test_train_generator_cli_and_zero_centered_bounded_residual(self) -> None:
        from main import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "--train-generator",
                "--data-dir",
                "data/enrollment",
                "--epochs",
                "5",
                "--eps",
                "0.06",
                "--export-onnx",
                "output/p3_onnx_real/generator.onnx",
            ]
        )
        self.assertTrue(args.train_generator)
        self.assertEqual(args.epochs, 5)
        self.assertAlmostEqual(args.eps, 0.06, places=6)
        self.assertEqual(args.export_onnx, "output/p3_onnx_real/generator.onnx")

        eps = 0.06
        gen = CloakGenerator(eps=eps).eval()
        # Even on a heavily pink/biased input batch, spatial mean per RGB channel stays zero-centered.
        biased = torch.zeros((2, 3, 160, 160))
        biased[:, 0, :, :] = 0.9
        biased[:, 2, :, :] = 0.8
        with torch.no_grad():
            out = gen(biased)
        self.assertEqual(tuple(out.shape), (2, 3, 160, 160))
        self.assertLessEqual(float(out.abs().max().item()), eps + 1e-6)
        self.assertLess(float(out.mean(dim=(2, 3)).abs().max().item()), 0.01)

        enc = FaceNetWrapper(backbone=_DummyBackbone(), device=torch.device("cpu"))
        simple_ssim = lambda a, b: 1.0 - (a - b).abs().mean()
        cfg = OptimizationConfig(
            eps=eps,
            epochs=2,
            batch_size=4,
            lr=0.003,
            perceptual_metric="ssim",
            perceptual_weight=0.2,
            tv_weight=0.1,
            l2_weight=2.0,
            use_diff_jpeg=False,
            mode="generator",
            export_onnx=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            res = AdversarialOptimizer(
                encoder=enc,
                config=cfg,
                ssim_fn=simple_ssim,
                device=torch.device("cpu"),
            ).optimize(torch.rand((6, 3, 160, 160)), output_dir=Path(tmp), show_progress=False, eval_lpips=False)
            self.assertEqual(len(res.loss_history), 2)
            loaded_pert = np.load(Path(tmp) / "perturbation.npy")
            self.assertLessEqual(float(np.max(np.abs(loaded_pert))), eps + 1e-6)


if __name__ == "__main__":
    unittest.main()
