"""Offline unit tests for Phase 1 evaluation modules (no webcam/dataset/download)."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn as nn

EVAL_DIR = Path(__file__).resolve().parent.parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from src.clipboard_cloaker import cloak_clipboard_once, watch_clipboard  # noqa: E402
from src.protection_score import (  # noqa: E402
    ProtectionScorer,
    compute_ssim,
    map_similarity_to_protection,
)
from src.recognizer import FaceNetBackend, VictimRecognizer  # noqa: E402
from src.report_generator import generate_evaluation_report  # noqa: E402
from src.robustness import RobustnessConfig, RobustnessEvaluator  # noqa: E402
from src.upload_cloaker import cloak_uploaded_photo  # noqa: E402


class _DummyBackbone(nn.Module):
    """Lightweight deterministic CNN standing in for InceptionResnetV1 in unit tests."""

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


def _make_recognizer() -> VictimRecognizer:
    torch.manual_seed(0)
    backend = FaceNetBackend(
        backbone=_DummyBackbone(),
        device=torch.device("cpu"),
        use_mtcnn=False,
    )
    return VictimRecognizer(
        facenet_threshold=0.60,
        enable_arcface=False,
        device=torch.device("cpu"),
        facenet_backend=backend,
        verbose=False,
    )


def _make_synthetic_bgr(seed: int = 0, size: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 210, size=(size, size, 3), dtype=np.uint8)
    return base


def _make_structured_bgr(variant: int, size: int = 160) -> np.ndarray:
    """Create spatially distinct BGR patterns so pooled CNN features diverge strongly."""
    img = np.full((size, size, 3), 20, dtype=np.uint8)
    half = size // 2
    quarter = size // 4
    if variant == 0:
        img[:half, :half] = (235, 190, 40)
        img[:half, half:] = (30, 60, 220)
        img[half:, :half] = (25, 180, 70)
    else:
        img[half:, half:] = (40, 180, 240)
        for r in range(0, size, quarter):
            for c in range(0, size, quarter):
                if ((r // quarter) + (c // quarter)) % 2 == 0 and not (r >= half and c >= half):
                    img[r : r + quarter, c : c + quarter] = (230, 40, 200)
    return img


class TestVictimRecognizer(unittest.TestCase):
    def test_identical_vs_different_images_and_folder_compare(self) -> None:
        rec = _make_recognizer()
        img_a = _make_structured_bgr(variant=0)
        img_b = _make_structured_bgr(variant=1)

        same = rec.compare_images(img_a, img_a, detect_face=False)
        self.assertIsNotNone(same.facenet_similarity)
        self.assertAlmostEqual(same.facenet_similarity, 1.0, places=5)
        self.assertTrue(same.facenet_match)

        diff = rec.compare_images(img_a, img_b, detect_face=False)
        self.assertIsNotNone(diff.facenet_similarity)
        self.assertLess(diff.facenet_similarity, 0.99)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clean_dir = root / "clean"
            cloak_dir = root / "cloaked"
            clean_dir.mkdir()
            cloak_dir.mkdir()
            cv2.imwrite(str(clean_dir / "img_0.png"), img_a)
            cv2.imwrite(str(cloak_dir / "img_0.png"), img_b)

            df = rec.compare_folders(clean_dir, cloak_dir, detect_face=False)
            self.assertEqual(len(df), 1)
            self.assertIn("facenet_similarity", df.columns)
            self.assertIn("facenet_match", df.columns)


class TestProtectionScorer(unittest.TestCase):
    def test_protection_mapping_bounds(self) -> None:
        self.assertAlmostEqual(map_similarity_to_protection(1.0, threshold=0.60), 0.0)
        self.assertAlmostEqual(map_similarity_to_protection(0.60, threshold=0.60), 85.0)
        self.assertGreater(map_similarity_to_protection(0.30, threshold=0.60), 85.0)
        self.assertEqual(map_similarity_to_protection(-0.2, threshold=0.60), 100.0)

    def test_thread_safe_scorer_with_bbox_and_ssim(self) -> None:
        rec = _make_recognizer()
        scorer = ProtectionScorer(recognizer=rec)

        frame_clean = _make_synthetic_bgr(seed=5, size=240)
        frame_cloak = frame_clean.copy()
        frame_cloak[40:200, 40:200] = np.clip(
            frame_cloak[40:200, 40:200].astype(np.int16) + 25, 0, 255
        ).astype(np.uint8)

        bbox = (40, 40, 160, 160)
        ok = scorer.set_reference_frame(frame_clean, face_bbox=bbox, detect_face=False)
        self.assertTrue(ok)

        res = scorer.score(
            frame_cloak,
            clean_frame_bgr=frame_clean,
            face_bbox=bbox,
            detect_face=False,
            compute_ssim_score=True,
        )
        self.assertGreaterEqual(res.protection_score, 0.0)
        self.assertLessEqual(res.protection_score, 100.0)
        self.assertGreaterEqual(res.inference_ms, 0.0)
        self.assertIsNotNone(res.ssim)
        self.assertLess(res.ssim, 1.0)
        self.assertGreater(compute_ssim(frame_clean, frame_clean), 0.999)

        errors: list[Exception] = []

        def worker() -> None:
            try:
                for _ in range(15):
                    _ = scorer.score(frame_cloak, face_bbox=bbox, detect_face=False)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class TestRobustnessEvaluator(unittest.TestCase):
    def test_sweeps_export_csv_and_plot_even_without_ffmpeg(self) -> None:
        rec = _make_recognizer()
        cfg = RobustnessConfig(
            jpeg_qualities=(90, 50),
            resize_scales=(1.0, 0.5),
            h264_crfs=(23, 34),
        )
        evaluator = RobustnessEvaluator(recognizer=rec, config=cfg)

        clean = _make_synthetic_bgr(seed=10)
        cloaked = np.clip(clean.astype(np.int16) + 15, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with mock.patch("src.robustness.shutil.which", return_value=None):
                df, csv_path, plot_path = evaluator.run_sweep(
                    pairs=[(clean, cloaked)],
                    output_dir=out_dir,
                    detect_face=False,
                    include_h264=True,
                )

            self.assertTrue(csv_path.exists())
            self.assertTrue(plot_path.exists())
            self.assertGreater(plot_path.stat().st_size, 0)
            self.assertEqual(len(df), 6)
            self.assertEqual(set(df[df["transform"] == "h264_crf"]["status"]), {"skipped_no_ffmpeg"})

            # Round-trip test
            c_p = out_dir / "clean.png"
            k_p = out_dir / "cloaked.png"
            r_p = out_dir / "roundtrip.jpg"
            cv2.imwrite(str(c_p), clean)
            cv2.imwrite(str(k_p), cloaked)
            cv2.imwrite(str(r_p), cloaked, [cv2.IMWRITE_JPEG_QUALITY, 60])

            rt = evaluator.evaluate_roundtrip(c_p, k_p, r_p, detect_face=False)
            self.assertIsNotNone(rt.before_facenet_similarity)
            self.assertIsNotNone(rt.roundtrip_facenet_similarity)
            self.assertLess(rt.roundtrip_ssim, 1.0)


class TestUploadCloaker(unittest.TestCase):
    def test_upload_cloaker_synthetic_and_explicit_perturbation_fallback(self) -> None:
        from PIL import Image

        rec = _make_recognizer()
        img_bgr = _make_structured_bgr(variant=0, size=160)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_png = root / "input.png"
            out_png = root / "out" / "cloaked.png"
            out_jpg = root / "out" / "cloaked_from_npy.jpg"
            cv2.imwrite(str(in_png), img_bgr)

            # 1) Synthetic perturbation fallback when no perturbation.npy is present
            with mock.patch("src.upload_cloaker._resolve_perturbation_path", return_value=None):
                res_syn = cloak_uploaded_photo(
                    in_png,
                    out_png,
                    perturbation_path=None,
                    strength=1.0,
                    detect_face=False,
                    recognizer=rec,
                )

            self.assertTrue(out_png.is_file())
            self.assertEqual(res_syn.output_path, str(out_png))
            self.assertEqual(res_syn["output_path"], str(out_png))
            self.assertGreaterEqual(res_syn.protection_score, 0.0)
            self.assertLessEqual(res_syn.protection_score, 100.0)
            self.assertLess(res_syn.ssim, 1.0)
            self.assertFalse(res_syn.used_ml_core)
            self.assertEqual(res_syn.perturbation_source, "synthetic")
            self.assertFalse(np.array_equal(cv2.imread(str(out_png)), img_bgr))

            # 2) Explicit perturbation.npy + standalone fallback when ml_core is not importable
            pert_path = root / "perturbation.npy"
            rng = np.random.default_rng(7)
            pert_rgb = rng.uniform(-1.0, 1.0, size=(160, 160, 3)).astype(np.float32)
            np.save(pert_path, pert_rgb)
            (root / "metadata.json").write_text('{"eps": 0.062745}', encoding="utf-8")

            with mock.patch.dict(sys.modules, {"ml_core": None, "ml_core.src": None, "ml_core.src.optimizer": None}):
                res_npy = cloak_uploaded_photo(
                    in_png,
                    out_jpg,
                    perturbation_path=pert_path,
                    strength=1.0,
                    detect_face=False,
                    recognizer=rec,
                )

            self.assertTrue(out_jpg.is_file())
            self.assertFalse(res_npy.used_ml_core)
            self.assertEqual(res_npy.perturbation_source, str(pert_path))
            self.assertIsInstance(res_npy.is_protected, bool)
            with Image.open(out_jpg) as saved:
                self.assertEqual(saved.size, (160, 160))

            with self.assertRaises(FileNotFoundError):
                cloak_uploaded_photo(root / "missing.png", out_png, recognizer=rec)

            # 3) Neural ONNX generator path (when exported model exists)
            onnx_model = Path(__file__).resolve().parents[2] / "ml_core" / "output" / "p3_onnx_test" / "generator.onnx"
            if onnx_model.is_file():
                out_onnx = root / "cloaked_onnx.png"
                res_onnx = cloak_uploaded_photo(
                    in_png,
                    out_onnx,
                    perturbation_path=onnx_model,
                    strength=1.30,
                    detect_face=False,
                    recognizer=rec,
                )
                self.assertTrue(out_onnx.is_file())
                self.assertEqual(res_onnx.perturbation_source, str(onnx_model))
                self.assertGreater(res_onnx.ssim, 0.90)


class TestClipboardCloaker(unittest.TestCase):
    def test_clipboard_once_writes_dib_and_handles_edge_cases(self) -> None:
        from PIL import Image

        rec = _make_recognizer()
        img_bgr = _make_structured_bgr(variant=0, size=160)
        pil_in = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), mode="RGB")

        fake_win32 = mock.MagicMock()
        fake_win32.CF_DIB = 8

        # 1) Normal image on clipboard -> cloaked DIB written back
        with (
            mock.patch("src.clipboard_cloaker.win32clipboard", fake_win32),
            mock.patch("src.clipboard_cloaker.ImageGrab.grabclipboard", return_value=pil_in),
            mock.patch("src.upload_cloaker._resolve_perturbation_path", return_value=None),
        ):
            res = cloak_clipboard_once(
                strength=1.0,
                detect_face=False,
                recognizer=rec,
            )

        self.assertEqual(res.status, "cloaked")
        self.assertIsNotNone(res.metrics)
        fake_win32.OpenClipboard.assert_called_once()
        fake_win32.EmptyClipboard.assert_called_once()
        fake_win32.CloseClipboard.assert_called_once()
        fmt, dib_bytes = fake_win32.SetClipboardData.call_args[0]
        self.assertEqual(fmt, 8)
        self.assertEqual(int.from_bytes(dib_bytes[:4], "little"), 40)

        # 2) Non-image clipboard content -> graceful no_image status
        with (
            mock.patch("src.clipboard_cloaker.win32clipboard", fake_win32),
            mock.patch("src.clipboard_cloaker.ImageGrab.grabclipboard", return_value=None),
        ):
            res_empty = cloak_clipboard_once(detect_face=False, recognizer=rec)
        self.assertEqual(res_empty.status, "no_image")

        # 3) Missing pywin32 -> graceful missing_pywin32 status
        with mock.patch("src.clipboard_cloaker.win32clipboard", None):
            res_missing = cloak_clipboard_once(detect_face=False, recognizer=rec)
        self.assertEqual(res_missing.status, "missing_pywin32")

        # 4) Watch mode deduplicates repeated clipboard image
        fake_win32.reset_mock()
        with (
            mock.patch("src.clipboard_cloaker.win32clipboard", fake_win32),
            mock.patch(
                "src.clipboard_cloaker.ImageGrab.grabclipboard",
                side_effect=[pil_in, pil_in],
            ),
            mock.patch("src.upload_cloaker._resolve_perturbation_path", return_value=None),
        ):
            count = watch_clipboard(
                detect_face=False,
                recognizer=rec,
                poll_interval=0.0,
                max_iterations=2,
                verbose=False,
            )
        self.assertEqual(count, 1)


class TestPhase3StressTransferTargetedAndReport(unittest.TestCase):
    def test_stress_test_produces_metrics_csv_json_and_dark_chart(self) -> None:
        rec = _make_recognizer()
        evaluator = RobustnessEvaluator(recognizer=rec)
        clean = _make_structured_bgr(variant=0, size=160)
        cloaked = _make_structured_bgr(variant=1, size=160)

        with tempfile.TemporaryDirectory() as tmpdir:
            df, summary, csv_p, json_p, plot_p = evaluator.run_stress_test(
                clean_bgr=clean,
                cloaked_bgr=cloaked,
                output_dir=tmpdir,
                detect_face=False,
                recognizers=("facenet", "arcface"),
            )
            self.assertEqual(len(df), 9)
            self.assertTrue(csv_p.is_file())
            self.assertTrue(json_p.is_file())
            self.assertTrue(plot_p.is_file())
            self.assertEqual(plot_p.name, "robustness_curve.png")
            self.assertGreater(plot_p.stat().st_size, 0)
            self.assertIn("stress_test_survival_rate", summary)
            self.assertEqual(len(summary["transferability"]), 2)

            md_p, html_p = generate_evaluation_report(
                tmpdir,
                summary,
                stress_df=df,
                transfer_results=summary["transferability"],
                chart_path=plot_p,
            )
            self.assertTrue(md_p.is_file())
            self.assertTrue(html_p is not None and html_p.is_file())
            md_text = md_p.read_text(encoding="utf-8")
            self.assertIn("Clean Cosine Similarity", md_text)
            self.assertIn("Protection Score (%)", md_text)
            self.assertIn("SSIM", md_text)
            self.assertIn("Stress-Test Survival Rate", md_text)
            self.assertIn("robustness_curve.png", md_text)

    def test_targeted_evaluation_and_multi_face_scoring(self) -> None:
        rec = _make_recognizer()
        clean = _make_structured_bgr(variant=0, size=160)
        target_decoy = _make_structured_bgr(variant=1, size=160)
        # Blend cloaked toward target_decoy so source similarity drops and target similarity increases
        cloaked = np.clip(0.25 * clean.astype(np.float32) + 0.75 * target_decoy.astype(np.float32), 0, 255).astype(
            np.uint8
        )

        res = rec.evaluate_transferability(
            clean, cloaked, recognizers=("facenet", "arcface", "onnx_arcface"), detect_face=False
        )
        self.assertEqual(len(res), 3)
        self.assertEqual(res[0].recognizer, "FaceNet")
        self.assertEqual(res[0].status, "ok")
        self.assertEqual(res[1].status, "skipped_unavailable")
        self.assertEqual(res[2].status, "skipped_unavailable")

        tg = rec.evaluate_targeted(clean, cloaked, target_decoy, detect_face=False)
        self.assertIsNotNone(tg.source_evasion_drop)
        self.assertIsNotNone(tg.target_alignment_gain)
        self.assertGreater(tg.source_evasion_drop, 0.0)
        self.assertGreater(tg.target_alignment_gain, 0.0)

        # Multi-face scoring via upload_cloaker and ProtectionScorer.score_multi_face
        scorer = ProtectionScorer(recognizer=rec)
        scene = np.full((240, 320, 3), 110, dtype=np.uint8)
        boxes_xyxy = np.array([[20.0, 30.0, 120.0, 150.0], [170.0, 40.0, 290.0, 180.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_p = Path(tmpdir) / "two_faces.png"
            out_p = Path(tmpdir) / "two_faces_cloaked.png"
            cv2.imwrite(str(in_p), scene)
            with (
                mock.patch("src.upload_cloaker._resolve_perturbation_path", return_value=None),
                mock.patch("src.upload_cloaker._detect_face_boxes_bgr", return_value=boxes_xyxy),
            ):
                up_res = cloak_uploaded_photo(
                    in_p, out_p, perturbation_path=None, strength=1.0, detect_face=True, recognizer=rec
                )
            self.assertEqual(up_res.face_count, 2)
            self.assertEqual(len(up_res.per_face_results), 2)

        multi_scores = scorer.score_multi_face(
            scene, clean_frame_bgr=scene, face_bboxes=[(20, 30, 100, 120), (170, 40, 120, 140)]
        )
        self.assertEqual(len(multi_scores), 2)


if __name__ == "__main__":
    unittest.main()
