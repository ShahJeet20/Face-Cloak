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

from src.protection_score import (  # noqa: E402
    ProtectionScorer,
    compute_ssim,
    map_similarity_to_protection,
)
from src.recognizer import FaceNetBackend, VictimRecognizer  # noqa: E402
from src.robustness import RobustnessConfig, RobustnessEvaluator  # noqa: E402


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


class TestVictimRecognizer(unittest.TestCase):
    def test_identical_vs_different_images_and_folder_compare(self) -> None:
        rec = _make_recognizer()
        img_a = _make_synthetic_bgr(seed=1)
        img_b = np.clip(255 - img_a, 0, 255).astype(np.uint8)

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


if __name__ == "__main__":
    unittest.main()
