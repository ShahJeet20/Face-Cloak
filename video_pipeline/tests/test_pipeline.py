"""Unit tests for Phase 1 video_pipeline components (runs without webcam/OBS)."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# Ensure video_pipeline/ is on sys.path for direct unittest execution.
VIDEO_PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(VIDEO_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEO_PIPELINE_DIR))

from scripts.make_dummy_perturbation import generate_dummy_perturbation  # noqa: E402
from src.face_tracker import FaceTracker, clip_bbox  # noqa: E402
from src.perturbation import (  # noqa: E402
    PerturbationApplier,
    load_perturbation,
    normalize_perturbation_array,
)
from src.pipeline import CloakPipeline, FrameResult  # noqa: E402
from src.virtual_cam import VirtualCameraOutput  # noqa: E402


class TestFaceTracker(unittest.TestCase):
    def test_clip_bbox_handles_out_of_bounds_and_outside_frame(self) -> None:
        self.assertEqual(clip_bbox((-10.0, -5.0, 50.0, 40.0), 100, 100), (0, 0, 40, 35))
        self.assertEqual(clip_bbox((80.0, 70.0, 50.0, 50.0), 100, 100), (80, 70, 20, 30))
        self.assertIsNone(clip_bbox((110.0, 10.0, 20.0, 20.0), 100, 100))
        self.assertIsNone(clip_bbox((-50.0, -50.0, 20.0, 20.0), 100, 100))

    def test_ema_smoothing_and_hold_frames(self) -> None:
        detections: list[Optional[Tuple[Tuple[float, float, float, float], float]]] = [
            ((100.0, 100.0, 80.0, 80.0), 0.95),
            ((120.0, 100.0, 80.0, 80.0), 0.96),
            None,  # 1-frame temporary drop -> should hold
            None,  # 2nd drop -> exceeds hold_frames=1 -> reset
            ((200.0, 200.0, 80.0, 80.0), 0.97),  # fresh snap after reset
        ]
        idx = {"i": 0}

        def fake_detector(_frame: np.ndarray):
            out = detections[idx["i"]]
            idx["i"] += 1
            return out

        tracker = FaceTracker(ema_alpha=0.5, hold_frames=1, detector_fn=fake_detector)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        r1 = tracker.update(frame)
        self.assertIsNotNone(r1)
        self.assertEqual(r1.bbox, (100, 100, 80, 80))

        r2 = tracker.update(frame)
        self.assertIsNotNone(r2)
        self.assertEqual(r2.bbox, (110, 100, 80, 80))  # 0.5*120 + 0.5*100 = 110

        r3 = tracker.update(frame)
        self.assertIsNotNone(r3)
        self.assertEqual(r3.bbox, (110, 100, 80, 80))  # Held smoothed box

        r4 = tracker.update(frame)
        self.assertIsNone(r4)  # Reset after hold_frames exceeded

        r5 = tracker.update(frame)
        self.assertIsNotNone(r5)
        self.assertEqual(r5.bbox, (200, 200, 80, 80))  # Snapped cleanly

    def test_mesh_mode_raises_not_implemented_for_phase_1(self) -> None:
        with self.assertRaises(NotImplementedError):
            FaceTracker(mode="mesh")


class TestPerturbation(unittest.TestCase):
    def test_dummy_perturbation_and_load_shapes(self) -> None:
        pert = generate_dummy_perturbation(size=64, seed=7)
        self.assertEqual(pert.shape, (64, 64, 3))
        self.assertEqual(pert.dtype, np.float32)
        self.assertLessEqual(float(np.max(np.abs(pert))), 1.0 + 1e-6)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "perturbation.npy"
            np.save(path, pert)
            loaded_bgr = load_perturbation(path, input_color_space="RGB")
            self.assertEqual(loaded_bgr.shape, (64, 64, 3))
            np.testing.assert_allclose(loaded_bgr, pert[:, :, ::-1], atol=1e-6)

        # Support NCHW (1, 3, H, W) tensor format from Person 2
        nchw = np.transpose(pert, (2, 0, 1))[None, ...]
        converted = normalize_perturbation_array(nchw, input_color_space="RGB")
        self.assertEqual(converted.shape, (64, 64, 3))

    def test_apply_clips_to_uint8_and_respects_enabled_and_strength(self) -> None:
        pert_bgr = np.ones((32, 32, 3), dtype=np.float32)
        applier = PerturbationApplier(
            perturbation_bgr=pert_bgr,
            strength=1.0,
            enabled=True,
            base_epsilon=20.0,
            feather_ratio=0.0,
        )
        frame = np.full((100, 100, 3), 250, dtype=np.uint8)
        bbox = (20, 20, 40, 40)

        cloaked, amp = applier.apply(frame, bbox)
        self.assertEqual(cloaked.dtype, np.uint8)
        self.assertEqual(amp.shape, frame.shape)
        self.assertEqual(int(cloaked[30, 30, 0]), 255)  # Clipped cleanly from 270 -> 255
        self.assertEqual(int(cloaked[5, 5, 0]), 250)  # Outside ROI untouched
        self.assertGreater(int(amp[30, 30, 0]), 128)  # Amplified positive delta visible

        # Disabled -> identity frame and zero amplified visualization
        applier.enabled = False
        cloaked_off, amp_off = applier.apply(frame, bbox)
        np.testing.assert_array_equal(cloaked_off, frame)
        self.assertEqual(int(amp_off.max()), 0)

        # Strength clamping
        applier.strength = 5.0
        self.assertEqual(applier.strength, 2.0)
        applier.strength = -1.0
        self.assertEqual(applier.strength, 0.0)

    def test_thread_safe_updates(self) -> None:
        pert = np.ones((16, 16, 3), dtype=np.float32)
        applier = PerturbationApplier(perturbation_bgr=pert)
        errors: list[Exception] = []

        def worker() -> None:
            try:
                for i in range(100):
                    applier.strength = (i % 20) / 10.0
                    applier.toggle_enabled()
                    _ = applier.strength
                    _ = applier.enabled
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


class TestPipeline(unittest.TestCase):
    def test_process_frame_3panel_and_telemetry(self) -> None:
        pert = generate_dummy_perturbation(size=32, seed=1)
        tracker = FaceTracker(
            detector_fn=lambda _f: ((40.0, 30.0, 120.0, 120.0), 0.99),
        )
        applier = PerturbationApplier(perturbation_bgr=pert[:, :, ::-1], strength=1.0, enabled=True)
        vcam = VirtualCameraOutput(width=320, height=240, fps=30, enabled=False)

        pipeline = CloakPipeline(
            width=320,
            height=240,
            fps=30,
            no_vcam=True,
            use_camera=False,
            tracker=tracker,
            applier=applier,
            vcam=vcam,
        )

        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        with pipeline:
            res1 = pipeline.process_frame(frame)
            res2 = pipeline.process_frame(frame)

        self.assertIsInstance(res2, FrameResult)
        self.assertEqual(set(res2.keys()), {"raw_frame", "amplified_perturbation", "cloaked_frame", "metrics"})
        self.assertEqual(res2["raw_frame"].shape, frame.shape)
        self.assertEqual(res2["amplified_perturbation"].shape, frame.shape)
        self.assertEqual(res2["cloaked_frame"].shape, frame.shape)
        self.assertFalse(np.array_equal(res2["cloaked_frame"], frame))
        self.assertTrue(res2.metrics.face_detected)
        self.assertEqual(res2.metrics.face_bbox, (40, 30, 120, 120))
        self.assertGreater(res2.metrics.fps, 0.0)
        self.assertGreaterEqual(res2.metrics.detect_ms, 0.0)
        self.assertGreaterEqual(res2.metrics.apply_ms, 0.0)
        self.assertEqual(res2.metrics.vcam_ms, 0.0)
        self.assertIn("FPS:", res1.metrics.format_summary())

        # Headless fast path skips amplified visualization allocation
        res_headless = pipeline.process_frame(frame, compute_amplified=False)
        self.assertIsNone(res_headless.amplified_perturbation)
        self.assertEqual(res_headless.cloaked_frame.shape, frame.shape)


if __name__ == "__main__":
    unittest.main()
