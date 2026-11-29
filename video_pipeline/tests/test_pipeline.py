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

import time
from types import SimpleNamespace
from unittest import mock

from scripts.make_dummy_perturbation import generate_dummy_perturbation  # noqa: E402
from src.camera import ThreadedCamera  # noqa: E402
from src.face_tracker import (  # noqa: E402
    CANONICAL_MESH_INDICES,
    CANONICAL_MESH_UV,
    FaceTracker,
    clip_bbox,
)
from src.perturbation import (  # noqa: E402
    LiveGeneratorBackend,
    PerturbationApplier,
    compute_adaptive_blend_weights,
    load_perturbation,
    normalize_perturbation_array,
)
from src.pipeline import CloakPipeline, FrameResult  # noqa: E402
from src.virtual_cam import VirtualCameraOutput  # noqa: E402


def _make_face_landmarks(
    center_x: float = 160.0,
    center_y: float = 120.0,
    width: float = 120.0,
    height: float = 140.0,
) -> np.ndarray:
    """Create canonical (36, 2) pixel landmarks scaled/translated into a frame."""
    top_left = np.array([center_x - 0.5 * width, center_y - 0.5 * height], dtype=np.float32)
    scale = np.array([width, height], dtype=np.float32)
    return top_left + CANONICAL_MESH_UV * scale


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

    def test_mesh_mode_landmarks_one_euro_smoothing_and_hold(self) -> None:
        base_lms = _make_face_landmarks(160.0, 120.0, 120.0, 140.0)
        shifted_lms = _make_face_landmarks(180.0, 120.0, 120.0, 140.0)
        # Also test passing full 468-landmark layout on frame 1
        full_468 = np.zeros((468, 2), dtype=np.float32)
        for canon_i, mp_idx in enumerate(CANONICAL_MESH_INDICES):
            full_468[mp_idx] = base_lms[canon_i]

        outputs = [
            (full_468, 0.99),
            (shifted_lms, 0.98),
            None,  # 1-frame drop -> should hold smoothed landmarks
            None,  # 2nd drop -> exceeds hold_frames=1 -> reset
        ]
        idx = {"i": 0}

        def fake_mesh_detector(_frame: np.ndarray):
            out = outputs[idx["i"]]
            idx["i"] += 1
            return out

        tracker = FaceTracker(
            mode="mesh",
            hold_frames=1,
            bbox_padding=0.0,
            detector_fn=fake_mesh_detector,
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        r1 = tracker.update(frame, timestamp=0.0)
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r1.landmarks)
        self.assertEqual(r1.landmarks.shape, (len(CANONICAL_MESH_INDICES), 2))
        np.testing.assert_allclose(r1.landmarks, base_lms, atol=1e-4)

        r2 = tracker.update(frame, timestamp=1.0 / 30.0)
        self.assertIsNotNone(r2)
        self.assertIsNotNone(r2.landmarks)
        # Smoothed landmarks should advance toward shifted_lms without overshooting.
        self.assertGreater(float(r2.landmarks[0, 0]), float(base_lms[0, 0]))
        self.assertLess(float(r2.landmarks[0, 0]), float(shifted_lms[0, 0]))

        r3 = tracker.update(frame, timestamp=2.0 / 30.0)
        self.assertIsNotNone(r3)
        np.testing.assert_allclose(r3.landmarks, r2.landmarks, atol=1e-5)

        r4 = tracker.update(frame, timestamp=3.0 / 30.0)
        self.assertIsNone(r4)

    def test_mesh_mode_mediapipe_face_mesh_init_and_downscale(self) -> None:
        fake_landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(468)]
        for canon_i, mp_idx in enumerate(CANONICAL_MESH_INDICES):
            fake_landmarks[mp_idx] = SimpleNamespace(
                x=float(0.25 + 0.5 * CANONICAL_MESH_UV[canon_i, 0]),
                y=float(0.2 + 0.6 * CANONICAL_MESH_UV[canon_i, 1]),
                z=0.0,
            )

        fake_face_mesh_instance = mock.MagicMock()
        fake_face_mesh_instance.process.return_value = SimpleNamespace(
            multi_face_landmarks=[SimpleNamespace(landmark=fake_landmarks)]
        )
        fake_face_mesh_cls = mock.MagicMock(return_value=fake_face_mesh_instance)
        fake_mp = SimpleNamespace(
            solutions=SimpleNamespace(face_mesh=SimpleNamespace(FaceMesh=fake_face_mesh_cls))
        )

        with mock.patch.dict(sys.modules, {"mediapipe": fake_mp}):
            with FaceTracker(mode="mesh", detect_max_width=320) as tracker:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                res = tracker.update(frame, timestamp=0.0)

        fake_face_mesh_cls.assert_called_once()
        call_kwargs = fake_face_mesh_cls.call_args.kwargs
        self.assertEqual(call_kwargs["max_num_faces"], 1)
        self.assertFalse(call_kwargs["refine_landmarks"])
        # Input frame (640px) was downscaled to 320px before calling process()
        processed_rgb = fake_face_mesh_instance.process.call_args[0][0]
        self.assertEqual(processed_rgb.shape, (240, 320, 3))

        self.assertIsNotNone(res)
        self.assertIsNotNone(res.landmarks)
        # Landmarks scaled back to full 640x480 resolution
        self.assertAlmostEqual(float(res.landmarks[0, 0]), 0.5 * 640.0, delta=2.0)
        fake_face_mesh_instance.close.assert_called_once()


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

    def test_mesh_warp_contour_feathering_and_anti_flicker(self) -> None:
        pert_bgr = np.ones((160, 160, 3), dtype=np.float32)
        lms = _make_face_landmarks(120.0, 120.0, 120.0, 140.0)
        bbox = (60, 50, 120, 140)
        frame = np.full((240, 240, 3), 100, dtype=np.uint8)

        applier = PerturbationApplier(
            perturbation_bgr=pert_bgr,
            strength=1.0,
            enabled=True,
            base_epsilon=20.0,
            feather_ratio=0.12,
            anti_flicker=False,
        )
        cloaked, amp = applier.apply(frame, bbox, compute_amplified=True, landmarks=lms)
        # Interior nose tip (center of face) receives full +20 perturbation -> 120
        self.assertEqual(int(cloaked[120, 120, 0]), 120)
        # ROI corners outside the face oval contour remain untouched (feathered smoothly to 0)
        self.assertEqual(int(cloaked[51, 61, 0]), 100)
        self.assertEqual(int(cloaked[188, 178, 0]), 100)
        self.assertGreater(int(amp[120, 120, 0]), 128)

        # Anti-flicker blends consecutive perturbation fields over overlapping ROI
        pert_pos = np.ones((160, 160, 3), dtype=np.float32)
        pert_neg = -np.ones((160, 160, 3), dtype=np.float32)
        af_applier = PerturbationApplier(
            perturbation_bgr=pert_pos,
            strength=1.0,
            enabled=True,
            base_epsilon=20.0,
            feather_ratio=0.0,
            anti_flicker=True,
            temporal_alpha=0.5,
        )
        # Frame 1: +20 inside face oval
        c1, _ = af_applier.apply(frame, bbox, compute_amplified=False, landmarks=lms)
        self.assertEqual(int(c1[120, 120, 0]), 120)
        # set_perturbation clears stale temporal state so new perturbation applies immediately
        af_applier.set_perturbation(pert_neg, input_color_space="BGR")
        c_swap, _ = af_applier.apply(frame, bbox, compute_amplified=False, landmarks=lms)
        self.assertEqual(int(c_swap[120, 120, 0]), 80)

        # Temporal blend damps frame-to-frame perturbation flicker over overlapping ROI
        af_applier2 = PerturbationApplier(
            perturbation_bgr=pert_pos,
            strength=1.0,
            enabled=True,
            base_epsilon=20.0,
            feather_ratio=0.0,
            anti_flicker=True,
            temporal_alpha=0.5,
        )
        _ = af_applier2.apply(frame, bbox, compute_amplified=False, landmarks=lms)
        af_applier2._perturbation_raw_bgr = pert_neg  # simulate frame-to-frame jitter
        lms_shift = _make_face_landmarks(122.0, 120.0, 120.0, 140.0)
        c2, _ = af_applier2.apply(frame, (62, 50, 120, 140), compute_amplified=False, landmarks=lms_shift)
        # Temporal blend damps +20 -> -20 jump to 0 (pixel stays 100 instead of jumping to 80)
        self.assertEqual(int(c2[120, 122, 0]), 100)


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

    def test_pipeline_mesh_mode_with_anti_flicker_and_telemetry(self) -> None:
        pert = generate_dummy_perturbation(size=160, seed=3)
        lms = _make_face_landmarks(160.0, 120.0, 120.0, 140.0)
        tracker = FaceTracker(
            mode="mesh",
            bbox_padding=0.0,
            detector_fn=lambda _f: (lms, 0.99),
        )
        vcam = VirtualCameraOutput(width=320, height=240, fps=30, enabled=False)

        pipeline = CloakPipeline(
            perturbation_array=pert[:, :, ::-1],
            width=320,
            height=240,
            fps=30,
            no_vcam=True,
            mode="mesh",
            anti_flicker=True,
            temporal_alpha=0.6,
            use_camera=False,
            tracker=tracker,
            vcam=vcam,
        )
        self.assertTrue(pipeline.anti_flicker)

        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        with pipeline:
            _ = pipeline.process_frame(frame)
            res = pipeline.process_frame(frame)

        self.assertEqual(set(res.keys()), {"raw_frame", "amplified_perturbation", "cloaked_frame", "metrics"})
        self.assertTrue(res.metrics.face_detected)
        self.assertIsNotNone(res.metrics.face_bbox)
        self.assertGreater(res.metrics.fps, 0.0)
        self.assertGreaterEqual(res.metrics.detect_ms, 0.0)
        self.assertGreaterEqual(res.metrics.apply_ms, 0.0)
        self.assertGreater(res.metrics.total_ms, 0.0)
        # Inside face oval was cloaked while outer background stays untouched
        self.assertFalse(np.array_equal(res.cloaked_frame, frame))
        self.assertEqual(int(res.cloaked_frame[5, 5, 0]), 120)


class TestPhase3MultiFaceAdaptiveThreadedGenerator(unittest.TestCase):
    def test_multi_face_tracking_and_independent_anti_flicker(self) -> None:
        lms_left = _make_face_landmarks(100.0, 120.0, 90.0, 110.0)
        lms_right = _make_face_landmarks(300.0, 120.0, 90.0, 110.0)
        lms_left_shifted = _make_face_landmarks(106.0, 120.0, 90.0, 110.0)

        detections = [
            [(lms_left, 0.98), (lms_right, 0.97)],
            [(lms_right, 0.97), (lms_left_shifted, 0.99)],  # swapped order; ID matching must preserve IDs
            [(lms_left_shifted, 0.98)],  # right face briefly drops -> held for hold_frames=1
        ]
        step = {"i": 0}

        def fake_multi_mesh(_frame: np.ndarray):
            out = detections[step["i"]]
            step["i"] += 1
            return out

        tracker = FaceTracker(
            mode="mesh",
            max_faces=2,
            hold_frames=1,
            bbox_padding=0.0,
            detector_fn=fake_multi_mesh,
        )
        frame = np.full((240, 400, 3), 100, dtype=np.uint8)

        r1 = tracker.update_many(frame, timestamp=0.0)
        r2 = tracker.update_many(frame, timestamp=1.0 / 30.0)
        r3 = tracker.update_many(frame, timestamp=2.0 / 30.0)
        self.assertEqual(len(r1), 2)
        self.assertEqual(len(r2), 2)
        self.assertEqual(len(r3), 2)

        id_map_1 = {round(reg.bbox[0], -1): reg.track_id for reg in r1}
        id_map_2 = {round(reg.bbox[0], -1): reg.track_id for reg in r2}
        # Track IDs remain stable even when detector reverses order
        self.assertEqual(set(id_map_1.values()), set(id_map_2.values()))
        self.assertEqual(len(set(id_map_1.values())), 2)

        # Independent per-face anti-flicker in PerturbationApplier.apply_many
        pert_pos = np.ones((160, 160, 3), dtype=np.float32)
        pert_neg = -np.ones((160, 160, 3), dtype=np.float32)
        applier = PerturbationApplier(
            perturbation_bgr=pert_pos,
            strength=1.0,
            base_epsilon=20.0,
            feather_ratio=0.0,
            anti_flicker=True,
            temporal_alpha=0.5,
        )
        c1, _ = applier.apply_many(frame, r1, compute_amplified=False)
        self.assertEqual(int(c1[120, 100, 0]), 120)
        self.assertEqual(int(c1[120, 300, 0]), 120)
        self.assertEqual(int(c1[10, 10, 0]), 100)

        # Override only left face with -1.0; right face stays +1.0 independently
        c2, _ = applier.apply_many(
            frame,
            r1,
            compute_amplified=False,
            per_face_perturbations=[pert_neg, None],
        )
        self.assertEqual(int(c2[120, 100, 0]), 100)  # 0.5*(-20) + 0.5*(+20) = 0 delta
        self.assertEqual(int(c2[120, 300, 0]), 120)  # right face unaffected (+20)

    def test_adaptive_blend_bounds_and_improves_ssim_on_smooth_highlights(self) -> None:
        # Build synthetic face ROI with smooth bright forehead highlight + high-contrast eyes
        roi = np.full((160, 160, 3), 235, dtype=np.uint8)  # bright smooth highlight
        roi[90:120, 40:120] = 60  # dark textured band with sharp edges
        roi[100:110, 50:110] = 180

        weights = compute_adaptive_blend_weights(roi)
        self.assertEqual(weights.shape, (160, 160, 1))
        self.assertGreaterEqual(float(weights.min()), 0.14 - 1e-6)
        self.assertLessEqual(float(weights.max()), 1.0 + 1e-6)
        # Smooth bright highlight gets lower weight than high-contrast edge band
        self.assertLess(float(weights[20, 80, 0]), float(weights[95, 80, 0]))

        pert = generate_dummy_perturbation(size=160, seed=5)
        frame = np.full((200, 200, 3), 235, dtype=np.uint8)
        frame[20:180, 20:180] = roi
        bbox = (20, 20, 160, 160)

        uniform_app = PerturbationApplier(
            perturbation_bgr=pert[:, :, ::-1],
            strength=1.5,
            base_epsilon=20.0,
            adaptive_blend=False,
        )
        adaptive_app = PerturbationApplier(
            perturbation_bgr=pert[:, :, ::-1],
            strength=1.5,
            base_epsilon=20.0,
            adaptive_blend=True,
        )
        c_uni, _ = uniform_app.apply(frame, bbox, compute_amplified=False)
        c_adp, _ = adaptive_app.apply(frame, bbox, compute_amplified=False)

        self.assertEqual(c_adp.dtype, np.uint8)
        self.assertGreaterEqual(int(c_adp.min()), 0)
        self.assertLessEqual(int(c_adp.max()), 255)

        # Compute global SSIM proxy (L1/MSE distortion on smooth bright highlight) -> adaptive preserves higher fidelity
        err_uni = float(np.mean((c_uni.astype(np.float32) - frame.astype(np.float32)) ** 2))
        err_adp = float(np.mean((c_adp.astype(np.float32) - frame.astype(np.float32)) ** 2))
        self.assertLess(err_adp, err_uni)

    def test_threaded_camera_start_read_stop_lifecycle(self) -> None:
        class _FakeCapture:
            def __init__(self) -> None:
                self.n = 0
                self.released = False

            def read(self):
                self.n += 1
                frame = np.full((120, 160, 3), min(255, self.n), dtype=np.uint8)
                time.sleep(0.002)
                return True, frame

            def release(self) -> None:
                self.released = True

        fake_cap = _FakeCapture()
        cam = ThreadedCamera(capture=fake_cap, owns_capture=True)
        cam.start()
        self.assertTrue(cam.is_running)

        ok, frame = cam.read(timeout=2.0)
        self.assertTrue(ok)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (120, 160, 3))

        time.sleep(0.03)
        self.assertGreater(cam.frame_count, 1)

        cam.release(timeout=2.0)
        self.assertFalse(cam.is_running)
        self.assertTrue(fake_cap.released)

    def test_pipeline_phase3_multi_face_async_and_generator(self) -> None:
        with self.assertRaises(FileNotFoundError):
            LiveGeneratorBackend(Path("nonexistent_generator.onnx"))

        lms_1 = _make_face_landmarks(90.0, 120.0, 80.0, 100.0)
        lms_2 = _make_face_landmarks(230.0, 120.0, 80.0, 100.0)
        tracker = FaceTracker(
            mode="mesh",
            max_faces=2,
            bbox_padding=0.0,
            detector_fn=lambda _f: [(lms_1, 0.99), (lms_2, 0.98)],
        )

        class _FakeGen:
            def __init__(self) -> None:
                self.calls = 0

            def generate_bgr(self, roi_bgr: np.ndarray) -> np.ndarray:
                self.calls += 1
                return np.ones((160, 160, 3), dtype=np.float32) * 0.5

        class _FakeCamCap:
            def __init__(self) -> None:
                self.released = False

            def read(self):
                time.sleep(0.002)
                return True, np.full((240, 320, 3), 100, dtype=np.uint8)

            def release(self) -> None:
                self.released = True

        fake_cap = _FakeCamCap()
        fake_gen = _FakeGen()
        vcam = VirtualCameraOutput(width=320, height=240, fps=30, enabled=False)

        pipeline = CloakPipeline(
            width=320,
            height=240,
            fps=30,
            no_vcam=True,
            mode="mesh",
            anti_flicker=True,
            max_faces=2,
            adaptive_blend=True,
            async_capture=True,
            generator_backend=fake_gen,
            use_camera=True,
            tracker=tracker,
            vcam=vcam,
            capture=fake_cap,
        )

        with pipeline:
            self.assertIsNotNone(pipeline._threaded_cam)
            self.assertTrue(pipeline._threaded_cam.is_running)
            res = pipeline.process_frame(compute_amplified=True)

        self.assertIsNone(pipeline._threaded_cam)
        self.assertEqual(res.metrics.face_count, 2)
        self.assertEqual(len(res.metrics.face_bboxes), 2)
        self.assertEqual(fake_gen.calls, 2)
        self.assertIn("faces=2", res.metrics.format_summary())
        self.assertGreater(int(res.cloaked_frame[120, 90, 0]), 100)
        self.assertGreater(int(res.cloaked_frame[120, 230, 0]), 100)
        self.assertEqual(int(res.cloaked_frame[5, 5, 0]), 100)

    def test_auto_boost_scales_unseen_face_up_to_safe_cap_1_50(self):
        from src.face_tracker import FaceRegion

        pert = np.full((160, 160, 3), 0.5, dtype=np.float32)
        applier = PerturbationApplier(
            perturbation_bgr=pert,
            strength=1.0,
            base_epsilon=20.0,
            feather_ratio=0.0,
            auto_boost=True,
            auto_boost_threshold=0.45,
            auto_boost_max_strength=1.50,
        )

        # Enrolled face stays below 0.45 threshold -> remains at base strength 1.0
        s0 = applier.update_face_similarity(track_id=0, similarity=0.20)
        self.assertAlmostEqual(s0, 1.0, places=3)

        # Unseen face starts at 0.70 (> 0.45) -> ramps smoothly up and caps at 1.50
        for _ in range(5):
            s1 = applier.update_face_similarity(track_id=1, similarity=0.70)
        self.assertAlmostEqual(s1, 1.50, places=3)

        frame = np.full((200, 300, 3), 100, dtype=np.uint8)
        regions = [
            FaceRegion(bbox=(20, 40, 80, 80), confidence=0.99, track_id=0),
            FaceRegion(bbox=(180, 40, 80, 80), confidence=0.99, track_id=1),
        ]
        cloaked, _amp = applier.apply_many(frame, regions, compute_amplified=False)
        # Enrolled face delta = 0.5 * 20 * 1.0 = +10 -> 110; unseen boosted face delta = +15 -> 115
        self.assertEqual(int(cloaked[80, 60, 0]), 110)
        self.assertEqual(int(cloaked[80, 220, 0]), 115)

    def test_out_of_range_normalization_and_safe_visual_clamp(self) -> None:
        from src.perturbation import normalize_perturbation_array

        # [0, 255] unsigned array is re-centered & normalized into [-1.0, 1.0]
        arr_u8 = np.full((32, 32, 3), 255.0, dtype=np.float32)
        arr_u8[:, :, 0] = 0.0
        norm_u8 = normalize_perturbation_array(arr_u8, input_color_space="RGB")
        self.assertGreaterEqual(float(norm_u8.min()), -1.0)
        self.assertLessEqual(float(norm_u8.max()), 1.0)

        # Signed unscaled [-16, 16] array scales back cleanly into [-1.0, 1.0]
        arr_16 = np.full((32, 32, 3), 16.0, dtype=np.float32)
        norm_16 = normalize_perturbation_array(arr_16, input_color_space="BGR")
        self.assertAlmostEqual(float(norm_16.max()), 1.0, places=5)

        # Heavy colored streaks + adaptive_blend clamp base perturbation to [-eps, +eps] BEFORE strength scaling
        streaks = np.zeros((160, 160, 3), dtype=np.float32)
        streaks[:, ::4, 0] = 1.0
        streaks[:, 2::4, 2] = -1.0
        applier = PerturbationApplier(
            perturbation_bgr=streaks,
            strength=1.0,
            adaptive_blend=True,
        )
        self.assertEqual(applier.base_epsilon, 6.0)
        self.assertEqual(applier.max_pixel_delta, 8.0)
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)
        c_10, _ = applier.apply(frame, (20, 20, 160, 160), compute_amplified=False)
        max_diff_10 = int(np.max(np.abs(c_10.astype(np.int32) - frame.astype(np.int32))))
        self.assertLessEqual(max_diff_10, 8)

        # Base clamp happens before strength multiplication so 0.5 -> 1.0 -> 1.5 scales proportionally
        plain_applier = PerturbationApplier(perturbation_bgr=np.ones((160, 160, 3), dtype=np.float32), strength=0.5, feather_ratio=0.0)
        c_05, _ = plain_applier.apply(frame, (20, 20, 160, 160), compute_amplified=False)
        plain_applier.strength = 1.0
        c_10_p, _ = plain_applier.apply(frame, (20, 20, 160, 160), compute_amplified=False)
        plain_applier.strength = 1.5
        c_15_p, _ = plain_applier.apply(frame, (20, 20, 160, 160), compute_amplified=False)
        self.assertEqual(int(c_05[100, 100, 0]) - 120, 3)
        self.assertEqual(int(c_10_p[100, 100, 0]) - 120, 6)
        self.assertEqual(int(c_15_p[100, 100, 0]) - 120, 9)

    def test_generator_eps_unified_scaling_and_adaptive_energy_preservation(self) -> None:
        lms = _make_face_landmarks(100.0, 100.0, 90.0, 110.0)
        tracker = FaceTracker(
            mode="mesh",
            bbox_padding=0.0,
            detector_fn=lambda _f: (lms, 0.99),
        )

        class _BoundedEpsGen:
            eps = 16.0 / 255.0

            def __init__(self) -> None:
                self.batch_calls = 0

            def generate_bgr(self, _roi: np.ndarray) -> np.ndarray:
                # Bounded [-eps, +eps] in [0, 1] space (~16/255 * 0.5 = 8/255)
                return np.ones((160, 160, 3), dtype=np.float32) * (0.5 * self.eps)

            def generate_batch_bgr(self, rois):
                self.batch_calls += 1
                return [self.generate_bgr(r) for r in rois]

        gen = _BoundedEpsGen()
        vcam = VirtualCameraOutput(width=200, height=200, fps=30, enabled=False)
        pipe = CloakPipeline(
            width=200,
            height=200,
            fps=30,
            no_vcam=True,
            use_camera=False,
            mode="mesh",
            adaptive_blend=True,
            strength=1.30,
            generator_backend=gen,
            tracker=tracker,
            vcam=vcam,
        )
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)
        with pipe:
            res = pipe.process_frame(frame, compute_amplified=False)
        # Bounded 8.0/255 * strength(1.30) ~ 10 px delta (clean_face + strength * perturbation)
        center_delta = int(res.cloaked_frame[100, 100, 0]) - 120
        self.assertGreaterEqual(center_delta, 8)
        self.assertLessEqual(center_delta, 12)

        # Bounded perturbation.npy in [-eps, +eps] [0, 1] space applies clean + strength * pert without double-scaling
        bounded_npy = np.full((160, 160, 3), 14.0 / 255.0, dtype=np.float32)
        applier_b = PerturbationApplier(perturbation_bgr=bounded_npy, strength=1.0, feather_ratio=0.0)
        cloaked_b, _ = applier_b.apply(frame, (20, 20, 160, 160), compute_amplified=False)
        self.assertEqual(int(cloaked_b[100, 100, 0]) - 120, 14)

        onnx_path = Path(__file__).resolve().parents[2] / "ml_core" / "output" / "p3_onnx_test" / "generator.onnx"
        enroll_face = Path(__file__).resolve().parents[2] / "ml_core" / "data" / "enrollment" / "face_000.png"
        if onnx_path.is_file() and enroll_face.is_file():
            import cv2

            face_img = cv2.imread(str(enroll_face))
            if face_img is not None:
                scene = np.full((240, 240, 3), 140, dtype=np.uint8)
                scene[40:200, 40:200] = cv2.resize(face_img, (160, 160))
                lms_real = _make_face_landmarks(120.0, 120.0, 140.0, 150.0)
                t_real = FaceTracker(mode="mesh", bbox_padding=0.0, detector_fn=lambda _f: (lms_real, 0.99))
                pipe_onnx = CloakPipeline(
                    generator_path=onnx_path,
                    width=240,
                    height=240,
                    fps=30,
                    no_vcam=True,
                    use_camera=False,
                    mode="mesh",
                    adaptive_blend=True,
                    strength=1.0,
                    tracker=t_real,
                    vcam=VirtualCameraOutput(width=240, height=240, fps=30, enabled=False),
                )
                with pipe_onnx:
                    res_onnx = pipe_onnx.process_frame(scene, compute_amplified=False)
                max_diff = int(np.max(np.abs(res_onnx.cloaked_frame.astype(np.int32) - scene.astype(np.int32))))
                self.assertGreaterEqual(max_diff, 8)
                self.assertLessEqual(max_diff, 22)

    def test_amplified_visualization_tracks_strength_and_overrides_reset(self) -> None:
        pert = np.full((160, 160, 3), 12.0 / 255.0, dtype=np.float32)
        pert[:80, :, :] = -12.0 / 255.0
        applier = PerturbationApplier(
            perturbation_bgr=pert,
            strength=1.0,
            enabled=True,
            feather_ratio=0.0,
            auto_boost=True,
            auto_boost_threshold=0.45,
        )
        frame = np.full((200, 200, 3), 120, dtype=np.uint8)
        bbox = (20, 20, 160, 160)

        # Simulate prior auto-boost up to 1.50
        applier.update_face_similarity(track_id=0, similarity=0.85)
        self.assertGreater(applier.get_face_strength(0), 1.0)

        # Moving strength down to 0.00 must reset auto-boost and yield flat 128 neutral gray
        applier.strength = 0.0
        c0, amp0 = applier.apply(frame, bbox, compute_amplified=True)
        np.testing.assert_array_equal(c0, frame)
        self.assertEqual(int(amp0.min()), 128)
        self.assertEqual(int(amp0.max()), 128)

        # Increasing strength toward 2.00 visibly intensifies 128 + diff * 10.0
        applier.strength = 0.5
        c_half, amp_half = applier.apply(frame, bbox, compute_amplified=True)
        expected_half = np.clip(128.0 + (c_half.astype(np.float32) - frame.astype(np.float32)) * 10.0, 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(amp_half, expected_half)

        applier.strength = 1.5
        c_high, amp_high = applier.apply(frame, bbox, compute_amplified=True)
        dev_half = float(np.abs(amp_half.astype(np.float32) - 128.0).mean())
        dev_high = float(np.abs(amp_high.astype(np.float32) - 128.0).mean())
        self.assertGreater(dev_high, dev_half)
        self.assertFalse(np.array_equal(c_high, c_half))


if __name__ == "__main__":
    unittest.main()
