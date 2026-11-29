"""ui/tests/test_ui.py

Headless unit tests for the FaceCloak UI (Person 4).

All tests run without a physical display by setting
QT_QPA_PLATFORM=offscreen before importing Qt.
"""

from __future__ import annotations

import os
import sys
import math
import time
import types
import threading
import tempfile
import unittest
from unittest import mock

# ---------------------------------------------------------------------------
# Force offscreen rendering — must happen before ANY PySide6 import
# ---------------------------------------------------------------------------
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Add repo root to path
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

# ---------------------------------------------------------------------------
# Shared QApplication instance (created once for all tests)
# ---------------------------------------------------------------------------
_app = None


def _get_app():
    global _app
    if _app is None:
        from PySide6.QtWidgets import QApplication
        _app = QApplication.instance() or QApplication(sys.argv)
    return _app


def _pump_events_until(predicate, timeout_s: float = 5.0) -> bool:
    """Process Qt events on the main thread until ``predicate()`` becomes True."""
    app = _get_app()
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


# ===========================================================================
# TestProtectionScoreCard — colour thresholds
# ===========================================================================

class TestProtectionScoreCard(unittest.TestCase):
    """ProtectionScoreCard must render the right colour band per score."""

    def setUp(self):
        app = _get_app()
        from ui.src.controls import ProtectionScoreCard
        self.card = ProtectionScoreCard()

    def _bg_color(self) -> str:
        """Extract the background color keyword from the widget stylesheet."""
        style = self.card.styleSheet()
        # e.g. "background-color: #c62828;"
        for part in style.split(";"):
            part = part.strip()
            if "background-color" in part:
                return part.split(":")[-1].strip().lower()
        return ""

    def test_score_below_50_is_red(self):
        self.card.update_score(30.0, is_protected=False)
        bg = self._bg_color()
        self.assertIn("c62828", bg, f"Expected red bg for score=30, got: {bg}")

    def test_score_50_to_80_is_amber(self):
        self.card.update_score(65.0, is_protected=True)
        bg = self._bg_color()
        self.assertIn("e65100", bg, f"Expected amber bg for score=65, got: {bg}")

    def test_score_above_80_is_green(self):
        self.card.update_score(90.0, is_protected=True)
        bg = self._bg_color()
        self.assertIn("1b5e20", bg, f"Expected green bg for score=90, got: {bg}")

    def test_score_exactly_50_is_amber(self):
        self.card.update_score(50.0, is_protected=True)
        bg = self._bg_color()
        self.assertIn("e65100", bg, f"Expected amber bg for score=50, got: {bg}")

    def test_score_exactly_80_is_green(self):
        self.card.update_score(80.0, is_protected=True)
        bg = self._bg_color()
        self.assertIn("1b5e20", bg, f"Expected green bg for score=80, got: {bg}")


# ===========================================================================
# TestStrengthSlider
# ===========================================================================

class TestStrengthSlider(unittest.TestCase):
    """StrengthSlider emits float values in [0, 2] and clamps correctly."""

    def setUp(self):
        app = _get_app()
        from ui.src.controls import StrengthSlider
        self.slider = StrengthSlider(default=1.0)
        self._emitted: list[float] = []
        self.slider.strength_changed.connect(self._emitted.append)

    def test_default_value(self):
        self.assertAlmostEqual(self.slider.value(), 1.0, places=2)

    def test_set_value_zero(self):
        self.slider.set_value(0.0)
        self.assertAlmostEqual(self.slider.value(), 0.0, places=2)

    def test_set_value_max(self):
        self.slider.set_value(2.0)
        self.assertAlmostEqual(self.slider.value(), 2.0, places=2)

    def test_emits_on_programmatic_change(self):
        self.slider.set_value(0.5)
        # Signal emitted at least once
        self.assertTrue(len(self._emitted) >= 1)
        self.assertAlmostEqual(self._emitted[-1], 0.5, places=2)

    def test_step_rounding(self):
        """All emitted values must be multiples of 0.05."""
        from PySide6.QtCore import Qt
        self.slider._slider.setValue(7)   # 7 × 0.05 = 0.35
        vals = self._emitted
        for v in vals:
            # each value should be a multiple of 0.05 (within float tolerance)
            remainder = round(v % 0.05, 6)
            self.assertAlmostEqual(min(remainder, 0.05 - remainder), 0.0, places=4,
                                   msg=f"Value {v} is not a multiple of 0.05")


# ===========================================================================
# TestMockWorkerFrames — PipelineWorker mock produces valid frames
# ===========================================================================

class TestMockWorkerFrames(unittest.TestCase):
    """PipelineWorker in mock mode must emit correctly-shaped BGR frames."""

    def setUp(self):
        app = _get_app()

    def test_mock_frames_emitted(self):
        from ui.src.worker import PipelineWorker

        received: list[tuple] = []
        lock = threading.Event()

        worker = PipelineWorker(mock=True, width=320, height=240, target_fps=60.0)

        def _capture(raw, amp, cloaked, metrics):
            received.append((raw, amp, cloaked, metrics))
            if len(received) >= 5:
                lock.set()

        worker.frame_ready.connect(_capture)
        worker.start()

        triggered = _pump_events_until(lambda: len(received) >= 5, timeout_s=5.0)
        worker.stop()

        self.assertTrue(triggered, "Did not receive 5 frames within 5 seconds")
        self.assertGreaterEqual(len(received), 5)

        raw, amp, cloaked, metrics = received[0]
        # Shape checks
        self.assertEqual(raw.shape, (240, 320, 3))
        self.assertEqual(cloaked.shape, (240, 320, 3))
        self.assertEqual(raw.dtype, np.uint8)
        self.assertEqual(cloaked.dtype, np.uint8)

        # Metrics must have expected keys
        for key in ("det_ms", "app_ms", "total_ms"):
            self.assertIn(key, metrics, f"Missing metrics key: {key}")

    def test_cloak_toggle_does_not_crash(self):
        from ui.src.worker import PipelineWorker

        worker = PipelineWorker(mock=True, width=160, height=120, target_fps=60.0)
        worker.start()
        import time
        time.sleep(0.1)
        worker.set_enabled(False)
        time.sleep(0.1)
        worker.set_enabled(True)
        time.sleep(0.05)
        worker.stop()


# ===========================================================================
# TestScorerWorkerThrottle — ScorerWorker only scores every N frames
# ===========================================================================

class TestScorerWorkerThrottle(unittest.TestCase):
    """ScorerWorker must only emit score_ready every throttle_frames calls."""

    def setUp(self):
        app = _get_app()

    def test_throttle_ratio(self):
        from ui.src.worker import ScorerWorker

        throttle = 5
        scores: list[dict] = []
        lock = threading.Event()

        worker = ScorerWorker(mock=True, throttle_frames=throttle)
        worker.score_ready.connect(scores.append)
        worker.start()

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        total_submissions = 20
        for _ in range(total_submissions):
            worker.submit_frame(frame, frame, True)

        # Give the worker time to process and dispatch queued signals
        _pump_events_until(lambda: len(scores) >= 1, timeout_s=2.0)
        time.sleep(0.15)
        app = _get_app().processEvents()
        worker.stop()

        # Expect floor(20 / 5) = 4 score emissions (may be fewer if queue drops)
        expected = total_submissions // throttle
        self.assertGreater(len(scores), 0, "No scores emitted at all")
        self.assertLessEqual(len(scores), expected + 1,
                             f"Too many scores: got {len(scores)}, expected ≤ {expected + 1}")

    def test_score_dict_keys(self):
        from ui.src.worker import ScorerWorker

        scores: list[dict] = []
        worker = ScorerWorker(mock=True, throttle_frames=1)
        worker.score_ready.connect(scores.append)
        worker.start()

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(3):
            worker.submit_frame(frame, frame, True)

        _pump_events_until(lambda: len(scores) >= 1, timeout_s=2.0)
        worker.stop()

        self.assertGreater(len(scores), 0)
        expected_keys = {"cosine_similarity", "protection_score", "is_protected", "inference_ms", "ssim"}
        for key in expected_keys:
            self.assertIn(key, scores[-1], f"Missing key: {key}")

    def test_mock_score_range(self):
        """Mock scores must be in sensible numeric ranges."""
        from ui.src.worker import ScorerWorker

        scores: list[dict] = []
        worker = ScorerWorker(mock=True, throttle_frames=1)
        worker.score_ready.connect(scores.append)
        worker.start()

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        for _ in range(10):
            worker.submit_frame(frame, frame, True)

        _pump_events_until(lambda: len(scores) >= 2, timeout_s=2.0)
        worker.stop()
        self.assertGreater(len(scores), 0)

        for s in scores:
            self.assertGreaterEqual(s["cosine_similarity"], 0.0)
            self.assertLessEqual(s["cosine_similarity"], 1.0)
            self.assertGreaterEqual(s["protection_score"], 0.0)
            self.assertLessEqual(s["protection_score"], 100.0)
            self.assertIn(s["is_protected"], (True, False))


# ===========================================================================
# TestRecordingController
# ===========================================================================

class TestRecordingController(unittest.TestCase):
    """RecordingController creates, writes, and releases VideoWriter cleanly."""

    def test_toggle_start_stop(self):
        from ui.src.worker import RecordingController

        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "test_out.mp4")
            rc = RecordingController(output_path=out, fps=10.0, panel_size=(64, 48))

            self.assertFalse(rc.recording)
            rc.toggle()
            self.assertTrue(rc.recording)
            rc.toggle()
            self.assertFalse(rc.recording)
            # File should exist after recording
            self.assertTrue(os.path.exists(out))

    def test_write_frame_does_not_crash(self):
        from ui.src.worker import RecordingController

        with tempfile.TemporaryDirectory() as tmpdir:
            out = os.path.join(tmpdir, "test_write.mp4")
            rc = RecordingController(output_path=out, fps=10.0, panel_size=(64, 48))
            rc.start()

            raw = np.zeros((48, 64, 3), dtype=np.uint8)
            amp = np.ones((48, 64, 3), dtype=np.uint8) * 127
            cloaked = np.ones((48, 64, 3), dtype=np.uint8) * 60

            for _ in range(5):
                rc.write_frame(raw, amp, cloaked)

            rc.stop()
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 0)

    def test_write_when_not_recording_is_noop(self):
        """write_frame must silently no-op when not recording."""
        from ui.src.worker import RecordingController
        rc = RecordingController()
        raw = np.zeros((48, 64, 3), dtype=np.uint8)
        # Must not raise
        rc.write_frame(raw, raw, raw)


# ===========================================================================
# TestSimilarityBadge — threshold logic
# ===========================================================================

class TestSimilarityBadge(unittest.TestCase):
    """SimilarityBadge must reflect protected/matched state correctly."""

    def setUp(self):
        app = _get_app()
        from ui.src.video_panels import SimilarityBadge
        self.badge = SimilarityBadge()

    def test_below_threshold_shows_protected(self):
        self.badge.update_similarity(0.30)
        text = self.badge._status_label.text()
        self.assertIn("PROTECTED", text)

    def test_above_threshold_shows_matched(self):
        self.badge.update_similarity(0.75)
        text = self.badge._status_label.text()
        self.assertIn("MATCHED", text)

    def test_value_label_updated(self):
        self.badge.update_similarity(0.42)
        val_text = self.badge._value_label.text()
        self.assertIn("0.42", val_text)

    def test_clamp_above_1(self):
        """Should clamp to 1.0 without crashing."""
        self.badge.update_similarity(1.5)
        val_text = self.badge._value_label.text()
        self.assertIn("1.000", val_text)

    def test_clamp_below_0(self):
        self.badge.update_similarity(-0.1)
        val_text = self.badge._value_label.text()
        self.assertIn("0.000", val_text)


# ===========================================================================
# TestVideoLabel — frame rendering
# ===========================================================================

class TestVideoLabel(unittest.TestCase):
    """VideoLabel must accept a BGR frame without crashing."""

    def setUp(self):
        app = _get_app()
        from ui.src.video_panels import VideoLabel
        self.label = VideoLabel("Test Panel")

    def test_update_valid_frame(self):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        self.label.update_frame(frame)
        # pixmap should now be set (not null)
        self.assertFalse(self.label.pixmap() is None)

    def test_update_none_shows_placeholder(self):
        self.label.update_frame(None)
        self.assertIn("No Signal", self.label.text())

    def test_update_empty_array_shows_placeholder(self):
        self.label.update_frame(np.array([]))
        self.assertIn("No Signal", self.label.text())


# ===========================================================================
# TestMainWindowTabs & TestUploadCloakerTab (Phase 2)
# ===========================================================================

class TestMainWindowTabs(unittest.TestCase):
    """MainWindow must wrap Live Video, Photo Upload, and Stress-Test tabs in QTabWidget."""

    def test_two_tabs_present_in_mock_mode(self):
        app = _get_app()
        from ui.src.main_window import MainWindow

        win = MainWindow(mock=True, no_vcam=True, width=160, height=120, target_fps=30.0)
        try:
            self.assertEqual(win._tabs.count(), 3)
            self.assertIn("Live Video Cloak", win._tabs.tabText(0))
            self.assertIn("Photo Upload Cloaker", win._tabs.tabText(1))
            self.assertIn("Stress-Test & Report", win._tabs.tabText(2))

            # Switch between tabs cleanly
            win._tabs.setCurrentIndex(2)
            self.assertEqual(win._tabs.currentIndex(), 2)
            win._tabs.setCurrentIndex(1)
            self.assertEqual(win._tabs.currentIndex(), 1)
            win._tabs.setCurrentIndex(0)
            self.assertEqual(win._tabs.currentIndex(), 0)
        finally:
            win.close()
            app = _get_app().processEvents()


class TestUploadCloakerTab(unittest.TestCase):
    """UploadCloakerTab loads, cloaks in a background QThread, updates badges, and saves."""

    def setUp(self):
        app = _get_app()

    def test_mock_upload_cloak_and_save_flow(self):
        import cv2
        from ui.src.upload_tab import UploadCloakerTab

        tab = UploadCloakerTab(mock=True)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                in_path = os.path.join(tmpdir, "portrait.png")
                save_path = os.path.join(tmpdir, "portrait_cloaked.png")

                img = np.full((160, 160, 3), 128, dtype=np.uint8)
                cv2.circle(img, (80, 80), 40, (90, 140, 200), -1)
                self.assertTrue(cv2.imwrite(in_path, img))

                # Load via browse dialog mock
                with mock.patch(
                    "ui.src.upload_tab.QFileDialog.getOpenFileName",
                    return_value=(in_path, "Images (*.png *.jpg *.jpeg)"),
                ):
                    tab._on_browse_clicked()

                self.assertTrue(tab._cloak_btn.isEnabled())
                self.assertFalse(tab._save_btn.isEnabled())
                self.assertFalse(tab._original_panel.video.pixmap().isNull())

                # Set strength and run background QThread cloaking
                tab._strength_slider.set_value(1.25)
                tab.start_cloaking()
                done = _pump_events_until(lambda: tab._save_btn.isEnabled(), timeout_s=5.0)
                self.assertTrue(done, "UploadCloakWorker did not finish within 5 seconds")

                self.assertIsNotNone(tab._cloaked_bgr)
                self.assertFalse(tab._cloaked_panel.video.pixmap().isNull())
                self.assertIn("PROTECTED", tab._after_sim_badge._status_label.text())
                self.assertIn("MATCHED", tab._before_sim_badge._status_label.text())
                self.assertIn("%", tab._protection_card._score_label.text())
                self.assertNotEqual(tab._ssim_value_label.text(), "—")

                # Save via QFileDialog.getSaveFileName mock
                with mock.patch(
                    "ui.src.upload_tab.QFileDialog.getSaveFileName",
                    return_value=(save_path, "PNG Image (*.png)"),
                ):
                    tab._on_save_clicked()

                self.assertTrue(os.path.isfile(save_path))
                saved = cv2.imread(save_path)
                self.assertIsNotNone(saved)
                self.assertEqual(saved.shape, img.shape)
                self.assertFalse(np.array_equal(saved, img))
        finally:
            tab.shutdown()

    def test_non_mock_upload_tab_calls_evaluation_and_displays_real_scores(self):
        import cv2
        from ui.src.upload_tab import UploadCloakerTab

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, "face.png")
            pert_path = os.path.join(tmpdir, "perturbation.npy")
            img = np.full((160, 160, 3), 128, dtype=np.uint8)
            cv2.imwrite(in_path, img)
            np.save(pert_path, np.zeros((160, 160, 3), dtype=np.float32))

            called = {}

            def fake_cloak_uploaded(inp, outp, perturbation_path=None, strength=1.0):
                called["perturbation_path"] = perturbation_path
                called["strength"] = strength
                cv2.imwrite(str(outp), np.clip(img.astype(np.int16) + 10, 0, 255).astype(np.uint8))
                return {
                    "output_path": str(outp),
                    "cosine_similarity": 0.2345,
                    "protection_score": 94.1,
                    "ssim": 0.9812,
                    "is_protected": True,
                }

            tab = UploadCloakerTab(mock=False, perturbation_path=pert_path)
            try:
                self.assertTrue(tab.load_photo(in_path))
                tab._strength_slider.set_value(1.5)
                with mock.patch("ui.src.upload_tab._try_import_upload_cloaker", return_value=fake_cloak_uploaded):
                    tab.start_cloaking()
                    done = _pump_events_until(lambda: tab._save_btn.isEnabled(), timeout_s=5.0)
                self.assertTrue(done)
                self.assertEqual(called.get("perturbation_path"), pert_path)
                self.assertAlmostEqual(called.get("strength"), 1.5, places=2)
                self.assertIn("0.234", tab._after_sim_badge._value_label.text())
                self.assertIn("94%", tab._protection_card._score_label.text())
                self.assertEqual(tab._ssim_value_label.text(), "0.9812")
            finally:
                tab.shutdown()


class TestEndToEndIntegration(unittest.TestCase):
    """Integration checks across ui, video_pipeline, evaluation, and ml_core."""

    def test_perturbation_auto_discovery_priority_and_cli_defaults(self):
        from ui.main import parse_args, resolve_perturbation_path

        # CLI defaults: --mode mesh and --anti-flicker True
        defaults = parse_args([])
        self.assertEqual(defaults.mode, "mesh")
        self.assertTrue(defaults.anti_flicker)

        overridden = parse_args(["--mode", "bbox", "--no-anti-flicker", "--no-vcam"])
        self.assertEqual(overridden.mode, "bbox")
        self.assertFalse(overridden.anti_flicker)
        self.assertTrue(overridden.no_vcam)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path_tmpdir = tmpdir
            vp_dummy = os.path.join(root, "video_pipeline", "perturbation.npy")
            ml_out = os.path.join(root, "ml_core", "output", "perturbation.npy")
            ml_cloak = os.path.join(root, "ml_core", "output", "my_cloak", "perturbation.npy")
            os.makedirs(os.path.dirname(vp_dummy), exist_ok=True)
            os.makedirs(os.path.dirname(ml_out), exist_ok=True)
            os.makedirs(os.path.dirname(ml_cloak), exist_ok=True)

            np.save(vp_dummy, np.zeros((160, 160, 3), dtype=np.float32))
            p0, _ = resolve_perturbation_path(None, root)
            self.assertEqual(p0, vp_dummy)

            np.save(ml_out, np.zeros((160, 160, 3), dtype=np.float32))
            p1, _ = resolve_perturbation_path(None, root)
            self.assertEqual(p1, ml_out)

            np.save(ml_cloak, np.zeros((160, 160, 3), dtype=np.float32))
            p2, _ = resolve_perturbation_path(None, root)
            self.assertEqual(p2, ml_cloak)

    def test_cross_module_imports_and_mesh_pipeline_contract(self):
        import importlib.util

        app = _get_app()
        from video_pipeline.src.face_tracker import CANONICAL_MESH_UV, FaceTracker
        from video_pipeline.src.pipeline import CloakPipeline
        from ui.src.controls import ControlPanel

        if importlib.util.find_spec("torch"):
            from ml_core.src.models import ArcFaceWrapper, FaceNetWrapper
            self.assertTrue(callable(ArcFaceWrapper))
            self.assertTrue(callable(FaceNetWrapper))
        else:
            self.assertTrue(os.path.isfile(os.path.join(_REPO_ROOT, "ml_core", "src", "models.py")))

        if importlib.util.find_spec("pandas") and importlib.util.find_spec("skimage"):
            from evaluation.src.upload_cloaker import cloak_uploaded_photo
            self.assertTrue(callable(cloak_uploaded_photo))
        else:
            self.assertTrue(os.path.isfile(os.path.join(_REPO_ROOT, "evaluation", "src", "upload_cloaker.py")))

        ctrl = ControlPanel(initial_mode="mesh", initial_anti_flicker=True)
        modes: list[str] = []
        afs: list[bool] = []
        ctrl.mode_changed.connect(modes.append)
        ctrl.anti_flicker_changed.connect(afs.append)
        ctrl.mode_combo.setCurrentIndex(1)  # BBox
        ctrl.anti_flicker_cb.setChecked(False)
        self.assertEqual(modes, ["bbox"])
        self.assertEqual(afs, [False])

        # Verify CloakPipeline accepts mode="mesh" and anti_flicker=True with perturbation.npy
        pert_file = os.path.join(_REPO_ROOT, "video_pipeline", "perturbation.npy")
        lms = np.array([60.0, 40.0], dtype=np.float32) + CANONICAL_MESH_UV * np.array([120.0, 140.0], dtype=np.float32)
        tracker = FaceTracker(mode="mesh", detector_fn=lambda _f: (lms, 0.99))
        pipe = CloakPipeline(
            perturbation_path=pert_file,
            width=320,
            height=240,
            no_vcam=True,
            mode="mesh",
            anti_flicker=True,
            use_camera=False,
            tracker=tracker,
        )
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        with pipe:
            res = pipe.process_frame(frame)
        self.assertTrue(res.metrics.face_detected)
        self.assertFalse(np.array_equal(res.cloaked_frame, frame))


# ===========================================================================
# 10. Phase 3 Polish: 3 Tabs, Sidebar Controls, Shortcuts, & Stress-Test Tab
# ===========================================================================

class TestPhase3Features(unittest.TestCase):
    """Verify Phase 3 features cleanly in headless offscreen mode."""

    def test_phase3_cli_flags_and_main_window_three_tabs(self):
        app = _get_app()
        from ui.main import parse_args
        from ui.src.main_window import MainWindow

        args_default = parse_args(["--mock"])
        self.assertEqual(args_default.max_faces, 1)
        self.assertTrue(args_default.adaptive_blend)
        self.assertTrue(args_default.async_capture)
        self.assertIsNone(args_default.generator)

        args_custom = parse_args([
            "--mock",
            "--max-faces", "3",
            "--no-adaptive-blend",
            "--no-async-capture",
            "--generator", "my_gen.onnx",
        ])
        self.assertEqual(args_custom.max_faces, 3)
        self.assertFalse(args_custom.adaptive_blend)
        self.assertFalse(args_custom.async_capture)
        self.assertEqual(args_custom.generator, "my_gen.onnx")

        win = MainWindow(
            mock=True,
            no_vcam=True,
            max_faces=2,
            adaptive_blend=True,
            async_capture=True,
        )
        self.assertEqual(win._tabs.count(), 3)
        self.assertIn("Live Video", win._tabs.tabText(0))
        self.assertIn("Photo Upload", win._tabs.tabText(1))
        self.assertIn("Stress-Test", win._tabs.tabText(2))

        # Test recording indicator toggle + fullscreen shortcut helper without crash
        self.assertFalse(win._rec_badge.isVisible())
        win._toggle_recording()
        self.assertTrue(win._recorder.recording)
        self.assertFalse(win._rec_badge.isHidden())
        win._toggle_recording()
        self.assertFalse(win._recorder.recording)
        self.assertTrue(win._rec_badge.isHidden())

        win.toggle_fullscreen()
        app.processEvents()
        win.toggle_fullscreen()
        app.processEvents()
        win.close()

    def test_phase3_sidebar_controls_and_faces_telemetry(self):
        app = _get_app()
        from ui.src.controls import ControlPanel

        ctrl = ControlPanel(
            initial_max_faces=2,
            initial_adaptive_blend=True,
            initial_async_capture=True,
        )
        self.assertEqual(ctrl.max_faces_spin.value(), 2)
        self.assertTrue(ctrl.adaptive_blend_cb.isChecked())
        self.assertTrue(ctrl.async_capture_cb.isChecked())

        faces_events: list[int] = []
        adapt_events: list[bool] = []
        async_events: list[bool] = []
        src_events: list[str] = []
        ctrl.max_faces_changed.connect(faces_events.append)
        ctrl.adaptive_blend_changed.connect(adapt_events.append)
        ctrl.async_capture_changed.connect(async_events.append)
        ctrl.cloak_source_changed.connect(src_events.append)

        ctrl.max_faces_spin.setValue(4)
        ctrl.adaptive_blend_cb.setChecked(False)
        ctrl.async_capture_cb.setChecked(False)
        ctrl.set_cloak_source("ml_core/output/my_gen/generator.onnx", emit=True)

        self.assertEqual(faces_events, [4])
        self.assertEqual(adapt_events, [False])
        self.assertEqual(async_events, [False])
        self.assertEqual(src_events, ["ml_core/output/my_gen/generator.onnx"])

        ctrl.update_telemetry(
            fps=60.0,
            metrics={"det_ms": 4.2, "app_ms": 2.1, "total_ms": 6.3, "face_count": 3},
            vcam_active=True,
        )
        self.assertEqual(ctrl.telemetry._faces_label.text(), "Faces: 3")
        self.assertEqual(ctrl.telemetry._fields["fps"].text(), "60.0")

    def test_benchmark_tab_mock_stress_test_and_report_export(self):
        app = _get_app()
        import cv2
        from ui.src.benchmark_tab import BenchmarkTab
        from ui.src.upload_tab import UploadCloakerTab

        with tempfile.TemporaryDirectory() as tmp:
            photo_path = os.path.join(tmp, "portrait.png")
            img = np.full((240, 240, 3), 130, dtype=np.uint8)
            cv2.circle(img, (120, 120), 65, (185, 165, 150), -1)
            cv2.imwrite(photo_path, img)

            upload_tab = UploadCloakerTab(mock=True)
            self.assertTrue(upload_tab.load_photo(photo_path))

            bench_tab = BenchmarkTab(mock=True, upload_tab=upload_tab)
            self.assertTrue(bench_tab.use_upload_tab_photo())
            self.assertTrue(bench_tab._run_btn.isEnabled())

            bench_tab.start_stress_test()
            done = _pump_events_until(lambda: bench_tab._last_result is not None, timeout_s=8.0)
            app.processEvents()

            self.assertTrue(done, "Mock stress-test did not finish within timeout")
            res = bench_tab._last_result
            assert res is not None
            self.assertTrue(os.path.isfile(res["chart_path"]))
            self.assertEqual(bench_tab._table.rowCount(), 9)
            self.assertIn(bench_tab._status_val.text(), ("PASS", "FAIL"))
            self.assertTrue(bench_tab._export_btn.isEnabled())
            self.assertIsNotNone(bench_tab._chart_label.pixmap())
            self.assertFalse(bench_tab._chart_label.pixmap().isNull())

            report_out = os.path.join(tmp, "evaluation_report.md")
            self.assertTrue(bench_tab.export_report_to_path(report_out))
            self.assertTrue(os.path.isfile(report_out))
            with open(report_out, "r", encoding="utf-8") as f:
                md = f.read()
            self.assertIn("Face-Cloak Evaluation Benchmark Report", md)
            self.assertIn("Worst-Case Degraded Similarity", md)

            bench_tab.shutdown()
            upload_tab.shutdown()

    def test_live_benchmark_tab_surfaces_error_instead_of_mock_fallback(self):
        app = _get_app()
        import cv2
        from unittest.mock import patch
        from ui.src.benchmark_tab import BenchmarkTab, StressTestWorker

        with tempfile.TemporaryDirectory() as tmp:
            photo_path = os.path.join(tmp, "portrait.png")
            cv2.imwrite(photo_path, np.full((160, 160, 3), 120, dtype=np.uint8))

            bench_tab = BenchmarkTab(mock=False)
            self.assertTrue(bench_tab.load_photo(photo_path))
            self.assertAlmostEqual(bench_tab._strength_spin.value(), 1.5, places=2)

            errors: list[str] = []
            bench_tab.status_message.connect(errors.append)

            with patch.object(
                StressTestWorker,
                "_run_real_stress_test",
                side_effect=RuntimeError("synthetic evaluation boom"),
            ):
                bench_tab.start_stress_test()
                done = _pump_events_until(
                    lambda: bench_tab._status_val.text() == "ERROR",
                    timeout_s=5.0,
                )
                app.processEvents()

            self.assertTrue(done, "Live stress-test failure was not surfaced to UI")
            self.assertIsNone(bench_tab._last_result)
            self.assertIn("synthetic evaluation boom", bench_tab._status_note.text())
            self.assertTrue(any("synthetic evaluation boom" in m for m in errors))
            bench_tab.shutdown()

    def test_live_benchmark_tab_uses_real_evaluation_modules_not_mock(self):
        import importlib.util
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        import cv2
        import numpy as _np
        from ui.src.benchmark_tab import BenchmarkTab

        app = _get_app()
        if not (importlib.util.find_spec("pandas") and importlib.util.find_spec("torch")):
            self.skipTest("evaluation deps (pandas/torch) not installed in this venv")

        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = os.path.join(tmp, "out")
            os.makedirs(tmp_path, exist_ok=True)
            photo_path = os.path.join(tmp, "face.png")
            cv2.imwrite(photo_path, _np.full((160, 160, 3), 140, dtype=_np.uint8))
            pert_path = os.path.join(tmp, "pert.npy")
            _np.save(pert_path, _np.zeros((160, 160, 3), dtype=_np.float32))

            captured: dict = {}

            def _fake_cloak(input_path, output_path, strength=1.0, perturbation_path=None):
                captured["strength"] = strength
                captured["perturbation_path"] = perturbation_path
                cv2.imwrite(str(output_path), _np.full((160, 160, 3), 142, dtype=_np.uint8))
                return SimpleNamespace(output_path=str(output_path))

            class _FakeEvaluator:
                def __init__(self, recognizer=None):
                    captured["recognizer_cls"] = type(recognizer).__name__

                def run_stress_test(self, clean_bgr, cloaked_bgr, output_dir, **kwargs):
                    out_d = os.fspath(output_dir)
                    df = pd.DataFrame(
                        [
                            {
                                "degradation": "Baseline (Cloaked)",
                                "cosine_similarity": 0.25,
                                "protection_score": 58.3,
                                "ssim": 0.97,
                                "is_protected": True,
                            },
                            {
                                "degradation": "JPEG Q=30",
                                "cosine_similarity": 0.42,
                                "protection_score": 30.0,
                                "ssim": 0.90,
                                "is_protected": True,
                            },
                        ]
                    )
                    summary = {
                        "clean_cosine_similarity": 1.0,
                        "cloaked_cosine_similarity": 0.25,
                        "protection_score": 58.3,
                        "ssim": 0.97,
                        "stress_test_survival_rate": 100.0,
                        "threshold": 0.60,
                    }
                    csv_p = os.path.join(out_d, "stress_test_results.csv")
                    json_p = os.path.join(out_d, "stress_test_results.json")
                    plot_p = os.path.join(out_d, "robustness_curve.png")
                    df.to_csv(csv_p, index=False)
                    with open(json_p, "w", encoding="utf-8") as jf:
                        json.dump(summary, jf)
                    cv2.imwrite(plot_p, _np.zeros((100, 200, 3), dtype=_np.uint8))
                    from pathlib import Path as _P
                    return df, summary, _P(csv_p), _P(json_p), _P(plot_p)

            bench_tab = BenchmarkTab(mock=False, perturbation_path=pert_path)
            bench_tab.load_photo(photo_path)
            bench_tab._strength_spin.setValue(1.5)

            with (
                patch("evaluation.src.recognizer.VictimRecognizer") as mock_rec_cls,
                patch("evaluation.src.upload_cloaker.cloak_uploaded_photo", side_effect=_fake_cloak),
                patch("evaluation.src.robustness.RobustnessEvaluator", side_effect=_FakeEvaluator),
            ):
                mock_rec_cls.return_value = SimpleNamespace(facenet_threshold=0.60)
                bench_tab.start_stress_test()
                done = _pump_events_until(lambda: bench_tab._last_result is not None, timeout_s=8.0)

            self.assertTrue(done)
            assert bench_tab._last_result is not None
            self.assertFalse(bench_tab._last_result["used_fallback"])
            self.assertIn("(Live)", bench_tab._status_note.text())
            self.assertAlmostEqual(captured["strength"], 1.5, places=2)
            self.assertEqual(captured["perturbation_path"], pert_path)
            self.assertTrue(os.path.isfile(bench_tab._last_result["json_path"]))
            self.assertTrue(os.path.isfile(bench_tab._last_result["csv_path"]))
            bench_tab.shutdown()

    def test_auto_boost_defaults_and_generator_source_switching(self):
        app = _get_app()
        from ui.main import parse_args
        from ui.src.controls import ControlPanel
        from ui.src.main_window import MainWindow

        # Default ON out of the box (for both single-face unseen visitors and multi-face), overridable to OFF
        ctrl_single = ControlPanel(initial_max_faces=1)
        self.assertTrue(ctrl_single.auto_boost_cb.isChecked())
        ctrl_off = ControlPanel(initial_max_faces=1, initial_auto_boost=False)
        self.assertFalse(ctrl_off.auto_boost_cb.isChecked())
        ctrl_off.max_faces_spin.setValue(2)
        self.assertFalse(ctrl_off.auto_boost_cb.isChecked())

        ctrl_multi = ControlPanel(initial_max_faces=3)
        self.assertTrue(ctrl_multi.auto_boost_cb.isChecked())

        args = parse_args(["--mock", "--max-faces", "2", "--no-auto-boost"])
        self.assertFalse(args.auto_boost)

        win = MainWindow(mock=True, no_vcam=True, max_faces=2)
        self.assertTrue(win._auto_boost)
        self.assertTrue(win._controls.auto_boost_cb.isChecked())
        win._controls.auto_boost_cb.setChecked(False)
        self.assertFalse(win._auto_boost)

        # Verify source switcher cleanly selects generator.onnx without crash
        gen_path = os.path.join(_REPO_ROOT, "ml_core", "output", "p3_onnx_test", "generator.onnx")
        win._controls.set_cloak_source(gen_path, emit=True)
        self.assertEqual(win._generator_path, gen_path)

        # Verify Strength slider updates worker strength and amplified panel contrast
        win._controls.strength_slider.set_value(0.0)
        app.processEvents()
        self.assertAlmostEqual(win._pipeline_worker._strength, 0.0, places=2)
        win._controls.strength_slider.set_value(1.75)
        app.processEvents()
        self.assertAlmostEqual(win._pipeline_worker._strength, 1.75, places=2)
        win.close()


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
