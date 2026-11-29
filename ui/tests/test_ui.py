"""ui/tests/test_ui.py

Headless unit tests for the FaceCloak UI (Person 4).

All tests run without a physical display by setting
QT_QPA_PLATFORM=offscreen before importing Qt.
"""

from __future__ import annotations

import os
import sys
import math
import types
import threading
import tempfile
import unittest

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


# ===========================================================================
# TestProtectionScoreCard — colour thresholds
# ===========================================================================

class TestProtectionScoreCard(unittest.TestCase):
    """ProtectionScoreCard must render the right colour band per score."""

    def setUp(self):
        _get_app()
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
        _get_app()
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
        _get_app()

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

        triggered = lock.wait(timeout=5.0)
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
        _get_app()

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

        # Give the worker time to process
        import time
        time.sleep(0.5)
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

        import time
        time.sleep(0.3)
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

        import time
        time.sleep(0.5)
        worker.stop()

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
        _get_app()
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
        _get_app()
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
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
