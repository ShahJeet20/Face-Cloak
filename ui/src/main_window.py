"""ui/src/main_window.py

Main QMainWindow for the FaceCloak dashboard.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .controls import ControlPanel
from .upload_tab import UploadCloakerTab
from .video_panels import VideoPanelStrip
from .worker import PipelineWorker, RecordingController, ScorerWorker

# ---------------------------------------------------------------------------
# Dark palette stylesheet
# ---------------------------------------------------------------------------

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1a1a1a;
    color: #f0f0f0;
    font-family: "Segoe UI", "Inter", sans-serif;
}
QTabWidget::pane {
    background-color: #121212;
    border: none;
}
QTabBar::tab {
    background-color: #2a2a2a;
    color: #9e9e9e;
    padding: 8px 20px;
    border: none;
    font-size: 12px;
}
QTabBar::tab:selected {
    background-color: #1a1a1a;
    color: #00e676;
    border-bottom: 2px solid #00e676;
}
QTabBar::tab:hover {
    background-color: #303030;
    color: #f0f0f0;
}
QStatusBar {
    background-color: #111111;
    color: #616161;
    font-size: 11px;
}
QScrollBar:vertical {
    background-color: #1a1a1a;
    width: 6px;
}
QScrollBar::handle:vertical {
    background-color: #3a3a3a;
    border-radius: 3px;
}
"""


# ---------------------------------------------------------------------------
# MainWindow
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """FaceCloak — Adversarial Cloaking Dashboard (Live Video + Photo Upload)."""

    def __init__(
        self,
        mock: bool = False,
        no_vcam: bool = False,
        perturbation_path: Optional[str] = None,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: float = 30.0,
        strength: float = 1.0,
        scorer_throttle: int = 8,
        mode: str = "mesh",
        anti_flicker: bool = True,
        perturbation_source: Optional[str] = None,
    ):
        super().__init__()
        self._mock = mock
        self._no_vcam = no_vcam
        self._mode = mode if mode in ("bbox", "mesh") else "mesh"
        self._anti_flicker = bool(anti_flicker)
        self._perturbation_path = perturbation_path
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_cloaked: Optional[np.ndarray] = None
        self._last_metrics: dict = {}
        self._live_fps: float = 0.0
        self._cloak_enabled: bool = True

        self.setWindowTitle("FaceCloak — Adversarial Cloaking Demo")
        self.setMinimumSize(1100, 680)
        self.setStyleSheet(DARK_STYLESHEET)

        # ------------------------------------------------------------------
        # Central widget
        # ------------------------------------------------------------------
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Tab area (expands)
        self._tabs = QTabWidget()
        self._tabs.setTabPosition(QTabWidget.North)

        # Tab 1: Live Video Cloak (3-panel strip + right sidebar)
        live_tab = QWidget()
        live_layout = QHBoxLayout(live_tab)
        live_layout.setContentsMargins(0, 0, 0, 0)
        live_layout.setSpacing(0)

        self._video_strip = VideoPanelStrip()
        live_layout.addWidget(self._video_strip, 1)

        pert_label = (
            "Mock (synthetic)"
            if mock
            else (perturbation_source or perturbation_path or "Dummy / Auto")
        )
        self._controls = ControlPanel(
            initial_mode=self._mode,
            initial_anti_flicker=self._anti_flicker,
            perturbation_label=pert_label,
        )
        live_layout.addWidget(self._controls)

        self._tabs.addTab(live_tab, "🎥  Live Video Cloak")

        # Tab 2: Photo Upload Cloaker
        self._upload_tab = UploadCloakerTab(mock=mock, perturbation_path=perturbation_path)
        self._tabs.addTab(self._upload_tab, "📷  Photo Upload Cloaker")

        root_layout.addWidget(self._tabs)

        # ------------------------------------------------------------------
        # Status bar
        # ------------------------------------------------------------------
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status_label = QLabel("Ready")
        self._status.addWidget(self._status_label)

        self._mock_badge = QLabel(
            "  [MOCK MODE]  " if mock else f"  [{pert_label}]  "
        )
        self._mock_badge.setStyleSheet(
            "color: #ffea00; font-weight: bold;"
            if mock
            else "color: #00e676; font-weight: bold;"
        )
        self._status.addPermanentWidget(self._mock_badge)

        # ------------------------------------------------------------------
        # Workers
        # ------------------------------------------------------------------
        self._pipeline_worker = PipelineWorker(
            mock=mock,
            no_vcam=no_vcam,
            perturbation_path=perturbation_path,
            camera_index=camera_index,
            width=width,
            height=height,
            target_fps=target_fps,
            strength=strength,
            mode=self._mode,
            anti_flicker=self._anti_flicker,
        )
        self._scorer_worker = ScorerWorker(
            mock=mock,
            throttle_frames=scorer_throttle,
        )
        self._recorder = RecordingController()

        # ------------------------------------------------------------------
        # Signal wiring
        # ------------------------------------------------------------------
        self._pipeline_worker.frame_ready.connect(self._on_frame)
        self._pipeline_worker.fps_updated.connect(self._on_fps)
        self._scorer_worker.score_ready.connect(self._on_score)

        self._controls.cloak_toggled.connect(self._on_cloak_toggled)
        self._controls.strength_changed.connect(self._pipeline_worker.set_strength)
        self._controls.mode_changed.connect(self._on_mode_changed)
        self._controls.anti_flicker_changed.connect(self._on_anti_flicker_changed)
        self._upload_tab.status_message.connect(self._update_status)

        # ------------------------------------------------------------------
        # Keyboard shortcuts
        # ------------------------------------------------------------------
        rec_shortcut = QShortcut(QKeySequence("R"), self)
        rec_shortcut.activated.connect(self._toggle_recording)

        cloak_shortcut = QShortcut(QKeySequence("Space"), self)
        cloak_shortcut.activated.connect(self._controls.cloak_btn._on_click)

        # ------------------------------------------------------------------
        # Start workers
        # ------------------------------------------------------------------
        self._scorer_worker.start()
        self._pipeline_worker.start()

        self._update_status("Pipeline running" + (" (mock)" if mock else ""))

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_frame(
        self,
        raw: np.ndarray,
        amp,
        cloaked: np.ndarray,
        metrics: dict,
    ) -> None:
        """Called on every processed frame from PipelineWorker."""
        self._latest_raw = raw
        self._latest_cloaked = cloaked
        self._last_metrics = metrics

        self._video_strip.update_frames(raw, amp, cloaked)

        # Submit to scorer (throttled internally)
        self._scorer_worker.submit_frame(raw, cloaked, self._cloak_enabled)

        # Recording
        if self._recorder.recording:
            self._recorder.write_frame(raw, amp, cloaked)

    def _on_fps(self, fps: float) -> None:
        self._live_fps = fps
        self._controls.update_telemetry(
            fps=fps,
            metrics=self._last_metrics,
            vcam_active=(not self._no_vcam),
        )
        self._update_status(f"FPS: {fps:.1f}  |  {'MOCK' if self._mock else 'LIVE'}")

    def _on_score(self, data: dict) -> None:
        self._controls.update_scores(data)
        self._video_strip.update_similarity(data.get("cosine_similarity", 0.5))

    def _on_cloak_toggled(self, enabled: bool) -> None:
        self._cloak_enabled = enabled
        self._pipeline_worker.set_enabled(enabled)
        self._scorer_worker.reset_mock_timer()
        self._update_status(f"Cloak {'ENABLED' if enabled else 'DISABLED'}")

    def _on_mode_changed(self, mode: str) -> None:
        self._mode = mode
        self._pipeline_worker.set_mode(mode)
        self._update_status(f"Tracking mode switched to {mode.upper()}")

    def _on_anti_flicker_changed(self, enabled: bool) -> None:
        self._anti_flicker = enabled
        self._pipeline_worker.set_anti_flicker(enabled)
        self._update_status(f"Anti-flicker {'ON' if enabled else 'OFF'}")

    def _toggle_recording(self) -> None:
        recording = self._recorder.toggle()
        self._update_status(
            f"⏺ Recording → ui/recordings/demo_backup.mp4"
            if recording else "⏹ Recording stopped"
        )

    def _update_status(self, msg: str) -> None:
        self._status_label.setText(msg)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        """Clean shutdown: stop workers, release recorder."""
        self._recorder.release()
        self._upload_tab.shutdown()
        self._pipeline_worker.stop()
        self._scorer_worker.stop()
        event.accept()
