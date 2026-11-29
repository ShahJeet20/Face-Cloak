"""ui/src/main_window.py

Main QMainWindow for the FaceCloak dashboard.
"""

from __future__ import annotations

from pathlib import Path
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

from .benchmark_tab import BenchmarkTab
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
        max_faces: int = 1,
        adaptive_blend: bool = True,
        async_capture: bool = True,
        auto_boost: Optional[bool] = None,
        generator_path: Optional[str] = None,
    ):
        super().__init__()
        self._mock = mock
        self._no_vcam = no_vcam
        self._mode = mode if mode in ("bbox", "mesh") else "mesh"
        self._anti_flicker = bool(anti_flicker)
        self._max_faces = max(1, min(4, int(max_faces)))
        self._adaptive_blend = bool(adaptive_blend)
        self._async_capture = bool(async_capture)
        self._auto_boost = bool(auto_boost) if auto_boost is not None else True
        self._perturbation_path = perturbation_path
        self._generator_path = generator_path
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

        active_source = generator_path or perturbation_path
        pert_label = (
            "Mock (synthetic)"
            if mock
            else (perturbation_source or (Path(active_source).name if active_source else None) or "Dummy / Auto")
        )
        self._controls = ControlPanel(
            initial_mode=self._mode,
            initial_anti_flicker=self._anti_flicker,
            perturbation_label=pert_label,
            initial_max_faces=self._max_faces,
            initial_adaptive_blend=self._adaptive_blend,
            initial_async_capture=self._async_capture,
            initial_auto_boost=auto_boost,
            initial_source_path=active_source,
        )
        live_layout.addWidget(self._controls)

        self._tabs.addTab(live_tab, "🎥  Live Video Cloak")

        # Tab 2: Photo Upload Cloaker
        self._upload_tab = UploadCloakerTab(mock=mock, perturbation_path=perturbation_path)
        self._tabs.addTab(self._upload_tab, "📷  Photo Upload Cloaker")

        # Tab 3: Platform Stress-Test & Evaluation Report
        self._benchmark_tab = BenchmarkTab(
            mock=mock,
            perturbation_path=perturbation_path,
            upload_tab=self._upload_tab,
        )
        self._tabs.addTab(self._benchmark_tab, "📊  Stress-Test & Report")

        root_layout.addWidget(self._tabs)

        # ------------------------------------------------------------------
        # Status bar
        # ------------------------------------------------------------------
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status_label = QLabel("Ready")
        self._status.addWidget(self._status_label)

        self._rec_badge = QLabel("  ● REC  ")
        self._rec_badge.setStyleSheet("color: #ff1744; font-weight: bold;")
        self._rec_badge.setVisible(False)
        self._status.addPermanentWidget(self._rec_badge)

        self._mock_badge = QLabel("")
        self._status.addPermanentWidget(self._mock_badge)
        self._refresh_backend_badge()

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
            max_faces=self._max_faces,
            adaptive_blend=self._adaptive_blend,
            async_capture=self._async_capture,
            auto_boost=self._auto_boost,
            generator_path=self._generator_path,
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
        self._controls.max_faces_changed.connect(self._on_max_faces_changed)
        self._controls.adaptive_blend_changed.connect(self._on_adaptive_blend_changed)
        self._controls.async_capture_changed.connect(self._on_async_capture_changed)
        self._controls.auto_boost_changed.connect(self._on_auto_boost_changed)
        self._controls.cloak_source_changed.connect(self._on_cloak_source_changed)
        self._upload_tab.status_message.connect(self._update_status)
        self._benchmark_tab.status_message.connect(self._update_status)

        # ------------------------------------------------------------------
        # Keyboard shortcuts
        # ------------------------------------------------------------------
        rec_shortcut = QShortcut(QKeySequence("R"), self)
        rec_shortcut.activated.connect(self._toggle_recording)

        cloak_shortcut = QShortcut(QKeySequence("Space"), self)
        cloak_shortcut.activated.connect(self._controls.cloak_btn._on_click)

        fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        fullscreen_shortcut.activated.connect(self.toggle_fullscreen)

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

        # Submit to scorer (throttled internally) with per-face track regions
        track_ids = metrics.get("face_track_ids", ())
        bboxes = metrics.get("face_bboxes", ())
        face_regions = list(zip(track_ids, bboxes)) if (track_ids and bboxes) else None
        self._scorer_worker.submit_frame(
            raw, cloaked, self._cloak_enabled, face_regions=face_regions
        )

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
        if self._auto_boost:
            per_face = data.get("per_face_similarities")
            if per_face:
                self._pipeline_worker.report_face_similarities(per_face)

    def _on_cloak_toggled(self, enabled: bool) -> None:
        self._cloak_enabled = enabled
        self._pipeline_worker.set_enabled(enabled)
        self._scorer_worker.reset_mock_timer()
        self._update_status(f"Cloak {'ENABLED' if enabled else 'DISABLED'}")

    def _on_mode_changed(self, mode: str) -> None:
        self._mode = mode
        self._pipeline_worker.set_mode(mode)
        self._refresh_backend_badge()
        self._update_status(f"Tracking mode switched to {mode.upper()}")

    def _on_anti_flicker_changed(self, enabled: bool) -> None:
        self._anti_flicker = enabled
        self._pipeline_worker.set_anti_flicker(enabled)
        self._update_status(f"Anti-flicker {'ON' if enabled else 'OFF'}")

    def _on_max_faces_changed(self, max_faces: int) -> None:
        self._max_faces = max(1, min(4, int(max_faces)))
        self._pipeline_worker.set_max_faces(self._max_faces)
        self._refresh_backend_badge()
        self._update_status(f"Max faces set to {self._max_faces}")

    def _on_adaptive_blend_changed(self, enabled: bool) -> None:
        self._adaptive_blend = bool(enabled)
        self._pipeline_worker.set_adaptive_blend(self._adaptive_blend)
        self._refresh_backend_badge()
        self._update_status(f"Adaptive blend {'ON' if enabled else 'OFF'}")

    def _on_async_capture_changed(self, enabled: bool) -> None:
        self._async_capture = bool(enabled)
        self._pipeline_worker.set_async_capture(self._async_capture)
        self._refresh_backend_badge()
        self._update_status(f"Async capture {'ON' if enabled else 'OFF'}")

    def _on_auto_boost_changed(self, enabled: bool) -> None:
        self._auto_boost = bool(enabled)
        self._pipeline_worker.set_auto_boost(self._auto_boost)
        self._refresh_backend_badge()
        self._update_status(f"Auto-boost unseen faces {'ON' if enabled else 'OFF'}")

    def _on_cloak_source_changed(self, path: str) -> None:
        self._pipeline_worker.set_cloak_source(path)
        if path.lower().endswith((".onnx", ".pt")):
            self._generator_path = path
        else:
            self._generator_path = None
            self._perturbation_path = path
            self._upload_tab.set_perturbation_path(path)
            self._benchmark_tab.set_perturbation_path(path)
        self._refresh_backend_badge()
        self._update_status(f"Cloak source switched to {Path(path).name}")

    def _refresh_backend_badge(self) -> None:
        if self._mock:
            self._mock_badge.setText("  [Mock Mode]  ")
            self._mock_badge.setStyleSheet("color: #ffea00; font-weight: bold;")
            return

        parts = [self._mode.capitalize()]
        if self._adaptive_blend:
            parts.append("Adaptive")
        if self._async_capture:
            parts.append("Async")
        if self._max_faces > 1:
            parts.append(f"{self._max_faces}xFaces")
        if self._auto_boost:
            parts.append("Auto-Boost")

        if self._generator_path:
            ext = Path(self._generator_path).suffix.lower()
            src_tag = "ONNX Generator" if ext == ".onnx" else "PyTorch Generator"
            badge = f"{' + '.join(parts)} | {src_tag}"
        else:
            badge = " + ".join(parts)

        self._mock_badge.setText(f"  [{badge}]  ")
        self._mock_badge.setStyleSheet("color: #00e676; font-weight: bold;")

    def toggle_fullscreen(self) -> None:
        """Toggle presentation fullscreen mode (F11)."""
        if self.isFullScreen():
            self.showNormal()
            self._update_status("Exited fullscreen mode")
        else:
            self.showFullScreen()
            self._update_status("Presentation fullscreen mode (press F11 to exit)")

    def _toggle_recording(self) -> None:
        recording = self._recorder.toggle()
        self._rec_badge.setVisible(recording)
        self._update_status(
            f"● REC → ui/recordings/demo_backup.mp4"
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
        self._benchmark_tab.shutdown()
        self._pipeline_worker.stop()
        self._scorer_worker.stop()
        event.accept()
