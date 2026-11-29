"""ui/src/controls.py

Right-sidebar control widgets for the FaceCloak dashboard:
  - CloakToggleButton   : prominent green/red ON/OFF toggle
  - StrengthSlider      : 0.00–2.00 strength dial with live label
  - ProtectionScoreCard : large color-coded score display
  - PerceptualQualityCard : SSIM readout
  - TelemetryStrip      : FPS + timing breakdown + VCam status
  - ControlPanel        : composes everything into a 280px sidebar
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Shared style helpers
# ---------------------------------------------------------------------------

_LABEL_STYLE = "color: #9e9e9e; font-size: 11px; letter-spacing: 0.5px;"
_VALUE_STYLE = "color: #f0f0f0; font-size: 14px; font-weight: bold;"
_CARD_BG = "background-color: #2a2a2a; border-radius: 8px; padding: 6px;"


def _make_separator() -> QFrame:
    sep = QFrame()
    sep.setFrameShape(QFrame.HLine)
    sep.setStyleSheet("background-color: #3a3a3a; border: none; min-height: 1px; max-height: 1px;")
    return sep


# ---------------------------------------------------------------------------
# CloakToggleButton
# ---------------------------------------------------------------------------

class CloakToggleButton(QPushButton):
    """Large, colour-coded Cloak ON / OFF toggle.

    Signals
    -------
    toggled_cloak(bool)   True = enabled
    """

    toggled_cloak = Signal(bool)

    _STYLE_ON = (
        "QPushButton {"
        "  background-color: #00c853;"
        "  color: #000000;"
        "  border: none;"
        "  border-radius: 10px;"
        "  font-size: 15px;"
        "  font-weight: bold;"
        "  padding: 12px;"
        "}"
        "QPushButton:hover { background-color: #00e676; }"
        "QPushButton:pressed { background-color: #00b248; }"
    )
    _STYLE_OFF = (
        "QPushButton {"
        "  background-color: #d50000;"
        "  color: #ffffff;"
        "  border: none;"
        "  border-radius: 10px;"
        "  font-size: 15px;"
        "  font-weight: bold;"
        "  padding: 12px;"
        "}"
        "QPushButton:hover { background-color: #ff1744; }"
        "QPushButton:pressed { background-color: #b71c1c; }"
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._enabled = True
        self._refresh()
        self.clicked.connect(self._on_click)
        self.setMinimumHeight(52)

    def _refresh(self) -> None:
        if self._enabled:
            self.setText("🛡  CLOAK ON")
            self.setStyleSheet(self._STYLE_ON)
        else:
            self.setText("✗  CLOAK OFF")
            self.setStyleSheet(self._STYLE_OFF)

    def _on_click(self) -> None:
        self._enabled = not self._enabled
        self._refresh()
        self.toggled_cloak.emit(self._enabled)

    def set_state(self, enabled: bool) -> None:
        """Programmatically set state without emitting signal."""
        self._enabled = enabled
        self._refresh()

    @property
    def is_enabled(self) -> bool:
        return self._enabled


# ---------------------------------------------------------------------------
# StrengthSlider
# ---------------------------------------------------------------------------

class StrengthSlider(QWidget):
    """0.00 – 2.00 strength slider (step 0.05).

    Signals
    -------
    strength_changed(float)
    """

    strength_changed = Signal(float)

    _SLIDER_STYLE = (
        "QSlider::groove:horizontal {"
        "  height: 6px;"
        "  background: #3a3a3a;"
        "  border-radius: 3px;"
        "}"
        "QSlider::handle:horizontal {"
        "  background: #00e676;"
        "  border: none;"
        "  width: 16px;"
        "  height: 16px;"
        "  margin: -5px 0;"
        "  border-radius: 8px;"
        "}"
        "QSlider::sub-page:horizontal {"
        "  background: #00c853;"
        "  border-radius: 3px;"
        "}"
    )

    def __init__(self, default: float = 1.0, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        header = QHBoxLayout()
        lbl = QLabel("Strength")
        lbl.setStyleSheet(_LABEL_STYLE)
        self._value_label = QLabel(f"{default:.2f}")
        self._value_label.setStyleSheet("color: #00e676; font-size: 13px; font-weight: bold;")
        header.addWidget(lbl)
        header.addStretch()
        header.addWidget(self._value_label)
        layout.addLayout(header)

        self._slider = QSlider(Qt.Horizontal)
        self._slider.setRange(0, 40)   # 0 → 2.00 in steps of 0.05
        self._slider.setSingleStep(1)
        self._slider.setValue(int(default / 0.05))
        self._slider.setStyleSheet(self._SLIDER_STYLE)
        self._slider.valueChanged.connect(self._on_change)
        layout.addWidget(self._slider)

        range_row = QHBoxLayout()
        for txt in ("0.00", "1.00", "2.00"):
            lbl2 = QLabel(txt)
            lbl2.setStyleSheet("color: #616161; font-size: 10px;")
            if txt == "0.00":
                lbl2.setAlignment(Qt.AlignLeft)
            elif txt == "1.00":
                lbl2.setAlignment(Qt.AlignCenter)
            else:
                lbl2.setAlignment(Qt.AlignRight)
            range_row.addWidget(lbl2)
        layout.addLayout(range_row)

    def _on_change(self, raw: int) -> None:
        val = round(raw * 0.05, 2)
        self._value_label.setText(f"{val:.2f}")
        self.strength_changed.emit(val)

    def value(self) -> float:
        return round(self._slider.value() * 0.05, 2)

    def set_value(self, v: float) -> None:
        self._slider.setValue(int(round(v / 0.05)))


# ---------------------------------------------------------------------------
# ProtectionScoreCard
# ---------------------------------------------------------------------------

class ProtectionScoreCard(QWidget):
    """Large number card showing protection score 0–100 with color coding."""

    _RED   = "#c62828"
    _AMBER = "#e65100"
    _GREEN = "#1b5e20"

    _RED_FG   = "#ef9a9a"
    _AMBER_FG = "#ffcc02"
    _GREEN_FG = "#b9f6ca"

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self._title = QLabel("Protection Score")
        self._title.setStyleSheet(_LABEL_STYLE)
        self._title.setAlignment(Qt.AlignCenter)

        self._score_label = QLabel("—")
        font = QFont()
        font.setPointSize(36)
        font.setBold(True)
        self._score_label.setFont(font)
        self._score_label.setAlignment(Qt.AlignCenter)
        self._score_label.setStyleSheet("color: #f0f0f0;")

        self._pct_label = QLabel("")
        self._pct_label.setAlignment(Qt.AlignCenter)
        self._pct_label.setStyleSheet("color: #757575; font-size: 11px;")

        layout.addWidget(self._title)
        layout.addWidget(self._score_label)
        layout.addWidget(self._pct_label)

        self._update_style(50.0)
        self.setMinimumHeight(110)

    def update_score(self, score: float, is_protected: bool) -> None:
        self._score_label.setText(f"{score:.0f}%")
        self._pct_label.setText("PROTECTED" if is_protected else "EXPOSED")
        self._update_style(score)

    def _update_style(self, score: float) -> None:
        if score >= 80:
            bg, fg = self._GREEN, self._GREEN_FG
            self._pct_label.setStyleSheet(f"color: {fg}; font-size: 11px; font-weight: bold;")
        elif score >= 50:
            bg, fg = self._AMBER, self._AMBER_FG
            self._pct_label.setStyleSheet(f"color: {fg}; font-size: 11px; font-weight: bold;")
        else:
            bg, fg = self._RED, self._RED_FG
            self._pct_label.setStyleSheet(f"color: {fg}; font-size: 11px; font-weight: bold;")
        self.setStyleSheet(
            f"ProtectionScoreCard {{ background-color: {bg}; border-radius: 10px; }}"
        )
        self._score_label.setStyleSheet(f"color: {fg};")


# ---------------------------------------------------------------------------
# PerceptualQualityCard
# ---------------------------------------------------------------------------

class PerceptualQualityCard(QWidget):
    """SSIM readout (LPIPS hook ready)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(f"PerceptualQualityCard {{ {_CARD_BG} }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        title = QLabel("Perceptual Quality")
        title.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(title)

        row = QHBoxLayout()
        for attr, label_text in [("_ssim_val", "SSIM")]:
            col = QVBoxLayout()
            lbl = QLabel(label_text)
            lbl.setStyleSheet(_LABEL_STYLE)
            val = QLabel("—")
            val.setStyleSheet(_VALUE_STYLE)
            col.addWidget(lbl)
            col.addWidget(val)
            setattr(self, attr, val)
            row.addLayout(col)

        layout.addLayout(row)

    def update_metrics(self, ssim: float) -> None:
        self._ssim_val.setText(f"{ssim:.4f}")


# ---------------------------------------------------------------------------
# TelemetryStrip
# ---------------------------------------------------------------------------

class TelemetryStrip(QWidget):
    """FPS + ms breakdown + VCam status dot."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(f"TelemetryStrip {{ {_CARD_BG} }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        title = QLabel("Telemetry")
        title.setStyleSheet(_LABEL_STYLE)
        layout.addWidget(title)

        self._fields: dict[str, QLabel] = {}
        grid = QHBoxLayout()

        for key, label_text in [("fps", "FPS"), ("det", "det"), ("app", "app"), ("total", "total")]:
            col = QVBoxLayout()
            lbl = QLabel(label_text)
            lbl.setStyleSheet(_LABEL_STYLE)
            val = QLabel("—")
            val.setStyleSheet(_VALUE_STYLE)
            lbl.setAlignment(Qt.AlignCenter)
            val.setAlignment(Qt.AlignCenter)
            col.addWidget(lbl)
            col.addWidget(val)
            self._fields[key] = val
            grid.addLayout(col)

        layout.addLayout(grid)

        # VCam + Active Faces status row
        vcam_row = QHBoxLayout()
        self._vcam_dot = QLabel("●")
        self._vcam_dot.setStyleSheet("color: #616161; font-size: 14px;")
        vcam_lbl = QLabel("VCam")
        vcam_lbl.setStyleSheet(_LABEL_STYLE)
        vcam_row.addWidget(self._vcam_dot)
        vcam_row.addWidget(vcam_lbl)
        vcam_row.addStretch()
        self._faces_label = QLabel("Faces: 0")
        self._faces_label.setStyleSheet("color: #d0d0d0; font-size: 11px; font-weight: bold;")
        vcam_row.addWidget(self._faces_label)
        layout.addLayout(vcam_row)

    def update_telemetry(
        self,
        fps: float = 0.0,
        det_ms: float = 0.0,
        app_ms: float = 0.0,
        total_ms: float = 0.0,
        vcam_active: bool = False,
        face_count: int = 0,
    ) -> None:
        self._fields["fps"].setText(f"{fps:.1f}")
        self._fields["det"].setText(f"{det_ms:.1f}ms")
        self._fields["app"].setText(f"{app_ms:.1f}ms")
        self._fields["total"].setText(f"{total_ms:.1f}ms")
        color = "#00e676" if vcam_active else "#616161"
        self._vcam_dot.setStyleSheet(f"color: {color}; font-size: 14px;")
        self._faces_label.setText(f"Faces: {int(face_count)}")


def _discover_cloak_sources() -> list[tuple[str, str]]:
    """Find local perturbation (.npy) and generator (.onnx/.pt) profiles in ml_core/output."""
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = repo_root / "ml_core" / "output"
    found: list[tuple[str, str]] = []
    seen_resolved: set[str] = set()

    def _add(label: str, path: Path) -> None:
        key = str(path.resolve())
        if path.is_file() and key not in seen_resolved:
            seen_resolved.add(key)
            found.append((label, str(path)))

    if not output_dir.is_dir():
        return found

    # Prioritize primary one-click demo profiles at the top of the dropdown
    _add("perturbation.npy (Personalized)", output_dir / "my_cloak" / "perturbation.npy")
    _add(
        "generator.onnx (Real-Face Universal Generator)",
        output_dir / "p3_onnx_real" / "generator.onnx",
    )
    _add(
        "generator.onnx (Universal Neural Generator)",
        output_dir / "p3_onnx_test" / "generator.onnx",
    )

    for ext, tag in ((".npy", "PGD"), (".onnx", "Universal Generator"), (".pt", "PyTorch Generator")):
        for p in sorted(output_dir.rglob(f"*{ext}")):
            if p.name in ("perturbation.npy", "generator.onnx", "generator.pt"):
                kind = "Universal PGD" if (ext == ".npy" and "universal" in p.parent.name.lower()) else tag
                rel = f"{p.parent.name}/{p.name} ({kind})"
                _add(rel, p)
    return found


# ---------------------------------------------------------------------------
# ControlPanel
# ---------------------------------------------------------------------------

class ControlPanel(QWidget):
    """290px fixed-width right sidebar composing all controls."""

    # Re-emit from children for external wiring convenience
    cloak_toggled = Signal(bool)
    strength_changed = Signal(float)
    mode_changed = Signal(str)
    anti_flicker_changed = Signal(bool)
    max_faces_changed = Signal(int)
    adaptive_blend_changed = Signal(bool)
    async_capture_changed = Signal(bool)
    auto_boost_changed = Signal(bool)
    cloak_source_changed = Signal(str)

    def __init__(
        self,
        initial_mode: str = "mesh",
        initial_anti_flicker: bool = True,
        perturbation_label: str = "Mock / Synthetic",
        initial_max_faces: int = 1,
        initial_adaptive_blend: bool = True,
        initial_async_capture: bool = True,
        initial_auto_boost: bool | None = None,
        initial_source_path: str | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setFixedWidth(290)
        self.setStyleSheet("ControlPanel { background-color: #1e1e1e; }")
        self._auto_boost_user_override = initial_auto_boost is not None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header
        header = QLabel("FaceCloak")
        header.setStyleSheet("color: #00e676; font-size: 18px; font-weight: bold; letter-spacing: 1px;")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        layout.addWidget(_make_separator())

        # Cloak toggle
        self.cloak_btn = CloakToggleButton()
        self.cloak_btn.toggled_cloak.connect(self.cloak_toggled)
        layout.addWidget(self.cloak_btn)

        # Strength slider
        self.strength_slider = StrengthSlider(default=1.0)
        self.strength_slider.strength_changed.connect(self.strength_changed)
        layout.addWidget(self.strength_slider)

        # Phase 2 & 3: Tracking Mode (Mesh / BBox) + Max Faces
        mode_row = QHBoxLayout()
        mode_lbl = QLabel("Mode")
        mode_lbl.setStyleSheet(_LABEL_STYLE)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Mesh (Phase 2)", "mesh")
        self.mode_combo.addItem("BBox (Phase 1)", "bbox")
        idx = self.mode_combo.findData(initial_mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)
        combo_style = (
            "QComboBox { background-color: #2a2a2a; color: #f0f0f0; border: 1px solid #3a3a3a; "
            "border-radius: 5px; padding: 3px 6px; font-size: 11px; }"
            "QComboBox::drop-down { border: none; }"
        )
        self.mode_combo.setStyleSheet(combo_style)
        self.mode_combo.currentIndexChanged.connect(
            lambda _i: self.mode_changed.emit(str(self.mode_combo.currentData()))
        )
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self.mode_combo, 1)

        faces_lbl = QLabel("Faces")
        faces_lbl.setStyleSheet(_LABEL_STYLE)
        self.max_faces_spin = QSpinBox()
        self.max_faces_spin.setRange(1, 4)
        self.max_faces_spin.setValue(max(1, min(4, int(initial_max_faces))))
        self.max_faces_spin.setFixedWidth(48)
        self.max_faces_spin.setStyleSheet(
            "QSpinBox { background-color: #2a2a2a; color: #f0f0f0; border: 1px solid #3a3a3a; "
            "border-radius: 5px; padding: 2px 4px; font-size: 11px; }"
        )
        self.max_faces_spin.valueChanged.connect(self._on_max_faces_value_changed)
        mode_row.addWidget(faces_lbl)
        mode_row.addWidget(self.max_faces_spin)
        layout.addLayout(mode_row)

        # Phase 3 checkboxes: Anti-Flicker, Adaptive Blend, Threaded Capture, Auto-Boost
        self.anti_flicker_cb = QCheckBox("Anti-Flicker Stabilization")
        self.anti_flicker_cb.setChecked(bool(initial_anti_flicker))
        self.anti_flicker_cb.setStyleSheet("color: #d0d0d0; font-size: 11px;")
        self.anti_flicker_cb.toggled.connect(self.anti_flicker_changed)
        layout.addWidget(self.anti_flicker_cb)

        p3_cb_row = QHBoxLayout()
        self.adaptive_blend_cb = QCheckBox("Adaptive Blend")
        self.adaptive_blend_cb.setChecked(bool(initial_adaptive_blend))
        self.adaptive_blend_cb.setStyleSheet("color: #d0d0d0; font-size: 11px;")
        self.adaptive_blend_cb.toggled.connect(self.adaptive_blend_changed)

        self.async_capture_cb = QCheckBox("Async Capture")
        self.async_capture_cb.setChecked(bool(initial_async_capture))
        self.async_capture_cb.setStyleSheet("color: #d0d0d0; font-size: 11px;")
        self.async_capture_cb.toggled.connect(self.async_capture_changed)
        p3_cb_row.addWidget(self.adaptive_blend_cb)
        p3_cb_row.addWidget(self.async_capture_cb)
        layout.addLayout(p3_cb_row)

        resolved_auto_boost = (
            bool(initial_auto_boost)
            if initial_auto_boost is not None
            else True
        )
        self.auto_boost_cb = QCheckBox("Auto-Boost Unseen Faces (≤1.50)")
        self.auto_boost_cb.setChecked(resolved_auto_boost)
        self.auto_boost_cb.setStyleSheet("color: #d0d0d0; font-size: 11px;")
        self.auto_boost_cb.toggled.connect(self._on_auto_boost_toggled)
        layout.addWidget(self.auto_boost_cb)

        # Cloak Source / Profile selector
        src_row = QHBoxLayout()
        src_lbl = QLabel("Source")
        src_lbl.setStyleSheet(_LABEL_STYLE)
        self.cloak_source_combo = QComboBox()
        self.cloak_source_combo.setStyleSheet(combo_style)
        for label_text, path_str in _discover_cloak_sources():
            self.cloak_source_combo.addItem(label_text, path_str)
        if initial_source_path:
            existing_idx = self._find_source_index(str(initial_source_path))
            if existing_idx < 0:
                self.cloak_source_combo.insertItem(
                    0, Path(initial_source_path).name, str(initial_source_path)
                )
                self.cloak_source_combo.setCurrentIndex(0)
            else:
                self.cloak_source_combo.setCurrentIndex(existing_idx)
        elif self.cloak_source_combo.count() == 0:
            self.cloak_source_combo.addItem("Synthetic / Mock", "")

        self.cloak_source_combo.currentIndexChanged.connect(self._on_source_combo_changed)

        self.browse_source_btn = QPushButton("...")
        self.browse_source_btn.setFixedWidth(28)
        self.browse_source_btn.setToolTip("Browse perturbation.npy or generator.onnx/.pt")
        self.browse_source_btn.setStyleSheet(
            "QPushButton { background-color: #2a2a2a; color: #f0f0f0; border: 1px solid #3a3a3a; "
            "border-radius: 5px; padding: 3px; font-size: 11px; }"
            "QPushButton:hover { border-color: #00e676; }"
        )
        self.browse_source_btn.clicked.connect(self._on_browse_source_clicked)
        src_row.addWidget(src_lbl)
        src_row.addWidget(self.cloak_source_combo, 1)
        src_row.addWidget(self.browse_source_btn)
        layout.addLayout(src_row)

        self.pert_status_label = QLabel(f"Cloak: {perturbation_label}")
        self.pert_status_label.setStyleSheet("color: #9e9e9e; font-size: 10px;")
        self.pert_status_label.setWordWrap(True)
        layout.addWidget(self.pert_status_label)

        layout.addWidget(_make_separator())

        # Protection score card
        self.score_card = ProtectionScoreCard()
        layout.addWidget(self.score_card)

        layout.addWidget(_make_separator())

        # Perceptual quality
        self.quality_card = PerceptualQualityCard()
        layout.addWidget(self.quality_card)

        layout.addWidget(_make_separator())

        # Telemetry
        self.telemetry = TelemetryStrip()
        layout.addWidget(self.telemetry)

        # Shortcuts hint
        hint = QLabel("Space — Toggle  |  R — Rec  |  F11 — Fullscreen")
        hint.setStyleSheet("color: #555555; font-size: 10px;")
        hint.setAlignment(Qt.AlignCenter)
        layout.addWidget(hint)

        layout.addStretch()

    def _on_max_faces_value_changed(self, value: int) -> None:
        self.max_faces_changed.emit(value)
        if value > 1 and not self._auto_boost_user_override and not self.auto_boost_cb.isChecked():
            self.auto_boost_cb.setChecked(True)

    def _on_auto_boost_toggled(self, checked: bool) -> None:
        if self.sender() is self.auto_boost_cb and self.auto_boost_cb.isVisible():
            self._auto_boost_user_override = True
        self.auto_boost_changed.emit(checked)

    def _find_source_index(self, path: str) -> int:
        idx = self.cloak_source_combo.findData(path)
        if idx >= 0:
            return idx
        try:
            target_res = str(Path(path).resolve())
            for i in range(self.cloak_source_combo.count()):
                item_data = str(self.cloak_source_combo.itemData(i) or "")
                if item_data and str(Path(item_data).resolve()) == target_res:
                    return i
        except Exception:
            pass
        return -1

    def _on_source_combo_changed(self, _idx: int) -> None:
        data = str(self.cloak_source_combo.currentData() or "")
        if data:
            self.pert_status_label.setText(f"Cloak: {Path(data).name}")
            self.cloak_source_changed.emit(data)

    def _on_browse_source_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Cloak Profile (.npy, .onnx, .pt)",
            "",
            "Cloak Profiles (*.npy *.onnx *.pt)",
        )
        if path:
            self.set_cloak_source(path, emit=True)

    def set_cloak_source(self, path: str, emit: bool = False) -> None:
        """Select or insert a perturbation/generator profile path cleanly."""
        idx = self._find_source_index(path)
        self.cloak_source_combo.blockSignals(True)
        if idx < 0:
            self.cloak_source_combo.insertItem(0, f"{Path(path).parent.name}/{Path(path).name}", path)
            self.cloak_source_combo.setCurrentIndex(0)
        else:
            self.cloak_source_combo.setCurrentIndex(idx)
        self.cloak_source_combo.blockSignals(False)
        self.pert_status_label.setText(f"Cloak: {Path(path).name}")
        if emit:
            self.cloak_source_changed.emit(path)

    # ------------------------------------------------------------------
    # Convenience update methods
    # ------------------------------------------------------------------

    def update_scores(self, data: dict) -> None:
        self.score_card.update_score(
            data.get("protection_score", 0.0),
            data.get("is_protected", False),
        )
        self.quality_card.update_metrics(data.get("ssim", 1.0))

    def update_telemetry(self, fps: float, metrics: dict, vcam_active: bool = False) -> None:
        self.telemetry.update_telemetry(
            fps=fps,
            det_ms=metrics.get("det_ms", 0.0),
            app_ms=metrics.get("app_ms", 0.0),
            total_ms=metrics.get("total_ms", 0.0),
            vcam_active=vcam_active,
            face_count=metrics.get("face_count", 0),
        )
