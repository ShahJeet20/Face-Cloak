"""ui/src/video_panels.py

3-panel video display widgets for the FaceCloak dashboard:
  - VideoLabel        : single BGR-frame display label
  - SimilarityBadge   : cosine similarity readout with threshold bar
  - VideoPanelStrip   : Raw | Perturbation | Cloaked side-by-side layout
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MATCH_THRESHOLD = 0.60   # cosine similarity threshold for "matched"
_PANEL_TITLES = ["Raw Feed", "Amplified Perturbation", "Cloaked Output"]
_PANEL_BG = "#0d0d0d"


# ---------------------------------------------------------------------------
# VideoLabel
# ---------------------------------------------------------------------------

class VideoLabel(QLabel):
    """Displays a single BGR numpy frame scaled to fit, maintaining aspect ratio."""

    def __init__(self, title: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self._title = title
        self.setStyleSheet(f"background-color: {_PANEL_BG}; border-radius: 6px;")
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(220, 165)
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        self.setText(f"<span style='color:#424242;font-size:12px;'>{self._title}<br>No Signal</span>")

    def update_frame(self, frame: Optional[np.ndarray]) -> None:
        if frame is None or frame.size == 0:
            self._show_placeholder()
            return
        h, w = frame.shape[:2]
        # Convert BGR → RGB
        rgb = frame[..., ::-1].copy()
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        # Scale to label size, keeping aspect ratio
        label_size = self.size()
        scaled = pixmap.scaled(label_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled)
        self.setText("")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # No stored pixmap means nothing to rescale
        if self.pixmap() and not self.pixmap().isNull():
            scaled = self.pixmap().scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled)


# ---------------------------------------------------------------------------
# PanelWidget  (title + VideoLabel in a vertical card)
# ---------------------------------------------------------------------------

class PanelWidget(QWidget):
    """A titled video panel card."""

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(
            "PanelWidget {"
            "  background-color: #1a1a1a;"
            "  border-radius: 8px;"
            "}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self._title_label = QLabel(title)
        self._title_label.setStyleSheet(
            "color: #9e9e9e; font-size: 11px; font-weight: bold; letter-spacing: 0.5px;"
        )
        self._title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._title_label)

        self.video = VideoLabel(title)
        layout.addWidget(self.video)

    def update_frame(self, frame: Optional[np.ndarray]) -> None:
        self.video.update_frame(frame)


# ---------------------------------------------------------------------------
# SimilarityBadge
# ---------------------------------------------------------------------------

class SimilarityBadge(QWidget):
    """Cosine similarity value display with a threshold indicator bar."""

    _PROTECTED_COLOR   = "#00e676"   # green — below threshold
    _MATCHED_COLOR     = "#ff1744"   # red — above threshold
    _THRESHOLD_COLOR   = "#ffea00"   # yellow threshold line

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet("background-color: #1a1a1a; border-radius: 8px;")
        self.setFixedHeight(90)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(2)

        header = QHBoxLayout()
        title = QLabel("Cosine Similarity")
        title.setStyleSheet("color: #9e9e9e; font-size: 11px; letter-spacing: 0.5px;")
        self._threshold_label = QLabel(f"Threshold: {_MATCH_THRESHOLD:.2f}")
        self._threshold_label.setStyleSheet("color: #ffea00; font-size: 10px;")
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self._threshold_label)
        layout.addLayout(header)

        self._value_label = QLabel("—")
        font = QFont()
        font.setPointSize(22)
        font.setBold(True)
        self._value_label.setFont(font)
        self._value_label.setStyleSheet(f"color: {self._PROTECTED_COLOR};")
        self._value_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._value_label)

        self._status_label = QLabel("")
        self._status_label.setStyleSheet("color: #424242; font-size: 10px;")
        self._status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._status_label)

        self._similarity = 0.5

    def update_similarity(self, similarity: float) -> None:
        self._similarity = max(0.0, min(1.0, float(similarity)))
        is_protected = self._similarity < _MATCH_THRESHOLD
        color = self._PROTECTED_COLOR if is_protected else self._MATCHED_COLOR
        self._value_label.setText(f"{self._similarity:.3f}")
        self._value_label.setStyleSheet(f"color: {color};")
        self._status_label.setText("✓ PROTECTED" if is_protected else "✗ MATCHED")
        self._status_label.setStyleSheet(f"color: {color}; font-size: 10px; font-weight: bold;")
        self.update()   # trigger paintEvent for the bar

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Draw thin bar at bottom of widget
        bar_h = 5
        bar_y = self.height() - bar_h - 2
        bar_x = 12
        bar_w = self.width() - 24

        # Background track
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#2a2a2a"))
        painter.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 2, 2)

        # Fill up to similarity value
        is_protected = self._similarity < _MATCH_THRESHOLD
        fill_color = QColor(self._PROTECTED_COLOR if is_protected else self._MATCHED_COLOR)
        fill_w = int(bar_w * self._similarity)
        painter.setBrush(fill_color)
        painter.drawRoundedRect(bar_x, bar_y, fill_w, bar_h, 2, 2)

        # Threshold line
        threshold_x = bar_x + int(bar_w * _MATCH_THRESHOLD)
        pen = QPen(QColor(self._THRESHOLD_COLOR))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawLine(threshold_x, bar_y - 4, threshold_x, bar_y + bar_h + 4)
        painter.end()


# ---------------------------------------------------------------------------
# VideoPanelStrip
# ---------------------------------------------------------------------------

class VideoPanelStrip(QWidget):
    """3 video panels + cosine similarity badge, laid out horizontally."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet("VideoPanelStrip { background-color: #121212; }")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        # --- 3 video panels ---
        panels_row = QHBoxLayout()
        panels_row.setSpacing(8)

        self._panels: list[PanelWidget] = []
        for title in _PANEL_TITLES:
            panel = PanelWidget(title)
            self._panels.append(panel)
            panels_row.addWidget(panel)

        outer.addLayout(panels_row)

        # --- Similarity badge below cloaked panel ---
        badge_row = QHBoxLayout()
        badge_row.addStretch(2)   # push badge to roughly the cloaked panel position
        self.similarity_badge = SimilarityBadge()
        badge_row.addWidget(self.similarity_badge, 1)

        outer.addLayout(badge_row)

    def update_frames(
        self,
        raw: Optional[np.ndarray],
        amp: Optional[np.ndarray],
        cloaked: Optional[np.ndarray],
    ) -> None:
        """Update all three video panels in a single call."""
        self._panels[0].update_frame(raw)
        self._panels[1].update_frame(amp)
        self._panels[2].update_frame(cloaked)

    def update_similarity(self, similarity: float) -> None:
        self.similarity_badge.update_similarity(similarity)
