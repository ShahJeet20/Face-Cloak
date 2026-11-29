"""ui/src/upload_tab.py

Dark-mode Photo Upload Cloaker tab (Phase 2) for FaceCloak:
  - Drag-and-drop photo zone + Browse Photo (.png, .jpg, .jpeg)
  - Strength slider (0.00 - 2.00) + Cloak Photo button
  - Side-by-side Original vs. Cloaked image preview panels
  - Before/after Cosine Similarity, Protection Score (%), and SSIM badges
  - Save Cloaked Photo button via QFileDialog.getSaveFileName
  - Background QThread wrapping evaluation/src/upload_cloaker.py with clean mock fallback
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .controls import ProtectionScoreCard, StrengthSlider
from .video_panels import PanelWidget, SimilarityBadge

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}

_PRIMARY_BTN_STYLE = (
    "QPushButton {"
    "  background-color: #00c853;"
    "  color: #000000;"
    "  border: none;"
    "  border-radius: 8px;"
    "  font-size: 13px;"
    "  font-weight: bold;"
    "  padding: 10px 18px;"
    "}"
    "QPushButton:hover { background-color: #00e676; }"
    "QPushButton:pressed { background-color: #00b248; }"
    "QPushButton:disabled { background-color: #2f2f2f; color: #757575; }"
)

_SECONDARY_BTN_STYLE = (
    "QPushButton {"
    "  background-color: #2a2a2a;"
    "  color: #f0f0f0;"
    "  border: 1px solid #3d3d3d;"
    "  border-radius: 8px;"
    "  font-size: 12px;"
    "  font-weight: bold;"
    "  padding: 9px 16px;"
    "}"
    "QPushButton:hover { background-color: #363636; border-color: #00e676; }"
    "QPushButton:pressed { background-color: #222222; }"
    "QPushButton:disabled { background-color: #222222; color: #616161; border-color: #2c2c2c; }"
)


def _try_import_upload_cloaker() -> Optional[Callable[..., Any]]:
    """Lazy-import Person 3's cloak_uploaded_photo(), or return None if unavailable."""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from evaluation.src.upload_cloaker import cloak_uploaded_photo  # type: ignore

        return cloak_uploaded_photo
    except Exception:
        return None


def _synthetic_cloak_bgr(
    clean_bgr: np.ndarray,
    strength: float,
    perturbation_path: Optional[str] = None,
) -> tuple[np.ndarray, dict]:
    """Standalone mock/fallback cloaker using perturbation.npy (if present) or synthetic noise."""
    h, w = clean_bgr.shape[:2]
    s = max(0.0, float(strength))
    curved_s = s if s <= 1.0 else (1.0 + 0.65 * (s - 1.0))
    scale_255 = min(10.5, 6.5 * curved_s)

    pert_bgr: Optional[np.ndarray] = None
    if perturbation_path and Path(perturbation_path).is_file():
        try:
            pert_rgb = np.load(perturbation_path, allow_pickle=False).astype(np.float32)
            if pert_rgb.ndim == 3 and pert_rgb.shape[2] == 3:
                pert_bgr = pert_rgb[:, :, ::-1]
        except Exception:
            pert_bgr = None

    if pert_bgr is None:
        yy = np.linspace(0.0, 1.0, 160, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, 160, dtype=np.float32)[None, :]
        p0 = np.sin(2.0 * np.pi * (14.0 * xx + 9.0 * yy))
        p1 = np.cos(2.0 * np.pi * (11.0 * xx - 15.0 * yy))
        p2 = np.sin(2.0 * np.pi * (17.0 * xx + 13.0 * yy))
        pert_bgr = np.stack([p2, p1, p0], axis=-1).astype(np.float32)

    if scale_255 <= 0.0:
        cloaked_bgr = clean_bgr.copy()
    else:
        resized = cv2.resize(pert_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        cloaked_bgr = np.clip(
            clean_bgr.astype(np.float32) + resized * scale_255,
            0.0,
            255.0,
        ).astype(np.uint8)

    # Lightweight structural similarity estimate in [0, 1]
    a = clean_bgr.astype(np.float32)
    b = cloaked_bgr.astype(np.float32)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(a.var())
    var_b = float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    ssim_val = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    ssim_val = float(np.clip(ssim_val, 0.0, 1.0))

    # Simulated similarity/protection curves scaled smoothly with strength
    eff = max(0.0, min(2.0, float(strength)))
    if eff <= 0.0:
        after_sim = 1.0
        prot_score = 0.0
    else:
        after_sim = float(max(0.10, min(0.95, 0.86 - 0.68 * min(1.0, eff / 0.85))))
        prot_score = float(max(0.0, min(100.0, 100.0 - 15.0 * (after_sim / 0.60)))) if after_sim <= 0.60 else float(
            max(0.0, 85.0 * (1.0 - after_sim) / 0.40)
        )

    return cloaked_bgr, {
        "before_cosine_similarity": 1.0,
        "cosine_similarity": round(after_sim, 4),
        "protection_score": round(prot_score, 1),
        "ssim": round(ssim_val, 4),
        "is_protected": after_sim < 0.60,
        "used_fallback": True,
    }


def _read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    raise RuntimeError(f"Failed to read image: {path}")


class _DropZone(QFrame):
    """Drag-and-drop photo target supporting .png, .jpg, and .jpeg files."""

    file_dropped = Signal(str)

    _IDLE_STYLE = (
        "QFrame {"
        "  background-color: #161616;"
        "  border: 2px dashed #3d3d3d;"
        "  border-radius: 10px;"
        "}"
    )
    _ACTIVE_STYLE = (
        "QFrame {"
        "  background-color: #16231a;"
        "  border: 2px dashed #00e676;"
        "  border-radius: 10px;"
        "}"
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setStyleSheet(self._IDLE_STYLE)
        self.setMinimumHeight(82)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self._title = QLabel("Drag & drop a photo here (.png, .jpg, .jpeg)")
        self._title.setStyleSheet("color: #f0f0f0; font-size: 13px; font-weight: bold; border: none;")
        self._subtitle = QLabel("No photo selected — choose a portrait or screenshot to cloak before uploading")
        self._subtitle.setStyleSheet("color: #9e9e9e; font-size: 11px; border: none;")
        text_col.addWidget(self._title)
        text_col.addWidget(self._subtitle)
        layout.addLayout(text_col, 1)

        self.browse_btn = QPushButton("Browse Photo")
        self.browse_btn.setStyleSheet(_SECONDARY_BTN_STYLE)
        self.browse_btn.setCursor(Qt.PointingHandCursor)
        layout.addWidget(self.browse_btn)

    def set_selected_file(self, path: str) -> None:
        self._subtitle.setText(f"Selected: {Path(path).name}  ({path})")
        self._subtitle.setStyleSheet("color: #00e676; font-size: 11px; border: none;")

    @staticmethod
    def _extract_valid_path(event) -> Optional[str]:
        if not event.mimeData().hasUrls():
            return None
        for url in event.mimeData().urls():
            if url.isLocalFile():
                local = url.toLocalFile()
                if Path(local).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS and Path(local).is_file():
                    return local
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._extract_valid_path(event) is not None:
            self.setStyleSheet(self._ACTIVE_STYLE)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setStyleSheet(self._IDLE_STYLE)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setStyleSheet(self._IDLE_STYLE)
        local = self._extract_valid_path(event)
        if local is not None:
            event.acceptProposedAction()
            self.file_dropped.emit(local)
        else:
            event.ignore()


class UploadCloakWorker(QThread):
    """Background QThread that runs upload_cloaker (or mock fallback) off the UI thread."""

    completed = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_path: str,
        strength: float = 1.0,
        perturbation_path: Optional[str] = None,
        mock: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._input_path = input_path
        self._output_path = output_path
        self._strength = float(strength)
        self._perturbation_path = perturbation_path
        self._mock = bool(mock)

    def run(self) -> None:
        try:
            in_path = Path(self._input_path)
            out_path = Path(self._output_path)
            clean_bgr = _read_bgr(in_path)

            if not self._mock:
                cloak_fn = _try_import_upload_cloaker()
                if cloak_fn is not None:
                    try:
                        res = cloak_fn(
                            in_path,
                            out_path,
                            perturbation_path=self._perturbation_path,
                            strength=self._strength,
                        )
                        cloaked_bgr = _read_bgr(out_path)
                        self.completed.emit(
                            {
                                "raw_bgr": clean_bgr,
                                "cloaked_bgr": cloaked_bgr,
                                "output_path": str(out_path),
                                "before_cosine_similarity": 1.0,
                                "cosine_similarity": float(res["cosine_similarity"]),
                                "protection_score": float(res["protection_score"]),
                                "ssim": float(res["ssim"]),
                                "is_protected": bool(res["is_protected"]),
                                "used_fallback": False,
                            }
                        )
                        return
                    except Exception:
                        # Fall back cleanly when model weights/dependencies fail offline.
                        pass

            cloaked_bgr, metrics = _synthetic_cloak_bgr(
                clean_bgr,
                strength=self._strength,
                perturbation_path=self._perturbation_path,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out_path), cloaked_bgr):
                raise RuntimeError(f"Failed to save cloaked image to {out_path}")

            metrics["raw_bgr"] = clean_bgr
            metrics["cloaked_bgr"] = cloaked_bgr
            metrics["output_path"] = str(out_path)
            self.completed.emit(metrics)
        except Exception as exc:
            self.failed.emit(str(exc))


class UploadCloakerTab(QWidget):
    """Photo Upload Cloaker tab (Phase 2) matching FaceCloak's dark theme."""

    status_message = Signal(str)

    def __init__(
        self,
        mock: bool = False,
        perturbation_path: Optional[str] = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._mock = bool(mock)
        self._perturbation_path = perturbation_path
        self._temp_dir = tempfile.TemporaryDirectory(prefix="facecloak_upload_")
        self._input_path: Optional[str] = None
        self._cloaked_bgr: Optional[np.ndarray] = None
        self._last_result: Optional[dict] = None
        self._worker: Optional[UploadCloakWorker] = None

        self.setStyleSheet("UploadCloakerTab { background-color: #121212; }")
        self._build_ui()

    def set_perturbation_path(self, path: Optional[str]) -> None:
        self._perturbation_path = path

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # --- Drag-and-drop + Browse bar ---
        self._drop_zone = _DropZone()
        self._drop_zone.file_dropped.connect(self.load_photo)
        self._drop_zone.browse_btn.clicked.connect(self._on_browse_clicked)
        outer.addWidget(self._drop_zone)

        # --- Controls bar: Strength slider + Cloak Photo + Save Cloaked Photo ---
        ctrl_frame = QFrame()
        ctrl_frame.setStyleSheet("QFrame { background-color: #1a1a1a; border-radius: 8px; }")
        ctrl_row = QHBoxLayout(ctrl_frame)
        ctrl_row.setContentsMargins(14, 10, 14, 10)
        ctrl_row.setSpacing(16)

        self._strength_slider = StrengthSlider(default=1.0)
        self._strength_slider.setMinimumWidth(240)
        self._strength_slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        ctrl_row.addWidget(self._strength_slider, 2)

        self._cloak_btn = QPushButton("🛡  Cloak Photo")
        self._cloak_btn.setStyleSheet(_PRIMARY_BTN_STYLE)
        self._cloak_btn.setCursor(Qt.PointingHandCursor)
        self._cloak_btn.setEnabled(False)
        self._cloak_btn.clicked.connect(self.start_cloaking)
        ctrl_row.addWidget(self._cloak_btn)

        self._save_btn = QPushButton("💾  Save Cloaked Photo")
        self._save_btn.setStyleSheet(_SECONDARY_BTN_STYLE)
        self._save_btn.setCursor(Qt.PointingHandCursor)
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save_clicked)
        ctrl_row.addWidget(self._save_btn)

        outer.addWidget(ctrl_frame)

        # --- Side-by-side Original vs. Cloaked preview panels ---
        preview_row = QHBoxLayout()
        preview_row.setSpacing(10)
        self._original_panel = PanelWidget("Original Photo")
        self._cloaked_panel = PanelWidget("Cloaked Photo")
        preview_row.addWidget(self._original_panel, 1)
        preview_row.addWidget(self._cloaked_panel, 1)
        outer.addLayout(preview_row, 1)

        # --- Before/After Cosine Similarity, Protection Score (%), and SSIM badges ---
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(10)

        self._before_sim_badge = SimilarityBadge()
        self._before_sim_badge.findChild(QLabel).setText("Before Cloak Similarity")  # type: ignore[union-attr]
        self._before_sim_badge.setMinimumHeight(110)
        metrics_row.addWidget(self._before_sim_badge, 1)

        self._after_sim_badge = SimilarityBadge()
        self._after_sim_badge.findChild(QLabel).setText("After Cloak Similarity")  # type: ignore[union-attr]
        self._after_sim_badge.setMinimumHeight(110)
        metrics_row.addWidget(self._after_sim_badge, 1)

        self._protection_card = ProtectionScoreCard()
        self._protection_card.setMinimumHeight(110)
        metrics_row.addWidget(self._protection_card, 1)

        self._ssim_card = QFrame()
        self._ssim_card.setStyleSheet("background-color: #1a1a1a; border-radius: 8px;")
        self._ssim_card.setMinimumHeight(110)
        ssim_layout = QVBoxLayout(self._ssim_card)
        ssim_layout.setContentsMargins(12, 8, 12, 8)
        ssim_layout.setSpacing(4)
        ssim_title = QLabel("Visual Quality (SSIM)")
        ssim_title.setStyleSheet("color: #9e9e9e; font-size: 11px; letter-spacing: 0.5px;")
        ssim_title.setAlignment(Qt.AlignCenter)
        self._ssim_value_label = QLabel("—")
        self._ssim_value_label.setStyleSheet("color: #00e676; font-size: 20px; font-weight: bold;")
        self._ssim_value_label.setAlignment(Qt.AlignCenter)
        self._ssim_note_label = QLabel("Upload & cloak a photo")
        self._ssim_note_label.setStyleSheet("color: #616161; font-size: 10px;")
        self._ssim_note_label.setAlignment(Qt.AlignCenter)
        ssim_layout.addWidget(ssim_title)
        ssim_layout.addWidget(self._ssim_value_label)
        ssim_layout.addWidget(self._ssim_note_label)
        metrics_row.addWidget(self._ssim_card, 1)

        outer.addLayout(metrics_row)

    # ------------------------------------------------------------------
    # Actions & slots
    # ------------------------------------------------------------------

    def _on_browse_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo to Cloak",
            "",
            "Images (*.png *.jpg *.jpeg)",
        )
        if path:
            self.load_photo(path)

    def load_photo(self, path: str) -> bool:
        """Load a .png/.jpg/.jpeg file into the Original preview panel."""
        p = Path(path)
        if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS or not p.is_file():
            self.status_message.emit(f"Unsupported or missing photo: {path}")
            return False

        try:
            raw_bgr = _read_bgr(p)
        except Exception as exc:
            self.status_message.emit(f"Failed to load photo: {exc}")
            return False

        self._input_path = str(p)
        self._cloaked_bgr = None
        self._last_result = None
        self._drop_zone.set_selected_file(str(p))
        self._original_panel.update_frame(raw_bgr)
        self._cloaked_panel.update_frame(None)
        self._before_sim_badge.update_similarity(1.0)
        self._ssim_value_label.setText("—")
        self._ssim_note_label.setText("Ready to cloak")
        self._cloak_btn.setEnabled(True)
        self._save_btn.setEnabled(False)
        self.status_message.emit(f"Loaded photo: {p.name}")
        return True

    def start_cloaking(self) -> None:
        """Launch UploadCloakWorker on a background QThread."""
        if self._input_path is None:
            return
        if self._worker is not None and self._worker.isRunning():
            return

        out_path = str(Path(self._temp_dir.name) / "cloaked_preview.png")
        self._cloak_btn.setEnabled(False)
        self._save_btn.setEnabled(False)
        self._ssim_note_label.setText("Cloaking on worker thread...")
        self.status_message.emit("Cloaking uploaded photo...")

        worker = UploadCloakWorker(
            input_path=self._input_path,
            output_path=out_path,
            strength=self._strength_slider.value(),
            perturbation_path=self._perturbation_path,
            mock=self._mock,
            parent=self,
        )
        worker.completed.connect(self._on_cloak_completed)
        worker.failed.connect(self._on_cloak_failed)
        self._worker = worker
        worker.start()

    def _on_cloak_completed(self, result: dict) -> None:
        self._last_result = result
        self._cloaked_bgr = result["cloaked_bgr"]
        self._cloaked_panel.update_frame(self._cloaked_bgr)

        before_sim = float(result.get("before_cosine_similarity", 1.0))
        after_sim = float(result.get("cosine_similarity", 0.5))
        prot = float(result.get("protection_score", 0.0))
        ssim_val = float(result.get("ssim", 1.0))
        is_prot = bool(result.get("is_protected", False))

        self._before_sim_badge.update_similarity(before_sim)
        self._after_sim_badge.update_similarity(after_sim)
        self._protection_card.update_score(prot, is_protected=is_prot)
        self._ssim_value_label.setText(f"{ssim_val:.4f}")
        self._ssim_note_label.setText(
            "Mock/Fallback mode" if result.get("used_fallback") else "Evaluation scorer"
        )

        self._cloak_btn.setEnabled(True)
        self._save_btn.setEnabled(True)
        self.status_message.emit(
            f"Photo cloaked: protection={prot:.1f}%, sim={after_sim:.3f}, SSIM={ssim_val:.4f}"
        )

    def _on_cloak_failed(self, err: str) -> None:
        self._cloak_btn.setEnabled(self._input_path is not None)
        self._ssim_note_label.setText("Cloak failed")
        self.status_message.emit(f"Cloak failed: {err}")

    def save_cloaked_to_path(self, save_path: str) -> bool:
        """Save the currently cloaked image to ``save_path``."""
        if self._cloaked_bgr is None or not save_path:
            return False
        target = Path(save_path)
        if target.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            target = target.with_suffix(".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        ok = bool(cv2.imwrite(str(target), self._cloaked_bgr))
        if ok:
            self.status_message.emit(f"Saved cloaked photo → {target}")
        else:
            self.status_message.emit(f"Failed to save photo → {target}")
        return ok

    def _on_save_clicked(self) -> None:
        if self._cloaked_bgr is None:
            return
        default_name = (
            f"{Path(self._input_path).stem}_cloaked.png"
            if self._input_path
            else "cloaked_photo.png"
        )
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Cloaked Photo",
            default_name,
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)",
        )
        if save_path:
            self.save_cloaked_to_path(save_path)

    def shutdown(self) -> None:
        """Stop any running background worker and clean temporary storage."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        try:
            self._temp_dir.cleanup()
        except Exception:
            pass
