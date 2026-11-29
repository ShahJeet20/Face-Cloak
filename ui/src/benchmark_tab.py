"""Photo Stress-Test & Evaluation Report tab (Phase 3 UI).

Runs ``evaluation/`` Phase 3 platform degradation stress-testing (JPEG quality
sweep, Zoom/Meet resize, Gaussian blur, lighting shift) on a background
``QThread`` with graceful mock/synthetic fallback when running with ``--mock``
or when ``evaluation/`` dependencies are unavailable.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .controls import _CARD_BG, _LABEL_STYLE
from .upload_tab import (
    SUPPORTED_IMAGE_EXTENSIONS,
    _PRIMARY_BTN_STYLE,
    _SECONDARY_BTN_STYLE,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_THRESHOLD = 0.60


def _ensure_repo_imports() -> None:
    root_str = str(_REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _resolve_default_perturbation(perturbation_path: Optional[str]) -> Optional[str]:
    """Return active perturbation path or default ``ml_core/output/my_cloak/perturbation.npy``."""
    if perturbation_path:
        p = Path(perturbation_path)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Perturbation file not found: {perturbation_path}")

    candidates = (
        _REPO_ROOT / "ml_core" / "output" / "my_cloak" / "perturbation.npy",
        _REPO_ROOT / "ml_core" / "output" / "perturbation.npy",
        _REPO_ROOT / "ml_core" / "outputs" / "perturbation.npy",
        _REPO_ROOT / "video_pipeline" / "perturbation.npy",
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _render_chart_cv2(
    rows: List[Dict[str, Any]],
    output_path: Path,
    threshold: float = _DEFAULT_THRESHOLD,
) -> Path:
    """Render a crisp dark-themed ``robustness_curve.png`` via OpenCV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 980, 440
    canvas = np.full((h, w, 3), (22, 22, 22), dtype=np.uint8)

    left, right, top, bottom = 70, 30, 52, 95
    plot_w = w - left - right
    plot_h = h - top - bottom

    # Plot background
    cv2.rectangle(canvas, (left, top), (w - right, h - bottom), (30, 30, 30), -1)
    cv2.rectangle(canvas, (left, top), (w - right, h - bottom), (64, 64, 64), 1)

    # Title
    cv2.putText(
        canvas,
        "Platform Compression & Degradation Stress-Test (Cosine Similarity)",
        (left, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    # Y-axis gridlines (0.0 .. 1.0)
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = int(top + plot_h * (1.0 - tick))
        cv2.line(canvas, (left, y), (w - right, y), (48, 48, 48), 1)
        cv2.putText(
            canvas,
            f"{tick:.1f}",
            (18, y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

    # Threshold dashed line
    thr_y = int(top + plot_h * (1.0 - min(1.0, max(0.0, threshold))))
    for x0 in range(left, w - right, 14):
        x1 = min(x0 + 8, w - right)
        cv2.line(canvas, (x0, thr_y), (x1, thr_y), (0, 234, 255), 2)
    cv2.putText(
        canvas,
        f"Threshold {threshold:.2f}",
        (w - right - 125, max(top + 16, thr_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 234, 255),
        1,
        cv2.LINE_AA,
    )

    n = max(len(rows), 1)
    slot_w = plot_w / n
    bar_w = max(int(slot_w * 0.56), 16)
    line_pts: List[tuple[int, int]] = []

    for idx, row in enumerate(rows):
        sim = row.get("cosine_similarity")
        sim_f = float(sim) if sim is not None else 0.0
        sim_c = min(1.0, max(0.0, sim_f))
        cx = int(left + (idx + 0.5) * slot_w)
        x_start = cx - bar_w // 2
        x_end = cx + bar_w // 2
        bar_y = int(top + plot_h * (1.0 - sim_c))
        base_y = top + plot_h

        # BGR color: green (#00e676 -> (118, 230, 0)) if protected, red if fail
        passed = sim_f < threshold
        color = (118, 230, 0) if passed else (68, 23, 255)
        cv2.rectangle(canvas, (x_start, bar_y), (x_end, base_y), color, -1)
        line_pts.append((cx, bar_y))

        cv2.putText(
            canvas,
            f"{sim_f:.2f}",
            (x_start, max(top + 14, bar_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        # Short x-axis label
        lbl = str(row.get("degradation", "")).replace(" (Cloaked)", "").replace("Brightness/Contrast", "Lighting")
        if len(lbl) > 12:
            lbl = lbl[:11] + "."
        cv2.putText(
            canvas,
            lbl,
            (max(4, cx - len(lbl) * 3), base_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (205, 205, 205),
            1,
            cv2.LINE_AA,
        )

    for p0, p1 in zip(line_pts[:-1], line_pts[1:]):
        cv2.line(canvas, p0, p1, (255, 216, 128), 2, cv2.LINE_AA)
    for pt in line_pts:
        cv2.circle(canvas, pt, 4, (255, 216, 128), -1, cv2.LINE_AA)

    cv2.imwrite(str(output_path), canvas)
    return output_path


def _build_markdown_report(
    input_path: str,
    summary: Dict[str, Any],
    rows: List[Dict[str, Any]],
) -> str:
    """Build a standalone ``evaluation_report.md`` document."""
    thr = float(summary.get("threshold", _DEFAULT_THRESHOLD))
    clean_sim = float(summary.get("clean_cosine_similarity", 1.0))
    cloaked_sim = float(summary.get("cloaked_cosine_similarity", 0.0))
    worst_sim = float(summary.get("worst_case_similarity", cloaked_sim))
    worst_name = str(summary.get("worst_case_degradation", "N/A"))
    prot_score = float(summary.get("protection_score", 0.0))
    ssim_val = float(summary.get("ssim", 1.0))
    survival = float(summary.get("stress_test_survival_rate", 0.0))
    overall_pass = "PASS" if summary.get("passed", worst_sim < thr) else "FAIL"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Face-Cloak Evaluation Benchmark Report",
        "",
        f"_Generated: {timestamp}_  ",
        f"_Source Photo: `{Path(input_path).name}`_",
        "",
        "## 1. Executive Summary",
        "",
        "| Metric | Value | Notes |",
        "|---|---|---|",
        f"| **Clean Cosine Similarity** | `{clean_sim:.4f}` | Uncloaked baseline identity match |",
        f"| **Cloaked Cosine Similarity** | `{cloaked_sim:.4f}` | Match threshold = `{thr:.2f}` |",
        f"| **Worst-Case Degraded Similarity** | `{worst_sim:.4f}` | Scenario: {worst_name} |",
        f"| **Protection Score (%)** | `{prot_score:.1f}%` | Higher = stronger identity evasion |",
        f"| **Perceptual Quality (SSIM)** | `{ssim_val:.4f}` | 1.0000 = visually identical |",
        f"| **Stress-Test Survival Rate** | `{survival:.1f}%` | Scenarios below threshold `{thr:.2f}` |",
        f"| **Overall Threshold Verdict** | **{overall_pass}** | vs. `{thr:.2f}` decision boundary |",
        "",
        "## 2. Platform Compression & Degradation Breakdown",
        "",
        "| Condition | Clean Sim | Cloaked Sim | Protection (%) | SSIM | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        c_sim = r.get("clean_similarity", clean_sim)
        k_sim = r.get("cosine_similarity")
        prot = r.get("protection_score")
        ssim_r = r.get("ssim")
        ok = "PASS" if r.get("is_protected") else "FAIL"
        k_str = f"{float(k_sim):.4f}" if k_sim is not None else "N/A"
        p_str = f"{float(prot):.1f}%" if prot is not None else "N/A"
        s_str = f"{float(ssim_r):.4f}" if ssim_r is not None else "N/A"
        lines.append(
            f"| {r.get('degradation', 'Unknown')} | {float(c_sim):.4f} | {k_str} | {p_str} | {s_str} | {ok} |"
        )
    lines.append("")
    return "\n".join(lines)


class StressTestWorker(QThread):
    """Background ``QThread`` executing platform compression stress-testing."""

    completed = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        input_path: str,
        output_dir: str,
        perturbation_path: Optional[str] = None,
        strength: float = 1.5,
        precomputed_cloaked_bgr: Optional[np.ndarray] = None,
        mock: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.input_path = input_path
        self.output_dir = output_dir
        self.perturbation_path = perturbation_path
        self.strength = float(strength)
        self.precomputed_cloaked_bgr = (
            precomputed_cloaked_bgr.copy() if precomputed_cloaked_bgr is not None else None
        )
        self.mock = bool(mock)

    def run(self) -> None:
        try:
            in_path = Path(self.input_path)
            clean_bgr = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
            if clean_bgr is None:
                raise RuntimeError(f"Unable to read input image: {self.input_path}")

            out_dir = Path(self.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            if self.mock:
                result = self._run_mock_stress_test(in_path, clean_bgr, out_dir)
                self.completed.emit(result)
                return

            result = self._run_real_stress_test(in_path, clean_bgr, out_dir)
            self.completed.emit(result)
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")

    def _run_real_stress_test(
        self,
        in_path: Path,
        clean_bgr: np.ndarray,
        out_dir: Path,
    ) -> Dict[str, Any]:
        _ensure_repo_imports()
        from evaluation.src.recognizer import VictimRecognizer, resolve_device
        from evaluation.src.report_generator import generate_evaluation_report
        from evaluation.src.robustness import RobustnessEvaluator
        from evaluation.src.upload_cloaker import cloak_uploaded_photo

        effective_pert = _resolve_default_perturbation(self.perturbation_path)

        cloaked_bgr = self.precomputed_cloaked_bgr
        if cloaked_bgr is None:
            cloaked_img_path = out_dir / "stress_cloaked_input.png"
            cloak_res = cloak_uploaded_photo(
                input_path=in_path,
                output_path=cloaked_img_path,
                strength=self.strength,
                perturbation_path=effective_pert,
            )
            cloaked_bgr = cv2.imread(str(cloak_res.output_path), cv2.IMREAD_COLOR)
            if cloaked_bgr is None:
                raise RuntimeError("Cloaked image output could not be reloaded.")

        device = resolve_device("auto")
        recognizer = VictimRecognizer(enable_arcface=False, device=device)
        evaluator = RobustnessEvaluator(recognizer=recognizer)
        df, summary, csv_path, json_path, plot_path = evaluator.run_stress_test(
            clean_bgr=clean_bgr,
            cloaked_bgr=cloaked_bgr,
            output_dir=out_dir,
            detect_face=True,
            recognizers=("facenet",),
        )

        if json_path.is_file():
            loaded_summary = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(loaded_summary, dict):
                summary.update(loaded_summary)

        clean_sim = float(summary.get("clean_cosine_similarity", 1.0))
        thr = float(summary.get("threshold", _DEFAULT_THRESHOLD))
        rows: List[Dict[str, Any]] = []
        valid_sims: List[tuple[str, float]] = []

        for _, row in df.iterrows():
            sim_val = row.get("cosine_similarity")
            sim_f = float(sim_val) if sim_val is not None and not np.isnan(float(sim_val)) else None
            prot_val = row.get("protection_score")
            prot_f = float(prot_val) if prot_val is not None and not np.isnan(float(prot_val)) else None
            ssim_val = row.get("ssim")
            ssim_f = float(ssim_val) if ssim_val is not None and not np.isnan(float(ssim_val)) else None
            is_prot = bool(row.get("is_protected", False))
            label = str(row.get("degradation", "Unknown"))
            if sim_f is not None:
                valid_sims.append((label, sim_f))
            rows.append(
                {
                    "degradation": label,
                    "clean_similarity": clean_sim,
                    "cosine_similarity": sim_f,
                    "protection_score": prot_f,
                    "ssim": ssim_f,
                    "is_protected": is_prot,
                }
            )

        worst_label, worst_sim = (
            max(valid_sims, key=lambda item: item[1])
            if valid_sims
            else ("N/A", float(summary.get("cloaked_cosine_similarity") or 0.0))
        )
        summary["worst_case_similarity"] = worst_sim
        summary["worst_case_degradation"] = worst_label
        summary["passed"] = bool(worst_sim < thr)

        md_path, _ = generate_evaluation_report(
            output_dir=out_dir,
            summary=summary,
            stress_df=df,
            transfer_results=summary.get("transferability"),
            targeted_result=summary.get("targeted"),
            chart_path=plot_path,
            export_html=False,
        )
        report_md = md_path.read_text(encoding="utf-8")

        return {
            "rows": rows,
            "summary": summary,
            "chart_path": str(plot_path),
            "csv_path": str(csv_path),
            "json_path": str(json_path),
            "report_markdown": report_md,
            "used_fallback": False,
        }

    def _run_mock_stress_test(
        self,
        in_path: Path,
        clean_bgr: np.ndarray,
        out_dir: Path,
    ) -> Dict[str, Any]:
        # Deterministic realistic simulation matching evaluation/ Phase 3 rows
        cloaked_bgr = self.precomputed_cloaked_bgr
        if cloaked_bgr is None:
            noise = np.sin(np.linspace(0, 24.0, clean_bgr.shape[1], dtype=np.float32))[None, :, None]
            cloaked_bgr = np.clip(clean_bgr.astype(np.float32) + noise * 4.0, 0, 255).astype(np.uint8)

        seed = int(np.mean(clean_bgr)) % 17
        base_sim = 0.21 + seed * 0.004
        thr = _DEFAULT_THRESHOLD
        scenarios = [
            ("Baseline (Cloaked)", base_sim, 0.968),
            ("JPEG Q=95", min(0.95, base_sim + 0.025), 0.963),
            ("JPEG Q=75", min(0.95, base_sim + 0.062), 0.949),
            ("JPEG Q=50", min(0.95, base_sim + 0.118), 0.928),
            ("JPEG Q=30", min(0.95, base_sim + 0.184), 0.896),
            ("Resize 50%", min(0.95, base_sim + 0.095), 0.935),
            ("Resize 35%", min(0.95, base_sim + 0.165), 0.905),
            ("Gaussian Blur", min(0.95, base_sim + 0.142), 0.918),
            ("Brightness/Contrast", min(0.95, base_sim + 0.078), 0.882),
        ]

        rows: List[Dict[str, Any]] = []
        for label, sim, ssim_v in scenarios:
            prot = max(0.0, min(100.0, (1.0 - max(0.0, sim) / max(thr, 1e-6)) * 100.0))
            rows.append(
                {
                    "degradation": label,
                    "clean_similarity": 1.0,
                    "cosine_similarity": round(sim, 4),
                    "protection_score": round(prot, 1),
                    "ssim": round(ssim_v, 4),
                    "is_protected": bool(sim < thr),
                }
            )

        degraded_rows = rows[1:]
        survival = sum(1 for r in degraded_rows if r["is_protected"]) / len(degraded_rows) * 100.0
        worst_row = max(rows, key=lambda r: float(r["cosine_similarity"] or 0.0))
        worst_sim = float(worst_row["cosine_similarity"])

        summary: Dict[str, Any] = {
            "clean_cosine_similarity": 1.0,
            "cloaked_cosine_similarity": rows[0]["cosine_similarity"],
            "worst_case_similarity": worst_sim,
            "worst_case_degradation": worst_row["degradation"],
            "protection_score": rows[0]["protection_score"],
            "ssim": rows[0]["ssim"],
            "stress_test_survival_rate": round(survival, 1),
            "threshold": thr,
            "passed": bool(worst_sim < thr),
        }

        chart_path = _render_chart_cv2(rows, out_dir / "robustness_curve.png", threshold=thr)
        report_md = _build_markdown_report(str(in_path), summary, rows)
        (out_dir / "evaluation_report.md").write_text(report_md, encoding="utf-8")

        return {
            "rows": rows,
            "summary": summary,
            "chart_path": str(chart_path),
            "report_markdown": report_md,
            "used_fallback": True,
        }


def _make_kpi_card(title_text: str) -> tuple[QFrame, QLabel, QLabel]:
    card = QFrame()
    card.setStyleSheet(f"QFrame {{ {_CARD_BG} }}")
    card.setMinimumHeight(86)
    col = QVBoxLayout(card)
    col.setContentsMargins(10, 8, 10, 8)
    col.setSpacing(2)

    title = QLabel(title_text)
    title.setStyleSheet(_LABEL_STYLE)
    title.setAlignment(Qt.AlignCenter)

    value = QLabel("—")
    value.setStyleSheet("color: #f0f0f0; font-size: 20px; font-weight: bold;")
    value.setAlignment(Qt.AlignCenter)

    note = QLabel("")
    note.setStyleSheet("color: #9e9e9e; font-size: 10px;")
    note.setAlignment(Qt.AlignCenter)

    col.addWidget(title)
    col.addWidget(value)
    col.addWidget(note)
    return card, value, note


class BenchmarkTab(QWidget):
    """Tab 3: Platform Compression Stress-Test & Evaluation Report viewer."""

    status_message = Signal(str)

    def __init__(
        self,
        mock: bool = False,
        perturbation_path: Optional[str] = None,
        upload_tab: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._mock = mock
        self._perturbation_path = perturbation_path
        self._upload_tab = upload_tab
        self._input_path: Optional[str] = None
        self._worker: Optional[StressTestWorker] = None
        self._last_result: Optional[Dict[str, Any]] = None
        self._temp_dir = tempfile.TemporaryDirectory(prefix="facecloak_stress_")

        self._build_ui()

    def set_perturbation_path(self, path: Optional[str]) -> None:
        self._perturbation_path = path

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # Header / photo selector bar
        top_bar = QFrame()
        top_bar.setStyleSheet("QFrame { background-color: #161616; border: 1px solid #2b2b2b; border-radius: 8px; }")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 10, 12, 10)
        top_layout.setSpacing(10)

        self._photo_label = QLabel("No photo selected — Browse or reuse Tab 2's photo")
        self._photo_label.setStyleSheet("color: #d0d0d0; font-size: 12px; border: none;")
        top_layout.addWidget(self._photo_label, 1)

        self._browse_btn = QPushButton("Browse Photo")
        self._browse_btn.setStyleSheet(_SECONDARY_BTN_STYLE)
        self._browse_btn.setCursor(Qt.PointingHandCursor)
        self._browse_btn.clicked.connect(self._on_browse_clicked)
        top_layout.addWidget(self._browse_btn)

        self._reuse_btn = QPushButton("Use Tab 2 Photo")
        self._reuse_btn.setStyleSheet(_SECONDARY_BTN_STYLE)
        self._reuse_btn.setCursor(Qt.PointingHandCursor)
        self._reuse_btn.clicked.connect(self.use_upload_tab_photo)
        top_layout.addWidget(self._reuse_btn)

        strength_lbl = QLabel("Strength")
        strength_lbl.setStyleSheet(_LABEL_STYLE + " border: none;")
        top_layout.addWidget(strength_lbl)

        self._strength_spin = QDoubleSpinBox()
        self._strength_spin.setRange(0.0, 2.0)
        self._strength_spin.setSingleStep(0.1)
        self._strength_spin.setDecimals(2)
        self._strength_spin.setValue(1.5)
        self._strength_spin.setFixedWidth(72)
        self._strength_spin.setStyleSheet(
            "QDoubleSpinBox { background-color: #2a2a2a; color: #f0f0f0; border: 1px solid #3a3a3a; "
            "border-radius: 5px; padding: 4px 6px; font-size: 12px; }"
        )
        top_layout.addWidget(self._strength_spin)

        self._run_btn = QPushButton("Run Platform Stress-Test")
        self._run_btn.setStyleSheet(_PRIMARY_BTN_STYLE)
        self._run_btn.setCursor(Qt.PointingHandCursor)
        self._run_btn.setEnabled(False)
        self._run_btn.clicked.connect(self.start_stress_test)
        top_layout.addWidget(self._run_btn)

        self._export_btn = QPushButton("Export Evaluation Report")
        self._export_btn.setStyleSheet(_SECONDARY_BTN_STYLE)
        self._export_btn.setCursor(Qt.PointingHandCursor)
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export_clicked)
        top_layout.addWidget(self._export_btn)

        outer.addWidget(top_bar)

        # KPI Summary Strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        c1, self._clean_sim_val, self._clean_sim_note = _make_kpi_card("Clean Similarity")
        c2, self._cloak_sim_val, self._cloak_sim_note = _make_kpi_card("Cloaked Similarity")
        c3, self._worst_sim_val, self._worst_sim_note = _make_kpi_card("Worst-Case Degraded")
        c4, self._status_val, self._status_note = _make_kpi_card(f"Threshold ({_DEFAULT_THRESHOLD:.2f})")
        for card in (c1, c2, c3, c4):
            kpi_row.addWidget(card, 1)
        outer.addLayout(kpi_row)

        # Chart + Table splitter
        splitter = QSplitter(Qt.Horizontal)

        chart_frame = QFrame()
        chart_frame.setStyleSheet("QFrame { background-color: #161616; border: 1px solid #2b2b2b; border-radius: 8px; }")
        chart_col = QVBoxLayout(chart_frame)
        chart_col.setContentsMargins(10, 8, 10, 10)
        chart_title = QLabel("Robustness Curve (robustness_curve.png)")
        chart_title.setStyleSheet(_LABEL_STYLE + " border: none;")
        chart_col.addWidget(chart_title)

        self._chart_label = QLabel("Run Platform Stress-Test to generate robustness_curve.png")
        self._chart_label.setAlignment(Qt.AlignCenter)
        self._chart_label.setStyleSheet("color: #616161; font-size: 12px; border: none;")
        self._chart_label.setMinimumSize(420, 260)
        chart_col.addWidget(self._chart_label, 1)
        splitter.addWidget(chart_frame)

        table_frame = QFrame()
        table_frame.setStyleSheet("QFrame { background-color: #161616; border: 1px solid #2b2b2b; border-radius: 8px; }")
        table_col = QVBoxLayout(table_frame)
        table_col.setContentsMargins(10, 8, 10, 10)
        table_title = QLabel("Degradation Breakdown")
        table_title.setStyleSheet(_LABEL_STYLE + " border: none;")
        table_col.addWidget(table_title)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["Condition", "Clean Sim", "Cloaked Sim", "Protection", "SSIM", "Pass/Fail"]
        )
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.setStyleSheet(
            "QTableWidget { background-color: #121212; color: #f0f0f0; gridline-color: #2b2b2b; border: none; }"
            "QHeaderView::section { background-color: #1e1e1e; color: #b0b0b0; border: 1px solid #2b2b2b; padding: 4px; }"
        )
        table_col.addWidget(self._table, 1)
        splitter.addWidget(table_frame)
        splitter.setSizes([520, 520])

        outer.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Actions & slots
    # ------------------------------------------------------------------

    def _on_browse_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo for Platform Stress-Test",
            "",
            "Images (*.png *.jpg *.jpeg)",
        )
        if path:
            self.load_photo(path)

    def load_photo(self, path: str) -> bool:
        p = Path(path)
        if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS or not p.is_file():
            self.status_message.emit(f"Unsupported or missing photo: {path}")
            return False
        self._input_path = str(p)
        self._photo_label.setText(f"Target Photo: {p.name}  ({p})")
        self._photo_label.setStyleSheet("color: #00e676; font-size: 12px; border: none;")
        self._run_btn.setEnabled(True)
        self.status_message.emit(f"Stress-test photo selected: {p.name}")
        return True

    def use_upload_tab_photo(self) -> bool:
        """Pull the currently loaded photo path (and strength) from Tab 2 if available."""
        path = getattr(self._upload_tab, "_input_path", None) if self._upload_tab is not None else None
        if not path:
            self.status_message.emit("Tab 2 does not have a photo loaded yet.")
            return False
        slider = getattr(self._upload_tab, "_strength_slider", None)
        if slider is not None and hasattr(slider, "value"):
            try:
                self._strength_spin.setValue(float(slider.value()))
            except Exception:
                pass
        return self.load_photo(str(path))

    def start_stress_test(self) -> None:
        if self._input_path is None:
            # Auto-reuse Tab 2 photo if user hasn't picked one separately yet
            if not self.use_upload_tab_photo():
                return
        if self._worker is not None and self._worker.isRunning():
            return

        strength_val = float(self._strength_spin.value())
        precomputed = None
        if (
            self._upload_tab is not None
            and getattr(self._upload_tab, "_input_path", None) == self._input_path
        ):
            last_upload = getattr(self._upload_tab, "_last_result", None) or {}
            slider = getattr(self._upload_tab, "_strength_slider", None)
            tab2_strength = float(slider.value()) if slider is not None and hasattr(slider, "value") else None
            if (
                getattr(self._upload_tab, "_cloaked_bgr", None) is not None
                and tab2_strength is not None
                and abs(tab2_strength - strength_val) < 1e-4
                and last_upload is not None
            ):
                precomputed = getattr(self._upload_tab, "_cloaked_bgr", None)

        self._run_btn.setEnabled(False)
        self._export_btn.setEnabled(False)
        self._status_val.setText("...")
        self._status_val.setStyleSheet("color: #f0f0f0; font-size: 20px; font-weight: bold;")
        self._status_note.setText("Running stress-test...")
        self.status_message.emit("Running platform compression stress-test...")

        worker = StressTestWorker(
            input_path=self._input_path,  # type: ignore[arg-type]
            output_dir=self._temp_dir.name,
            perturbation_path=self._perturbation_path,
            strength=strength_val,
            precomputed_cloaked_bgr=precomputed,
            mock=self._mock,
            parent=self,
        )
        worker.completed.connect(self._on_stress_completed)
        worker.failed.connect(self._on_stress_failed)
        self._worker = worker
        worker.start()

    def _on_stress_completed(self, result: dict) -> None:
        self._last_result = result
        summary = result.get("summary", {})
        rows = result.get("rows", [])

        clean_sim = float(summary.get("clean_cosine_similarity", 1.0))
        cloak_sim = summary.get("cloaked_cosine_similarity")
        worst_sim = summary.get("worst_case_similarity")
        worst_name = str(summary.get("worst_case_degradation", "—"))
        survival = float(summary.get("stress_test_survival_rate", 0.0))
        thr = float(summary.get("threshold", _DEFAULT_THRESHOLD))
        passed = bool(summary.get("passed", False))

        self._clean_sim_val.setText(f"{clean_sim:.3f}")
        self._clean_sim_note.setText("Uncloaked baseline")

        if cloak_sim is not None:
            self._cloak_sim_val.setText(f"{float(cloak_sim):.3f}")
            self._cloak_sim_val.setStyleSheet(
                f"color: {'#00e676' if float(cloak_sim) < thr else '#ff1744'}; font-size: 20px; font-weight: bold;"
            )
            self._cloak_sim_note.setText("Before channel compression")
        else:
            self._cloak_sim_val.setText("N/A")

        if worst_sim is not None:
            self._worst_sim_val.setText(f"{float(worst_sim):.3f}")
            self._worst_sim_val.setStyleSheet(
                f"color: {'#00e676' if float(worst_sim) < thr else '#ff1744'}; font-size: 20px; font-weight: bold;"
            )
            self._worst_sim_note.setText(worst_name)
        else:
            self._worst_sim_val.setText("N/A")

        self._status_val.setText("PASS" if passed else "FAIL")
        self._status_val.setStyleSheet(
            f"color: {'#00e676' if passed else '#ff1744'}; font-size: 20px; font-weight: bold;"
        )
        self._status_note.setText(
            f"Survival: {survival:.1f}% ({'Mock' if result.get('used_fallback') else 'Live'})"
        )

        # Populate table
        self._table.setRowCount(len(rows))
        for r_idx, row in enumerate(rows):
            c_sim = row.get("clean_similarity", clean_sim)
            k_sim = row.get("cosine_similarity")
            prot = row.get("protection_score")
            ssim_v = row.get("ssim")
            ok = bool(row.get("is_protected", False))

            cells = [
                str(row.get("degradation", "")),
                f"{float(c_sim):.3f}",
                f"{float(k_sim):.3f}" if k_sim is not None else "N/A",
                f"{float(prot):.1f}%" if prot is not None else "N/A",
                f"{float(ssim_v):.4f}" if ssim_v is not None else "N/A",
                "PASS" if ok else "FAIL",
            ]
            for c_idx, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c_idx > 0:
                    item.setTextAlignment(Qt.AlignCenter)
                if c_idx == 5:
                    item.setForeground(Qt.green if ok else Qt.red)
                self._table.setItem(r_idx, c_idx, item)

        # Display robustness_curve.png
        chart_path = result.get("chart_path")
        if chart_path and Path(chart_path).is_file():
            pix = QPixmap(str(chart_path))
            if not pix.isNull():
                scaled = pix.scaled(
                    max(420, self._chart_label.width()),
                    max(260, self._chart_label.height()),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
                self._chart_label.setPixmap(scaled)

        self._run_btn.setEnabled(True)
        self._export_btn.setEnabled(True)
        self.status_message.emit(
            f"Stress-test complete: {'PASS' if passed else 'FAIL'} "
            f"(worst={float(worst_sim):.3f}, survival={survival:.1f}%)"
            if worst_sim is not None
            else "Stress-test complete."
        )

    def _on_stress_failed(self, err: str) -> None:
        self._run_btn.setEnabled(self._input_path is not None)
        self._status_val.setText("ERROR")
        self._status_val.setStyleSheet("color: #ff1744; font-size: 20px; font-weight: bold;")
        short_err = err if len(err) <= 64 else err[:61] + "..."
        self._status_note.setText(f"Error: {short_err}")
        self._status_note.setToolTip(err)
        self.status_message.emit(f"Stress-test error: {err}")

    def export_report_to_path(self, save_path: str) -> bool:
        """Write ``evaluation_report.md`` to ``save_path``."""
        if self._last_result is None or not save_path:
            return False
        target = Path(save_path)
        if target.suffix.lower() != ".md":
            target = target.with_suffix(".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(self._last_result.get("report_markdown", "")), encoding="utf-8")
        self.status_message.emit(f"Exported evaluation report → {target}")
        return True

    def _on_export_clicked(self) -> None:
        if self._last_result is None:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Evaluation Report",
            "evaluation_report.md",
            "Markdown Report (*.md)",
        )
        if save_path:
            self.export_report_to_path(save_path)

    def shutdown(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        try:
            self._temp_dir.cleanup()
        except Exception:
            pass
