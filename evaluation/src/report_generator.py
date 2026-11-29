"""Presentation-ready evaluation report generator (Markdown + optional HTML)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd


def compute_optional_lpips(clean_bgr: np.ndarray, cloaked_bgr: np.ndarray) -> Optional[float]:
    """Compute AlexNet LPIPS distance in [0, 1+] when ``lpips`` & ``torch`` are installed."""
    try:
        import lpips
        import torch
    except ImportError:
        return None

    try:
        c_rgb = cv2.cvtColor(
            cv2.resize(clean_bgr, (160, 160), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        k_rgb = cv2.cvtColor(
            cv2.resize(cloaked_bgr, (160, 160), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        t_clean = (
            torch.from_numpy(c_rgb.astype(np.float32) / 127.5 - 1.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        t_cloak = (
            torch.from_numpy(k_rgb.astype(np.float32) / 127.5 - 1.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        model = lpips.LPIPS(net="alex", verbose=False).eval()
        with torch.no_grad():
            return float(model(t_cloak, t_clean).mean().item())
    except Exception:
        return None


def _fmt(val: Optional[float], fmt: str = ".4f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def generate_evaluation_report(
    output_dir: Union[str, Path],
    summary: Dict[str, Any],
    stress_df: Optional[pd.DataFrame] = None,
    transfer_results: Optional[Sequence[Dict[str, Any]]] = None,
    targeted_result: Optional[Dict[str, Any]] = None,
    chart_path: Optional[Union[str, Path]] = None,
    export_html: bool = True,
) -> Tuple[Path, Optional[Path]]:
    """Compile benchmark metrics and stress-test curves into ``evaluation_report.md`` (+ ``.html``)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_sim = summary.get("clean_cosine_similarity", 1.0)
    cloaked_sim = summary.get("cloaked_cosine_similarity")
    prot_score = summary.get("protection_score")
    ssim_val = summary.get("ssim")
    lpips_val = summary.get("lpips")
    survival_rate = summary.get("stress_test_survival_rate")
    threshold = summary.get("threshold", 0.60)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = [
        "# Face-Cloak Evaluation Benchmark Report",
        "",
        f"_Generated: {timestamp}_",
        "",
        "## 1. Executive Summary",
        "",
        "| Metric | Value | Notes |",
        "|---|---|---|",
        f"| **Clean Cosine Similarity** | `{_fmt(clean_sim)}` | Uncloaked baseline identity match |",
        f"| **Cloaked Cosine Similarity** | `{_fmt(cloaked_sim)}` | Match threshold = `{threshold:.2f}` |",
        f"| **Protection Score (%)** | `{_fmt(prot_score, '.1f', '%')}` | Higher = stronger identity evasion |",
        f"| **Perceptual Quality (SSIM)** | `{_fmt(ssim_val)}` | 1.0000 = visually identical |",
        f"| **Perceptual Distance (LPIPS)** | `{_fmt(lpips_val)}` | Lower = less perceptible change |",
        f"| **Stress-Test Survival Rate** | `{_fmt(survival_rate, '.1f', '%')}` | Fraction of degradations remaining below threshold |",
        "",
    ]

    if transfer_results:
        lines.extend(
            [
                "## 2. Cross-Model Transferability",
                "",
                "| Recognizer | Status | Clean Sim | Cloaked Sim | Protection Score | Protected |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for row in transfer_results:
            prot_flag = (
                "Yes"
                if row.get("is_protected") is True
                else ("No" if row.get("is_protected") is False else "N/A")
            )
            lines.append(
                f"| {row.get('recognizer', 'Unknown')} | {row.get('status', 'ok')} | "
                f"{_fmt(row.get('clean_similarity'))} | "
                f"{_fmt(row.get('cloaked_similarity'))} | "
                f"{_fmt(row.get('protection_score'), '.1f', '%')} | "
                f"{prot_flag} |"
            )
        lines.append("")

    if targeted_result:
        lines.extend(
            [
                "## 3. Targeted Identity Cloaking",
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| **Source Clean Similarity** | `{_fmt(targeted_result.get('source_clean_similarity'))}` |",
                f"| **Source Cloaked Similarity** | `{_fmt(targeted_result.get('source_cloaked_similarity'))}` |",
                f"| **Source Evasion Drop** | `{_fmt(targeted_result.get('source_evasion_drop'))}` |",
                f"| **Target Decoy Clean Similarity** | `{_fmt(targeted_result.get('target_clean_similarity'))}` |",
                f"| **Target Decoy Cloaked Similarity** | `{_fmt(targeted_result.get('target_cloaked_similarity'))}` |",
                f"| **Target Alignment Gain** | `{_fmt(targeted_result.get('target_alignment_gain'))}` |",
                "",
            ]
        )

    if stress_df is not None and not stress_df.empty:
        lines.extend(
            [
                "## 4. Platform Compression & Degradation Stress-Test",
                "",
                "| Condition | Cosine Similarity | Protection Score (%) | SSIM | Protected |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for _, r in stress_df.iterrows():
            prot_str = "PASS" if bool(r.get("is_protected", False)) else "FAIL"
            lines.append(
                f"| {r['degradation']} | {_fmt(r.get('cosine_similarity'))} | "
                f"{_fmt(r.get('protection_score'), '.1f', '%')} | "
                f"{_fmt(r.get('ssim'))} | {prot_str} |"
            )
        lines.append("")

    chart_rel: Optional[str] = None
    if chart_path is not None:
        cp = Path(chart_path)
        if cp.is_file():
            chart_rel = cp.name if cp.parent.resolve() == out_dir.resolve() else str(cp)
            lines.extend(
                [
                    "## 5. Robustness Curve",
                    "",
                    f"![Cosine Similarity vs. Platform Degradation]({chart_rel})",
                    "",
                ]
            )

    md_path = out_dir / "evaluation_report.md"
    md_text = "\n".join(lines)
    md_path.write_text(md_text, encoding="utf-8")

    html_path: Optional[Path] = None
    if export_html:
        html_path = out_dir / "evaluation_report.html"
        html_rows = ""
        if stress_df is not None and not stress_df.empty:
            for _, r in stress_df.iterrows():
                badge_cls = "pass" if bool(r.get("is_protected", False)) else "fail"
                badge_txt = "PROTECTED" if bool(r.get("is_protected", False)) else "EXPOSED"
                html_rows += (
                    f"<tr><td>{r['degradation']}</td>"
                    f"<td>{_fmt(r.get('cosine_similarity'))}</td>"
                    f"<td>{_fmt(r.get('protection_score'), '.1f', '%')}</td>"
                    f"<td>{_fmt(r.get('ssim'))}</td>"
                    f"<td class='{badge_cls}'>{badge_txt}</td></tr>\n"
                )
        img_block = (
            f"<h2>Robustness Curve</h2><img src='{chart_rel}' style='max-width:100%;border-radius:8px;'/>"
            if chart_rel
            else ""
        )
        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Face-Cloak Evaluation Report</title>
<style>
  body {{ background:#121212; color:#f0f0f0; font-family:Segoe UI,Inter,sans-serif; max-width:960px; margin:32px auto; padding:0 16px; }}
  h1,h2 {{ color:#00e676; }}
  table {{ width:100%; border-collapse:collapse; margin:16px 0; background:#1a1a1a; border-radius:8px; overflow:hidden; }}
  th,td {{ padding:10px 12px; border-bottom:1px solid #2c2c2c; text-align:left; }}
  th {{ color:#9e9e9e; font-size:12px; text-transform:uppercase; }}
  .pass {{ color:#00e676; font-weight:bold; }}
  .fail {{ color:#ff1744; font-weight:bold; }}
</style>
</head>
<body>
  <h1>Face-Cloak Evaluation Benchmark Report</h1>
  <p>Generated: {timestamp}</p>
  <h2>Executive Summary</h2>
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Clean Cosine Similarity</td><td>{_fmt(clean_sim)}</td></tr>
    <tr><td>Cloaked Cosine Similarity</td><td>{_fmt(cloaked_sim)}</td></tr>
    <tr><td>Protection Score (%)</td><td>{_fmt(prot_score, '.1f', '%')}</td></tr>
    <tr><td>Perceptual Quality (SSIM)</td><td>{_fmt(ssim_val)}</td></tr>
    <tr><td>Perceptual Distance (LPIPS)</td><td>{_fmt(lpips_val)}</td></tr>
    <tr><td>Stress-Test Survival Rate</td><td>{_fmt(survival_rate, '.1f', '%')}</td></tr>
  </table>
  <h2>Stress-Test Breakdown</h2>
  <table>
    <tr><th>Condition</th><th>Cosine Similarity</th><th>Protection Score</th><th>SSIM</th><th>Status</th></tr>
    {html_rows}
  </table>
  {img_block}
</body>
</html>
"""
        html_path.write_text(html_doc, encoding="utf-8")

    return md_path, html_path
