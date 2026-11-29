"""Robustness benchmark suite (JPEG, Resize, H.264 CRF), round-trip evaluator & plots."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")  # Non-interactive backend safe for headless/UI threads.
import matplotlib.pyplot as plt  # noqa: E402

from .protection_score import compute_ssim, map_similarity_to_protection
from .recognizer import VictimRecognizer


@dataclass(slots=True)
class RobustnessConfig:
    """Degradation sweep levels for robustness evaluation."""

    jpeg_qualities: Tuple[int, ...] = (95, 85, 75, 60, 45, 30)
    resize_scales: Tuple[float, ...] = (1.0, 0.75, 0.5, 0.35, 0.25)
    h264_crfs: Tuple[int, ...] = (18, 23, 28, 34, 40)


@dataclass(slots=True)
class RoundTripResult:
    """Before vs. after real-world messaging compression comparison."""

    clean_path: str
    cloaked_path: str
    roundtrip_path: str
    before_facenet_similarity: Optional[float]
    before_protection_score: Optional[float]
    before_is_protected: Optional[bool]
    roundtrip_facenet_similarity: Optional[float]
    roundtrip_protection_score: Optional[float]
    roundtrip_is_protected: Optional[bool]
    cloaked_ssim: float
    roundtrip_ssim: float
    before_arcface_similarity: Optional[float] = None
    roundtrip_arcface_similarity: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def apply_jpeg_compression(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    """Compress and decode ``image_bgr`` in memory using Pillow JPEG."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality), subsampling="4:2:0")
    buf.seek(0)
    decoded_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(decoded_rgb, cv2.COLOR_RGB2BGR)


def apply_resize_degradation(image_bgr: np.ndarray, scale: float) -> np.ndarray:
    """Downscale by ``scale`` and upscale back to original dimensions."""
    if scale >= 0.999:
        return image_bgr.copy()
    h, w = image_bgr.shape[:2]
    new_w = max(8, int(round(w * scale)))
    new_h = max(8, int(round(h * scale)))
    down = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_gaussian_blur(
    image_bgr: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0.85,
) -> np.ndarray:
    """Apply mild Gaussian blur simulating webcam softness / denoising."""
    k = max(3, int(kernel_size) | 1)
    return cv2.GaussianBlur(image_bgr, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))


def apply_lighting_jitter(
    image_bgr: np.ndarray,
    alpha: float = 1.12,
    beta: float = 14.0,
) -> np.ndarray:
    """Apply mild brightness/contrast shift simulating indoor lighting variation."""
    shifted = image_bgr.astype(np.float32) * float(alpha) + float(beta)
    return np.clip(np.round(shifted), 0, 255).astype(np.uint8)


def apply_h264_crf(
    image_bgr: np.ndarray,
    crf: int,
    ffmpeg_bin: Optional[str] = None,
) -> np.ndarray:
    """Encode ``image_bgr`` as H.264 MP4 at ``crf`` via ffmpeg and decode back."""
    exe = ffmpeg_bin if ffmpeg_bin is not None else shutil.which("ffmpeg")
    if exe is None:
        raise FileNotFoundError("ffmpeg executable not found on PATH.")

    orig_h, orig_w = image_bgr.shape[:2]
    # yuv420p requires even width and height.
    even_w = orig_w if orig_w % 2 == 0 else orig_w + 1
    even_h = orig_h if orig_h % 2 == 0 else orig_h + 1
    src_img = (
        image_bgr
        if (even_w == orig_w and even_h == orig_h)
        else cv2.copyMakeBorder(image_bgr, 0, even_h - orig_h, 0, even_w - orig_w, cv2.BORDER_REPLICATE)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_png = tmp / "in.png"
        out_mp4 = tmp / "clip.mp4"
        out_png = tmp / "out.png"

        cv2.imwrite(str(in_png), src_img)

        encode_cmd = [
            exe,
            "-y",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(in_png),
            "-t",
            "0.2",
            "-r",
            "25",
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        subprocess.run(encode_cmd, check=True, capture_output=True, text=True)

        decode_cmd = [
            exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(out_mp4),
            "-frames:v",
            "1",
            str(out_png),
        ]
        subprocess.run(decode_cmd, check=True, capture_output=True, text=True)

        decoded = cv2.imread(str(out_png))
        if decoded is None:
            raise RuntimeError(f"ffmpeg decoded output could not be read for CRF={crf}.")

        return decoded[:orig_h, :orig_w]


def plot_robustness_curves(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    threshold: float = 0.60,
    ffmpeg_skipped: bool = False,
) -> Path:
    """Generate a clean 3-panel robustness plot (JPEG, Resize, H.264 CRF)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    specs = [
        ("jpeg", "JPEG Quality (Q)", "JPEG Compression Robustness", True),
        ("resize", "Scale Factor", "Resolution / Resize Robustness", True),
        ("h264_crf", "H.264 CRF (higher = heavier)", "Video Compression (H.264 CRF)", False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)

    for ax, (key, xlabel, title, invert_x) in zip(axes, specs):
        sub = df[df["transform"] == key].copy()
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)

        if sub.empty or sub["status"].iloc[0] != "ok":
            msg = (
                "Skipped (ffmpeg not found on PATH)\nInstall via: winget install Gyan.FFmpeg"
                if key == "h264_crf" and ffmpeg_skipped
                else "No data available"
            )
            ax.text(
                0.5,
                0.5,
                msg,
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9.5,
                color="#555555",
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f4f4f4", "edgecolor": "#cccccc"},
            )
            ax.set_ylim(0, 105)
            continue

        x = sub["level"].astype(float).tolist()
        asr_pct = (sub["attack_success_rate"].astype(float) * 100.0).tolist()
        cos_sim = sub["mean_cosine_similarity"].astype(float).tolist()

        ln1 = ax.plot(
            x,
            asr_pct,
            marker="o",
            linewidth=2.2,
            color="#1f77b4",
            label="Attack Success Rate (%)",
        )
        ax.set_ylabel("Attack Success Rate (%)", color="#1f77b4", fontsize=9.5)
        ax.set_ylim(-5, 108)
        ax.tick_params(axis="y", labelcolor="#1f77b4")

        ax2 = ax.twinx()
        ln2 = ax2.plot(
            x,
            cos_sim,
            marker="s",
            linestyle="--",
            linewidth=2.0,
            color="#d62728",
            label="Mean Cosine Similarity",
        )
        ln3 = ax2.axhline(
            threshold,
            color="#444444",
            linestyle=":",
            linewidth=1.3,
            label=f"Threshold ({threshold:.2f})",
        )
        ax2.set_ylabel("Cosine Similarity", color="#d62728", fontsize=9.5)
        ax2.set_ylim(-0.2, 1.05)
        ax2.tick_params(axis="y", labelcolor="#d62728")

        if invert_x:
            ax.invert_xaxis()

        lines = ln1 + ln2 + [ln3]
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="lower left", fontsize=7.8, framealpha=0.9)

    fig.suptitle("Face-Cloak Robustness Across Real-World Channel Degradations", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_stress_test_chart(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    threshold: float = 0.60,
) -> Path:
    """Render a dark-themed Cosine Similarity vs. Degradation chart (``robustness_curve.png``)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=160, facecolor="#121212")
    ax.set_facecolor("#1a1a1a")

    labels = df["degradation"].astype(str).tolist()
    sims = df["cosine_similarity"].astype(float).tolist()
    x = np.arange(len(labels))

    colors = ["#00e676" if (not np.isnan(s) and s < threshold) else "#ff1744" for s in sims]
    bars = ax.bar(x, [0.0 if np.isnan(s) else s for s in sims], color=colors, width=0.58, alpha=0.88, zorder=3)
    ax.plot(x, sims, color="#80d8ff", marker="o", linewidth=1.8, markersize=5, zorder=4, label="Cosine Similarity")
    ax.axhline(
        threshold,
        color="#ffea00",
        linestyle="--",
        linewidth=1.6,
        zorder=5,
        label=f"Match Threshold ({threshold:.2f})",
    )

    for bar, val in zip(bars, sims):
        if not np.isnan(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(0.02, val) + 0.025,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                color="#f0f0f0",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", color="#d0d0d0", fontsize=8.8)
    ax.set_ylabel("Cosine Similarity (lower = better protection)", color="#f0f0f0", fontsize=10)
    ax.set_title(
        "Face-Cloak Platform Degradation Stress-Test (Cosine Similarity vs. Channel)",
        color="#00e676",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0.0, 1.12)
    ax.tick_params(axis="y", colors="#d0d0d0")
    ax.grid(axis="y", linestyle="--", color="#2f2f2f", alpha=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#333333")

    ax.legend(loc="upper right", facecolor="#1f1f1f", edgecolor="#3a3a3a", labelcolor="#f0f0f0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


class RobustnessEvaluator:
    """Evaluates adversarial cloak survival under JPEG, resize, and H.264 sweeps."""

    def __init__(
        self,
        recognizer: VictimRecognizer,
        config: Optional[RobustnessConfig] = None,
    ) -> None:
        self.recognizer = recognizer
        self.config = config if config is not None else RobustnessConfig()

    def _eval_transform_level(
        self,
        pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
        transform_name: str,
        level: Union[int, float],
        degrade_fn: Any,
        detect_face: bool = True,
    ) -> Dict[str, Any]:
        fn_sims: List[float] = []
        fn_asrs: List[float] = []
        prot_scores: List[float] = []
        ssims: List[float] = []
        af_sims: List[float] = []
        af_asrs: List[float] = []

        for clean_bgr, cloaked_bgr in pairs:
            degraded_bgr = degrade_fn(cloaked_bgr)
            res = self.recognizer.compare_images(clean_bgr, degraded_bgr, detect_face=detect_face)
            if res.facenet_similarity is not None and res.facenet_match is not None:
                fn_sims.append(res.facenet_similarity)
                fn_asrs.append(0.0 if res.facenet_match else 1.0)
                prot_scores.append(
                    map_similarity_to_protection(
                        res.facenet_similarity, threshold=self.recognizer.facenet_threshold
                    )
                )
            ssims.append(compute_ssim(clean_bgr, degraded_bgr))

            if res.arcface_similarity is not None and res.arcface_match is not None:
                af_sims.append(res.arcface_similarity)
                af_asrs.append(0.0 if res.arcface_match else 1.0)

        return {
            "transform": transform_name,
            "level": level,
            "status": "ok",
            "num_samples": len(fn_sims),
            "mean_cosine_similarity": float(np.mean(fn_sims)) if fn_sims else float("nan"),
            "std_cosine_similarity": float(np.std(fn_sims)) if fn_sims else float("nan"),
            "attack_success_rate": float(np.mean(fn_asrs)) if fn_asrs else float("nan"),
            "mean_protection_score": float(np.mean(prot_scores)) if prot_scores else float("nan"),
            "mean_ssim": float(np.mean(ssims)) if ssims else float("nan"),
            "arcface_mean_similarity": float(np.mean(af_sims)) if af_sims else None,
            "arcface_asr": float(np.mean(af_asrs)) if af_asrs else None,
            "threshold": self.recognizer.facenet_threshold,
        }

    def run_sweep(
        self,
        pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
        output_dir: Union[str, Path],
        detect_face: bool = True,
        include_h264: bool = True,
    ) -> Tuple[pd.DataFrame, Path, Path]:
        """Run JPEG, resize, and H.264 CRF sweeps; save CSV and robustness_curves.png."""
        if not pairs:
            raise ValueError("pairs must contain at least one (clean_bgr, cloaked_bgr) tuple.")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        rows: List[Dict[str, Any]] = []

        # 1. JPEG Quality sweep
        for q in self.config.jpeg_qualities:
            rows.append(
                self._eval_transform_level(
                    pairs,
                    "jpeg",
                    q,
                    lambda img, q_val=q: apply_jpeg_compression(img, q_val),
                    detect_face=detect_face,
                )
            )

        # 2. Resize scale sweep
        for s in self.config.resize_scales:
            rows.append(
                self._eval_transform_level(
                    pairs,
                    "resize",
                    s,
                    lambda img, scale_val=s: apply_resize_degradation(img, scale_val),
                    detect_face=detect_face,
                )
            )

        # 3. H.264 CRF sweep via ffmpeg
        ffmpeg_skipped = False
        if include_h264:
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                ffmpeg_skipped = True
                print(
                    "[Warning] 'ffmpeg' not found on PATH — skipping H.264 CRF sweep.\n"
                    "  To enable H.264 video compression tests on Windows, install ffmpeg via:\n"
                    "    winget install Gyan.FFmpeg\n"
                    "  and reopen your terminal."
                )
                for crf in self.config.h264_crfs:
                    rows.append(
                        {
                            "transform": "h264_crf",
                            "level": crf,
                            "status": "skipped_no_ffmpeg",
                            "num_samples": 0,
                            "mean_cosine_similarity": float("nan"),
                            "std_cosine_similarity": float("nan"),
                            "attack_success_rate": float("nan"),
                            "mean_protection_score": float("nan"),
                            "mean_ssim": float("nan"),
                            "arcface_mean_similarity": None,
                            "arcface_asr": None,
                            "threshold": self.recognizer.facenet_threshold,
                        }
                    )
            else:
                for crf in self.config.h264_crfs:
                    rows.append(
                        self._eval_transform_level(
                            pairs,
                            "h264_crf",
                            crf,
                            lambda img, crf_val=crf, exe=ffmpeg_bin: apply_h264_crf(
                                img, crf_val, ffmpeg_bin=exe
                            ),
                            detect_face=detect_face,
                        )
                    )

        df = pd.DataFrame(rows)
        csv_path = out_dir / "robustness_results.csv"
        df.to_csv(csv_path, index=False)

        plot_path = plot_robustness_curves(
            df,
            out_dir / "robustness_curves.png",
            threshold=self.recognizer.facenet_threshold,
            ffmpeg_skipped=ffmpeg_skipped,
        )
        return df, csv_path, plot_path

    def evaluate_roundtrip(
        self,
        clean_path: Union[str, Path],
        cloaked_path: Union[str, Path],
        roundtrip_path: Union[str, Path],
        detect_face: bool = True,
    ) -> RoundTripResult:
        """Compare clean vs. cloaked (before app upload) and clean vs. round-trip (after)."""
        c_path, k_path, r_path = Path(clean_path), Path(cloaked_path), Path(roundtrip_path)
        for p in (c_path, k_path, r_path):
            if not p.exists():
                raise FileNotFoundError(f"Image file not found: {p}")

        clean_bgr = cv2.imread(str(c_path))
        cloaked_bgr = cv2.imread(str(k_path))
        roundtrip_bgr = cv2.imread(str(r_path))
        if clean_bgr is None or cloaked_bgr is None or roundtrip_bgr is None:
            raise RuntimeError("Failed to decode one or more input images via OpenCV.")

        before = self.recognizer.compare_images(clean_bgr, cloaked_bgr, detect_face=detect_face)
        after = self.recognizer.compare_images(clean_bgr, roundtrip_bgr, detect_face=detect_face)

        thr = self.recognizer.facenet_threshold
        before_prot = (
            map_similarity_to_protection(before.facenet_similarity, threshold=thr)
            if before.facenet_similarity is not None
            else None
        )
        after_prot = (
            map_similarity_to_protection(after.facenet_similarity, threshold=thr)
            if after.facenet_similarity is not None
            else None
        )

        return RoundTripResult(
            clean_path=str(c_path),
            cloaked_path=str(k_path),
            roundtrip_path=str(r_path),
            before_facenet_similarity=before.facenet_similarity,
            before_protection_score=before_prot,
            before_is_protected=(
                not before.facenet_match if before.facenet_match is not None else None
            ),
            roundtrip_facenet_similarity=after.facenet_similarity,
            roundtrip_protection_score=after_prot,
            roundtrip_is_protected=(
                not after.facenet_match if after.facenet_match is not None else None
            ),
            cloaked_ssim=compute_ssim(clean_bgr, cloaked_bgr),
            roundtrip_ssim=compute_ssim(clean_bgr, roundtrip_bgr),
            before_arcface_similarity=before.arcface_similarity,
            roundtrip_arcface_similarity=after.arcface_similarity,
        )

    def run_stress_test(
        self,
        clean_bgr: np.ndarray,
        cloaked_bgr: np.ndarray,
        output_dir: Union[str, Path],
        detect_face: bool = True,
        recognizers: Tuple[str, ...] = ("facenet",),
        target_bgr: Optional[np.ndarray] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any], Path, Path, Path]:
        """Run platform degradation stress-test and export CSV, JSON, and ``robustness_curve.png``."""
        from .report_generator import compute_optional_lpips

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        conditions: List[Tuple[str, Any]] = [
            ("Baseline (Cloaked)", lambda img: img.copy()),
            ("JPEG Q=95", lambda img: apply_jpeg_compression(img, 95)),
            ("JPEG Q=75", lambda img: apply_jpeg_compression(img, 75)),
            ("JPEG Q=50", lambda img: apply_jpeg_compression(img, 50)),
            ("JPEG Q=30", lambda img: apply_jpeg_compression(img, 30)),
            ("Resize 50%", lambda img: apply_resize_degradation(img, 0.50)),
            ("Resize 35%", lambda img: apply_resize_degradation(img, 0.35)),
            ("Gaussian Blur", lambda img: apply_gaussian_blur(img, kernel_size=5, sigma=0.85)),
            ("Brightness/Contrast", lambda img: apply_lighting_jitter(img, alpha=1.12, beta=14.0)),
        ]

        thr = self.recognizer.facenet_threshold
        rows: List[Dict[str, Any]] = []
        for label, fn in conditions:
            degraded = fn(cloaked_bgr)
            cmp_res = self.recognizer.compare_images(clean_bgr, degraded, detect_face=detect_face)
            sim = cmp_res.facenet_similarity
            prot = map_similarity_to_protection(sim, threshold=thr) if sim is not None else None
            is_prot = bool(sim < thr) if sim is not None else False
            ssim_val = compute_ssim(clean_bgr, degraded)
            rows.append(
                {
                    "degradation": label,
                    "cosine_similarity": sim,
                    "protection_score": prot,
                    "ssim": ssim_val,
                    "is_protected": is_prot,
                    "arcface_similarity": cmp_res.arcface_similarity,
                }
            )

        df = pd.DataFrame(rows)
        csv_path = out_dir / "stress_test_results.csv"
        df.to_csv(csv_path, index=False)

        valid_prot = [bool(r["is_protected"]) for r in rows[1:] if r["cosine_similarity"] is not None]
        survival_rate = (sum(1 for v in valid_prot if v) / len(valid_prot) * 100.0) if valid_prot else 0.0

        transfer_results = [
            r.to_dict()
            for r in self.recognizer.evaluate_transferability(
                clean_bgr,
                cloaked_bgr,
                recognizers=recognizers,
                detect_face=detect_face,
            )
        ]

        targeted_dict: Optional[Dict[str, Any]] = None
        if target_bgr is not None:
            targeted_dict = self.recognizer.evaluate_targeted(
                clean_bgr, cloaked_bgr, target_bgr, detect_face=detect_face
            ).to_dict()

        base_row = rows[0]
        summary: Dict[str, Any] = {
            "clean_cosine_similarity": 1.0,
            "cloaked_cosine_similarity": base_row["cosine_similarity"],
            "protection_score": base_row["protection_score"],
            "ssim": base_row["ssim"],
            "lpips": compute_optional_lpips(clean_bgr, cloaked_bgr),
            "stress_test_survival_rate": float(survival_rate),
            "threshold": float(thr),
            "transferability": transfer_results,
            "targeted": targeted_dict,
            "conditions": rows,
        }

        json_path = out_dir / "stress_test_results.json"
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        plot_path = plot_stress_test_chart(df, out_dir / "robustness_curve.png", threshold=thr)
        return df, summary, csv_path, json_path, plot_path
