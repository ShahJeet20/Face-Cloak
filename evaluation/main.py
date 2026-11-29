"""CLI entry point for Face-Cloak Evaluation (compare, robustness, roundtrip, cloak-photo, clipboard)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.clipboard_cloaker import cloak_clipboard_once, watch_clipboard
from src.protection_score import compute_ssim, map_similarity_to_protection
from src.recognizer import IMAGE_EXTENSIONS, VictimRecognizer, resolve_device
from src.report_generator import compute_optional_lpips, generate_evaluation_report
from src.robustness import RobustnessEvaluator
from src.upload_cloaker import cloak_uploaded_photo

EVAL_DIR = Path(__file__).resolve().parent


def _generate_synthetic_face_pairs(
    recognizer: VictimRecognizer,
    count: int = 4,
    eps: float = 16.0 / 255.0,
    steps: int = 18,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate synthetic 160x160 face images and optimize a quick test perturbation."""
    rng = np.random.default_rng(seed)
    coords = np.linspace(-1.0, 1.0, 160, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    clean_bgr_list: List[np.ndarray] = []
    clean_tensors: List[torch.Tensor] = []

    for _ in range(count):
        dx = float(rng.uniform(-0.08, 0.08))
        dy = float(rng.uniform(-0.06, 0.06))
        gain = float(rng.uniform(0.9, 1.1))
        x = xx - dx
        y = yy - dy

        head = np.exp(-((x / 0.52) ** 2 + (y / 0.68) ** 2) * 2.2)
        eye_l = np.exp(-(((x + 0.20) / 0.09) ** 2 + ((y + 0.16) / 0.06) ** 2) * 3.0)
        eye_r = np.exp(-(((x - 0.20) / 0.09) ** 2 + ((y + 0.16) / 0.06) ** 2) * 3.0)
        mouth = np.exp(-((x / 0.18) ** 2 + ((y - 0.30) / 0.06) ** 2) * 3.0)

        r = np.clip(0.18 + 0.65 * head - 0.35 * (eye_l + eye_r) - 0.20 * mouth, 0.0, 1.0)
        g = np.clip(0.15 + 0.52 * head - 0.35 * (eye_l + eye_r) - 0.28 * mouth, 0.0, 1.0)
        b = np.clip(0.14 + 0.44 * head - 0.30 * (eye_l + eye_r) - 0.25 * mouth, 0.0, 1.0)

        rgb_01 = np.clip(np.stack([r, g, b], axis=-1) * gain, 0.0, 1.0).astype(np.float32)
        rgb_u8 = np.clip(np.round(rgb_01 * 255.0), 0, 255).astype(np.uint8)
        clean_bgr_list.append(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))
        clean_tensors.append(torch.from_numpy(rgb_01).permute(2, 0, 1))

    # Run a fast differentiable PGD loop against FaceNet so synthetic curves reflect real evasion.
    device = recognizer.device
    batch = torch.stack(clean_tensors, dim=0).to(device)
    backbone = recognizer.facenet.backbone

    with torch.no_grad():
        clean_std = (batch * 255.0 - 127.5) / 128.0
        clean_emb = torch.nn.functional.normalize(backbone(clean_std), p=2, dim=1)
        centroid = torch.nn.functional.normalize(clean_emb.mean(dim=0, keepdim=True), p=2, dim=1)

    torch.manual_seed(seed)
    delta = torch.zeros((1, 3, 160, 160), device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.01)

    for _ in range(steps):
        opt.zero_grad()
        cloaked_01 = torch.clamp(batch + delta, 0.0, 1.0)
        cloaked_std = (cloaked_01 * 255.0 - 127.5) / 128.0
        emb = torch.nn.functional.normalize(backbone(cloaked_std), p=2, dim=1)
        loss = (emb * centroid).sum(dim=1).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        cloaked_batch = torch.clamp(batch + delta, 0.0, 1.0).cpu().permute(0, 2, 3, 1).numpy()
    for clean_bgr, cloak_rgb_01 in zip(clean_bgr_list, cloaked_batch):
        cloak_rgb_u8 = np.clip(np.round(cloak_rgb_01 * 255.0), 0, 255).astype(np.uint8)
        pairs.append((clean_bgr, cv2.cvtColor(cloak_rgb_u8, cv2.COLOR_RGB2BGR)))

    return pairs


def _apply_perturbation_fallback(
    image_bgr: np.ndarray,
    perturbation_path: Path,
    strength: float = 1.0,
) -> np.ndarray:
    """Use Person 2's cloak_image if available on repo root, else clean local blend."""
    repo_root = EVAL_DIR.parent
    if (repo_root / "ml_core").is_dir() and str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from ml_core.src.optimizer import cloak_image

        return cloak_image(image_bgr, perturbation_path, strength=strength)
    except Exception:
        pert_rgb = np.load(perturbation_path, allow_pickle=False).astype(np.float32)
        pert_bgr = pert_rgb[:, :, ::-1]
        resized = cv2.resize(
            pert_bgr, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        scale_255 = 16.0 * float(strength)
        blended = np.clip(image_bgr.astype(np.float32) + resized * scale_255, 0, 255)
        return blended.astype(np.uint8)


def _load_pairs_from_dirs(
    clean_dir: Path,
    cloaked_dir: Optional[Path],
    perturbation_path: Optional[Path],
    strength: float,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if not clean_dir.is_dir():
        raise FileNotFoundError(f"Clean directory not found: {clean_dir}")

    clean_files = sorted(
        p for p in clean_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not clean_files:
        raise FileNotFoundError(f"No images found in {clean_dir}")

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    if cloaked_dir is not None:
        if not cloaked_dir.is_dir():
            raise FileNotFoundError(f"Cloaked directory not found: {cloaked_dir}")
        cloak_map = {
            p.stem: p
            for p in cloaked_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        }
        for cp in clean_files:
            kp = cloak_map.get(cp.stem)
            if kp is None:
                continue
            c_img = cv2.imread(str(cp))
            k_img = cv2.imread(str(kp))
            if c_img is not None and k_img is not None:
                pairs.append((c_img, k_img))
    elif perturbation_path is not None:
        for cp in clean_files:
            c_img = cv2.imread(str(cp))
            if c_img is not None:
                k_img = _apply_perturbation_fallback(c_img, perturbation_path, strength=strength)
                pairs.append((c_img, k_img))
    else:
        raise ValueError("Provide either '--cloaked-dir', '--perturbation', or '--synthetic'.")

    if not pairs:
        raise RuntimeError("No valid clean/cloaked image pairs could be loaded.")
    return pairs


def _cmd_compare(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    recognizer = VictimRecognizer(
        facenet_threshold=args.facenet_threshold,
        arcface_threshold=args.arcface_threshold,
        enable_arcface=not args.no_arcface,
        device=device,
    )

    clean_p: Path = args.clean
    cloak_p: Path = args.cloaked
    detect_face = not args.no_align

    if clean_p.is_dir() and cloak_p.is_dir():
        df = recognizer.compare_folders(clean_p, cloak_p, detect_face=detect_face)
        print(df.to_string(index=False))
        valid = df["facenet_similarity"].dropna()
        if not valid.empty:
            asr = float((~df["facenet_match"].dropna().astype(bool)).mean() * 100.0)
            print(
                f"\nSummary ({len(valid)} pairs): FaceNet Mean Sim = {valid.mean():.4f} | "
                f"ASR = {asr:.1f}% (threshold={recognizer.facenet_threshold:.2f})"
            )
        return 0

    if not clean_p.is_file() or not cloak_p.is_file():
        raise FileNotFoundError("Both --clean and --cloaked must be valid files or both directories.")

    c_img = cv2.imread(str(clean_p))
    k_img = cv2.imread(str(cloak_p))
    if c_img is None or k_img is None:
        raise RuntimeError("Failed to read input image(s).")

    res = recognizer.compare_images(c_img, k_img, detect_face=detect_face)
    ssim_val = compute_ssim(c_img, k_img)

    print("Pair Evaluation:")
    if res.facenet_similarity is not None:
        prot = map_similarity_to_protection(res.facenet_similarity, recognizer.facenet_threshold)
        print(
            f"  FaceNet Similarity:  {res.facenet_similarity:.4f} "
            f"(match={res.facenet_match}, threshold={res.facenet_threshold:.2f})"
        )
        print(f"  Protection Score:    {prot:.1f}%")
    else:
        print("  FaceNet Similarity:  N/A (face not detected)")

    if res.arcface_similarity is not None:
        print(
            f"  ArcFace Similarity:  {res.arcface_similarity:.4f} "
            f"(match={res.arcface_match}, threshold={res.arcface_threshold:.2f})"
        )
    print(f"  SSIM:                {ssim_val:.4f}")

    recognizers = tuple(getattr(args, "recognizers", ("facenet",)))
    transfer_dicts = [
        r.to_dict()
        for r in recognizer.evaluate_transferability(
            c_img, k_img, recognizers=recognizers, detect_face=detect_face
        )
    ]
    if len(recognizers) > 1 or any(t["recognizer"] != "FaceNet" for t in transfer_dicts):
        print("\nCross-Model Transferability:")
        for t in transfer_dicts:
            print(
                f"  - {t['recognizer']:<12} status={t['status']} | clean={t['clean_similarity']} | "
                f"cloaked={t['cloaked_similarity']} | protection={t['protection_score']}"
            )

    target_dict = None
    if getattr(args, "target_image", None) is not None:
        t_img = cv2.imread(str(args.target_image))
        if t_img is None:
            raise FileNotFoundError(f"Failed to read --target-image: {args.target_image}")
        t_res = recognizer.evaluate_targeted(c_img, k_img, t_img, detect_face=detect_face)
        target_dict = t_res.to_dict()
        print("\nTargeted Identity Evaluation:")
        print(
            f"  Source Evasion:      {t_res.source_clean_similarity} -> "
            f"{t_res.source_cloaked_similarity} (drop={t_res.source_evasion_drop})"
        )
        print(
            f"  Target Alignment:    {t_res.target_clean_similarity} -> "
            f"{t_res.target_cloaked_similarity} (gain={t_res.target_alignment_gain})"
        )

    if getattr(args, "stress_test", False):
        evaluator = RobustnessEvaluator(recognizer=recognizer)
        t_img_arg = (
            cv2.imread(str(args.target_image))
            if getattr(args, "target_image", None) is not None
            else None
        )
        df, summary, csv_p, json_p, plot_p = evaluator.run_stress_test(
            c_img,
            k_img,
            output_dir=args.output_dir,
            detect_face=detect_face,
            recognizers=recognizers,
            target_bgr=t_img_arg,
        )
        print("\nStress-Test Breakdown:")
        print(df[["degradation", "cosine_similarity", "protection_score", "ssim", "is_protected"]].to_string(index=False))
        print(f"Saved CSV:   {csv_p}")
        print(f"Saved JSON:  {json_p}")
        print(f"Saved Chart: {plot_p}")
        if getattr(args, "report", False):
            md_p, html_p = generate_evaluation_report(
                args.output_dir,
                summary,
                stress_df=df,
                transfer_results=summary.get("transferability"),
                targeted_result=summary.get("targeted"),
                chart_path=plot_p,
            )
            print(f"Saved Report: {md_p} (+ {html_p})")
    elif getattr(args, "report", False):
        summary = {
            "clean_cosine_similarity": 1.0,
            "cloaked_cosine_similarity": res.facenet_similarity,
            "protection_score": (
                map_similarity_to_protection(res.facenet_similarity, recognizer.facenet_threshold)
                if res.facenet_similarity is not None
                else None
            ),
            "ssim": ssim_val,
            "lpips": compute_optional_lpips(c_img, k_img),
            "stress_test_survival_rate": None,
            "threshold": recognizer.facenet_threshold,
        }
        md_p, html_p = generate_evaluation_report(
            args.output_dir,
            summary,
            transfer_results=transfer_dicts,
            targeted_result=target_dict,
        )
        print(f"Saved Report: {md_p} (+ {html_p})")

    return 0


def _cmd_robustness(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    recognizer = VictimRecognizer(
        facenet_threshold=args.facenet_threshold,
        arcface_threshold=args.arcface_threshold,
        enable_arcface=not args.no_arcface,
        device=device,
    )

    if args.synthetic:
        print("Generating synthetic 160x160 face pairs + quick adversarial perturbation...")
        pairs = _generate_synthetic_face_pairs(recognizer, count=args.synthetic_count)
        detect_face = False
    else:
        if args.clean_dir is None:
            raise ValueError("Provide '--clean-dir' (or pass '--synthetic').")
        pairs = _load_pairs_from_dirs(
            clean_dir=args.clean_dir,
            cloaked_dir=args.cloaked_dir,
            perturbation_path=args.perturbation,
            strength=args.strength,
        )
        detect_face = not args.no_align

    evaluator = RobustnessEvaluator(recognizer=recognizer)
    df, csv_path, plot_path = evaluator.run_sweep(
        pairs=pairs,
        output_dir=args.output_dir,
        detect_face=detect_face,
        include_h264=not args.no_h264,
    )

    print("\nRobustness Sweep Summary:")
    cols = [
        "transform",
        "level",
        "status",
        "num_samples",
        "mean_cosine_similarity",
        "attack_success_rate",
        "mean_protection_score",
        "mean_ssim",
    ]
    print(df[cols].to_string(index=False))
    print(f"\nSaved CSV:   {csv_path}")
    print(f"Saved Plots: {plot_path}")
    return 0


def _cmd_roundtrip(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    recognizer = VictimRecognizer(
        facenet_threshold=args.facenet_threshold,
        arcface_threshold=args.arcface_threshold,
        enable_arcface=not args.no_arcface,
        device=device,
    )
    evaluator = RobustnessEvaluator(recognizer=recognizer)
    res = evaluator.evaluate_roundtrip(
        clean_path=args.clean,
        cloaked_path=args.cloaked,
        roundtrip_path=args.roundtrip,
        detect_face=not args.no_align,
    )

    print("Real-World Round-Trip Evaluation:")
    print(
        f"  Before Compression:    sim={res.before_facenet_similarity} | "
        f"protection={res.before_protection_score}% | protected={res.before_is_protected} | "
        f"SSIM={res.cloaked_ssim:.4f}"
    )
    print(
        f"  After Round-Trip:      sim={res.roundtrip_facenet_similarity} | "
        f"protection={res.roundtrip_protection_score}% | protected={res.roundtrip_is_protected} | "
        f"SSIM={res.roundtrip_ssim:.4f}"
    )
    if res.before_arcface_similarity is not None:
        print(
            f"  ArcFace Before/After:  {res.before_arcface_similarity:.4f} -> "
            f"{res.roundtrip_arcface_similarity:.4f}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
        print(f"Saved JSON: {args.output_json}")
    return 0


def _cmd_cloak_photo(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    res = cloak_uploaded_photo(
        input_path=args.input,
        output_path=args.output,
        perturbation_path=args.perturbation,
        strength=args.strength,
        eps=args.eps,
        detect_face=not args.no_align,
        facenet_threshold=args.facenet_threshold,
        enable_arcface=not args.no_arcface,
        device=device,
    )
    print("Upload Photo Cloak Summary:")
    print(f"  Output Path:         {res.output_path}")
    print(f"  Perturbation Source: {res.perturbation_source} (ml_core={res.used_ml_core})")
    print(f"  FaceNet Similarity:  {res.cosine_similarity:.4f}")
    print(f"  Protection Score:    {res.protection_score:.1f}%")
    print(f"  SSIM:                {res.ssim:.4f}")
    print(f"  Protected:           {res.is_protected}")
    return 0


def _cmd_clipboard(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    if args.watch:
        watch_clipboard(
            perturbation_path=args.perturbation,
            strength=args.strength,
            eps=args.eps,
            detect_face=not args.no_align,
            facenet_threshold=args.facenet_threshold,
            enable_arcface=not args.no_arcface,
            device=device,
            poll_interval=args.poll_interval,
            verbose=True,
        )
        return 0

    res = cloak_clipboard_once(
        perturbation_path=args.perturbation,
        strength=args.strength,
        eps=args.eps,
        detect_face=not args.no_align,
        facenet_threshold=args.facenet_threshold,
        enable_arcface=not args.no_arcface,
        device=device,
    )
    print(res.message)
    if res.status in {"error", "missing_pywin32"}:
        return 1
    return 0


def _cmd_stress_test(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    recognizers = tuple(args.recognizers)
    need_arcface = (not args.no_arcface) or ("arcface" in recognizers)
    recognizer = VictimRecognizer(
        facenet_threshold=args.facenet_threshold,
        arcface_threshold=args.arcface_threshold,
        enable_arcface=need_arcface,
        device=device,
    )

    if args.synthetic:
        clean_bgr, cloaked_bgr = _generate_synthetic_face_pairs(recognizer, count=1)[0]
        detect_face = False
    else:
        if args.clean is None or not args.clean.is_file():
            raise FileNotFoundError("Provide a valid '--clean' image (or pass '--synthetic').")
        clean_bgr = cv2.imread(str(args.clean))
        if clean_bgr is None:
            raise RuntimeError(f"Failed to read --clean image: {args.clean}")
        if args.cloaked is not None:
            if not args.cloaked.is_file():
                raise FileNotFoundError(f"Cloaked image not found: {args.cloaked}")
            cloaked_bgr = cv2.imread(str(args.cloaked))
            if cloaked_bgr is None:
                raise RuntimeError(f"Failed to read --cloaked image: {args.cloaked}")
        elif args.perturbation is not None:
            cloaked_bgr = _apply_perturbation_fallback(
                clean_bgr, args.perturbation, strength=args.strength
            )
        else:
            raise ValueError("Provide '--cloaked', '--perturbation', or '--synthetic'.")
        detect_face = not args.no_align

    target_bgr = None
    if args.target_image is not None:
        if not args.target_image.is_file():
            raise FileNotFoundError(f"Target image not found: {args.target_image}")
        target_bgr = cv2.imread(str(args.target_image))
        if target_bgr is None:
            raise RuntimeError(f"Failed to read --target-image: {args.target_image}")

    evaluator = RobustnessEvaluator(recognizer=recognizer)
    df, summary, csv_p, json_p, plot_p = evaluator.run_stress_test(
        clean_bgr=clean_bgr,
        cloaked_bgr=cloaked_bgr,
        output_dir=args.output_dir,
        detect_face=detect_face,
        recognizers=recognizers,
        target_bgr=target_bgr,
    )

    print("Platform Degradation Stress-Test Summary:")
    print(
        df[["degradation", "cosine_similarity", "protection_score", "ssim", "is_protected"]].to_string(
            index=False
        )
    )
    print(f"\nStress-Test Survival Rate: {summary['stress_test_survival_rate']:.1f}%")

    if summary.get("transferability"):
        print("\nCross-Model Transferability:")
        for t in summary["transferability"]:
            print(
                f"  - {t['recognizer']:<12} status={t['status']} | clean={t['clean_similarity']} | "
                f"cloaked={t['cloaked_similarity']} | protection={t['protection_score']}"
            )

    if summary.get("targeted"):
        tg = summary["targeted"]
        print("\nTargeted Identity Evaluation:")
        print(
            f"  Source Evasion:   {tg['source_clean_similarity']} -> "
            f"{tg['source_cloaked_similarity']} (drop={tg['source_evasion_drop']})"
        )
        print(
            f"  Target Alignment: {tg['target_clean_similarity']} -> "
            f"{tg['target_cloaked_similarity']} (gain={tg['target_alignment_gain']})"
        )

    print(f"\nSaved CSV:   {csv_p}")
    print(f"Saved JSON:  {json_p}")
    print(f"Saved Chart: {plot_p}")

    if args.report:
        md_p, html_p = generate_evaluation_report(
            args.output_dir,
            summary,
            stress_df=df,
            transfer_results=summary.get("transferability"),
            targeted_result=summary.get("targeted"),
            chart_path=plot_p,
        )
        print(f"Saved Report: {md_p} (+ {html_p})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Face-Cloak Evaluation CLI "
            "(compare, robustness, roundtrip, cloak-photo, clipboard, stress-test)."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--facenet-threshold", type=float, default=0.60)
        p.add_argument("--arcface-threshold", type=float, default=0.35)
        p.add_argument("--no-arcface", action="store_true", help="Skip InsightFace ArcFace check")
        p.add_argument("--no-align", action="store_true", help="Skip MTCNN face alignment")
        p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")

    # --- compare ---
    cmp_p = sub.add_parser("compare", help="Compare clean vs. cloaked image or folder pairs.")
    cmp_p.add_argument("--clean", type=Path, required=True, help="Clean image or directory")
    cmp_p.add_argument("--cloaked", type=Path, required=True, help="Cloaked image or directory")
    cmp_p.add_argument(
        "--recognizers",
        nargs="+",
        choices=("facenet", "arcface", "onnx_arcface"),
        default=["facenet"],
        help="Recognizers for transferability benchmark (default: facenet)",
    )
    cmp_p.add_argument("--target-image", type=Path, default=None, help="Optional decoy target image")
    cmp_p.add_argument("--stress-test", action="store_true", help="Run platform degradation stress-test")
    cmp_p.add_argument("--report", action="store_true", help="Generate evaluation_report.md/.html")
    cmp_p.add_argument("--output-dir", type=Path, default=EVAL_DIR / "results" / "stress_test")
    _add_common_flags(cmp_p)

    # --- robustness ---
    rob_p = sub.add_parser("robustness", help="Run JPEG, resize, and H.264 CRF robustness sweeps.")
    rob_p.add_argument("--clean-dir", type=Path, default=None, help="Directory of clean images")
    rob_p.add_argument("--cloaked-dir", type=Path, default=None, help="Directory of cloaked images")
    rob_p.add_argument(
        "--perturbation",
        type=Path,
        default=None,
        help="Optional perturbation.npy to cloak --clean-dir automatically",
    )
    rob_p.add_argument("--strength", type=float, default=1.0)
    rob_p.add_argument(
        "--output-dir",
        type=Path,
        default=EVAL_DIR / "results",
        help="Directory for robustness_results.csv and robustness_curves.png",
    )
    rob_p.add_argument(
        "--synthetic",
        action="store_true",
        help="Run standalone synthetic robustness sweep without external datasets",
    )
    rob_p.add_argument("--synthetic-count", type=int, default=4)
    rob_p.add_argument("--no-h264", action="store_true", help="Skip H.264 CRF ffmpeg sweep")
    _add_common_flags(rob_p)

    # --- roundtrip ---
    rt_p = sub.add_parser(
        "roundtrip", help="Evaluate an image before and after WhatsApp/Instagram round-trip."
    )
    rt_p.add_argument("--clean", type=Path, required=True, help="Original uncloaked image")
    rt_p.add_argument("--cloaked", type=Path, required=True, help="Cloaked image before upload")
    rt_p.add_argument(
        "--roundtrip", type=Path, required=True, help="Downloaded image after messaging/app upload"
    )
    rt_p.add_argument("--output-json", type=Path, default=None)
    _add_common_flags(rt_p)

    # --- cloak-photo ---
    cp_p = sub.add_parser(
        "cloak-photo",
        help="Cloak a single photo before uploading and report before/after protection score.",
    )
    cp_p.add_argument("--input", "-i", type=Path, required=True, help="Input photo (.png/.jpg)")
    cp_p.add_argument("--output", "-o", type=Path, required=True, help="Output cloaked photo path")
    cp_p.add_argument(
        "--perturbation",
        "-p",
        type=Path,
        default=None,
        help="Optional perturbation.npy path (defaults to ml_core/outputs/perturbation.npy or synthetic)",
    )
    cp_p.add_argument("--strength", type=float, default=1.0)
    cp_p.add_argument("--eps", type=float, default=None, help="Optional epsilon override in [0, 1]")
    _add_common_flags(cp_p)

    # --- clipboard ---
    cb_p = sub.add_parser(
        "clipboard",
        help=(
            "Cloak an image on the Windows clipboard (only protects images you cloak "
            "before sharing, not remote screenshots)."
        ),
    )
    mode_group = cb_p.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--once", action="store_true", help="Cloak the current clipboard image once and exit (default)"
    )
    mode_group.add_argument(
        "--watch", action="store_true", help="Continuously watch the clipboard and cloak new images"
    )
    cb_p.add_argument("--perturbation", "-p", type=Path, default=None)
    cb_p.add_argument("--strength", type=float, default=1.0)
    cb_p.add_argument("--eps", type=float, default=None)
    cb_p.add_argument("--poll-interval", type=float, default=0.75)
    _add_common_flags(cb_p)

    # --- stress-test ---
    st_p = sub.add_parser(
        "stress-test",
        help="Run JPEG, resize, blur, and lighting stress-test with dark-theme chart & report.",
    )
    st_p.add_argument("--clean", type=Path, default=None, help="Clean original photo")
    st_p.add_argument("--cloaked", type=Path, default=None, help="Cloaked photo to stress-test")
    st_p.add_argument(
        "--perturbation",
        "-p",
        type=Path,
        default=None,
        help="Optional perturbation.npy to cloak --clean automatically",
    )
    st_p.add_argument("--strength", type=float, default=1.0)
    st_p.add_argument("--target-image", type=Path, default=None, help="Optional decoy target photo")
    st_p.add_argument(
        "--recognizers",
        nargs="+",
        choices=("facenet", "arcface", "onnx_arcface"),
        default=["facenet"],
        help="Recognizers to benchmark for transferability (default: facenet)",
    )
    st_p.add_argument("--output-dir", type=Path, default=EVAL_DIR / "results" / "stress_test")
    st_p.add_argument("--report", action="store_true", help="Generate evaluation_report.md/.html")
    st_p.add_argument("--synthetic", action="store_true", help="Run offline synthetic stress-test")
    _add_common_flags(st_p)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "robustness":
            return _cmd_robustness(args)
        if args.command == "roundtrip":
            return _cmd_roundtrip(args)
        if args.command == "cloak-photo":
            return _cmd_cloak_photo(args)
        if args.command == "clipboard":
            return _cmd_clipboard(args)
        if args.command == "stress-test":
            return _cmd_stress_test(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
