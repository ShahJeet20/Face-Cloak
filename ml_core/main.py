"""CLI entry point for Face-Cloak Adversarial ML Core (enroll & optimize)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from src.diff_jpeg import DiffJPEG
from src.enrollment import EnrollmentCapturer, load_enrollment_images, load_single_face_image
from src.eot import EoTPipeline
from src.models import (
    ArcFaceWrapper,
    EnsembleFaceEncoder,
    FaceEncoder,
    FaceNetWrapper,
    _find_default_arcface_weights,
    resolve_device,
)
from src.optimizer import AdversarialOptimizer, OptimizationConfig

ML_CORE_DIR = Path(__file__).resolve().parent


def _generate_synthetic_faces(count: int = 8, size: int = 160, seed: int = 42) -> torch.Tensor:
    """Create smooth synthetic face-like (N, 3, 160, 160) tensors in [0, 1] for quick testing."""
    rng = torch.Generator().manual_seed(seed)
    coords = torch.linspace(-1.0, 1.0, size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    faces = []
    for _ in range(count):
        dx = float(torch.empty(1).uniform_(-0.08, 0.08, generator=rng).item())
        dy = float(torch.empty(1).uniform_(-0.06, 0.06, generator=rng).item())
        gain = float(torch.empty(1).uniform_(0.9, 1.1, generator=rng).item())

        x = xx - dx
        y = yy - dy

        # Smooth oval skin region + eyes + mouth contrast features
        head = torch.exp(-((x / 0.52) ** 2 + (y / 0.68) ** 2) * 2.2)
        left_eye = torch.exp(-(((x + 0.20) / 0.09) ** 2 + ((y + 0.16) / 0.06) ** 2) * 3.0)
        right_eye = torch.exp(-(((x - 0.20) / 0.09) ** 2 + ((y + 0.16) / 0.06) ** 2) * 3.0)
        mouth = torch.exp(-(((x) / 0.18) ** 2 + ((y - 0.30) / 0.06) ** 2) * 3.0)

        r = torch.clamp(0.18 + 0.65 * head - 0.35 * (left_eye + right_eye) - 0.20 * mouth, 0.0, 1.0)
        g = torch.clamp(0.15 + 0.52 * head - 0.35 * (left_eye + right_eye) - 0.28 * mouth, 0.0, 1.0)
        b = torch.clamp(0.14 + 0.44 * head - 0.30 * (left_eye + right_eye) - 0.25 * mouth, 0.0, 1.0)

        img = torch.clamp(torch.stack([r, g, b], dim=0) * gain, 0.0, 1.0)
        faces.append(img)

    return torch.stack(faces, dim=0)


def _cmd_enroll(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    capturer = EnrollmentCapturer(
        output_dir=args.output_dir,
        duration_sec=args.duration,
        max_frames=args.max_frames,
        sample_interval_sec=args.interval,
        camera_index=args.camera,
        device=device,
    )
    print(
        f"Starting enrollment capture for {args.duration:.1f}s "
        f"(device={device}, saving to '{args.output_dir}')..."
    )
    saved = capturer.capture(show_preview=not args.no_preview)
    print(f"Enrollment complete: saved {len(saved)} aligned 160x160 face crops to {args.output_dir}")
    return 0


def _cmd_check_weights(weights_path: Optional[Path] = None) -> int:
    detected = weights_path if weights_path is not None else _find_default_arcface_weights()
    arcface = ArcFaceWrapper(
        weights_path=weights_path,
        device=torch.device("cpu"),
        allow_fallback=True,
    )
    print("ArcFace Weights Check:")
    print(f"  Real Weights Loaded: {not arcface.using_fallback}")
    print(f"  Candidate Path:      {detected if detected is not None else 'None found'}")
    print(f"  Status:              {arcface.status_message}")
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    if getattr(args, "check_weights", False):
        return _cmd_check_weights(getattr(args, "arcface_weights", None))

    if args.export_onnx and args.mode != "generator":
        print(
            "Error: '--export-onnx' requires '--mode generator'.",
            file=sys.stderr,
        )
        return 1

    device = resolve_device(args.device)
    steps = args.steps if args.steps is not None else (30 if args.synthetic else 100)

    if args.synthetic:
        print(f"Generating synthetic 160x160 face tensors for quick test (steps={steps})...")
        images_01 = _generate_synthetic_faces(count=max(4, args.batch_size))
    else:
        print(f"Loading enrollment images from '{args.input_dir}'...")
        images_01 = load_enrollment_images(
            input_dir=args.input_dir,
            align=not args.no_align,
            device=device,
        )
        print(f"Loaded {images_01.shape[0]} face crops of shape {tuple(images_01.shape[1:])}.")

    target_image_01: Optional[torch.Tensor] = None
    if args.target_image is not None:
        print(f"Loading target decoy face from '{args.target_image}'...")
        target_image_01 = load_single_face_image(
            args.target_image,
            align=not args.no_align,
            device=device,
        )

    print(f"Initializing FaceNet (vggface2) on device='{device}'...")
    facenet = FaceNetWrapper(pretrained="vggface2", device=device)

    encoder: FaceEncoder
    if args.ensemble:
        arcface = ArcFaceWrapper(
            weights_path=args.arcface_weights,
            device=device,
            allow_fallback=True,
        )
        print(f"Ensemble enabled: {arcface.status_message}")
        encoder = EnsembleFaceEncoder(
            encoders=[facenet, arcface],
            weights=[1.0 - args.arcface_weight, args.arcface_weight],
        )
    else:
        encoder = facenet

    config = OptimizationConfig(
        eps=args.eps,
        steps=steps,
        batch_size=args.batch_size,
        lr=args.lr,
        perceptual_metric=args.perceptual,
        perceptual_weight=args.perceptual_weight,
        eot_samples=args.eot_samples,
        use_diff_jpeg=not args.no_diff_jpeg,
        seed=args.seed,
        mode=args.mode,
        tv_weight=args.tv_weight,
        adaptive_ensemble=args.adaptive_ensemble,
        target_weight=args.target_weight,
        export_onnx=args.export_onnx,
    )

    optimizer = AdversarialOptimizer(
        encoder=encoder,
        config=config,
        eot=EoTPipeline(),
        diff_jpeg=None if args.no_diff_jpeg else DiffJPEG(),
        device=device,
    )

    result = optimizer.optimize(
        enrollment_images_01=images_01,
        output_dir=args.output_dir,
        show_progress=not args.quiet,
        eval_lpips=True,
        target_image_01=target_image_01,
    )

    print("\nOptimization finished:")
    print(f"  Mode:                    {args.mode} (ensemble={args.ensemble})")
    print(f"  Device:                  {device}")
    print(f"  Runtime:                 {result.runtime_sec:.2f}s")
    print(f"  Clean cosine sim:        {result.clean_cosine_similarity:.4f}")
    print(f"  Cloaked cosine sim:      {result.cloaked_cosine_similarity:.4f}")
    print(f"  Robust (JPEG+EoT) sim:   {result.robust_cloaked_cosine_similarity:.4f}")
    if result.target_clean_sim is not None and result.target_cloaked_sim is not None:
        print(
            f"  Target decoy sim:        {result.target_clean_sim:.4f} -> "
            f"{result.target_cloaked_sim:.4f}"
        )
    if result.model_metrics:
        for model_name, m in result.model_metrics.items():
            print(
                f"    - {model_name}: clean={m['clean_cosine_similarity']:.4f} -> "
                f"cloaked={m['cloaked_cosine_similarity']:.4f} "
                f"(robust={m['robust_cloaked_cosine_similarity']:.4f})"
            )
    print(f"  Final SSIM:              {result.final_ssim:.4f}")
    print(
        f"  Final LPIPS:             {result.final_lpips:.4f}"
        if result.final_lpips is not None
        else "  Final LPIPS:             N/A"
    )
    print(f"  Saved perturbation.npy:  {result.perturbation_path}")
    print(f"  Saved metadata.json:     {result.metadata_path}")
    print(f"  Saved preview.png:       {result.preview_path}")
    if result.generator_path is not None:
        print(f"  Saved generator.pt:      {result.generator_path}")
    if result.onnx_path is not None:
        print(f"  Saved generator.onnx:    {result.onnx_path}")
    if result.onnx_telemetry is not None:
        print(f"  ONNX verification:       {result.onnx_telemetry}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Face-Cloak Adversarial ML Core CLI (enrollment & PGD optimization)."
    )
    parser.add_argument(
        "--check-weights",
        action="store_true",
        help="Check whether real ArcFace weights are loaded or using fallback surrogate",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    # --- enroll ---
    enroll_p = sub.add_parser("enroll", help="Capture and align enrollment faces from webcam.")
    enroll_p.add_argument(
        "--output-dir",
        type=Path,
        default=ML_CORE_DIR / "data" / "enrollment",
        help="Directory to save aligned 160x160 RGB face PNGs",
    )
    enroll_p.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Capture duration in seconds (default: 15.0)",
    )
    enroll_p.add_argument(
        "--max-frames",
        type=int,
        default=36,
        help="Maximum face crops to save (default: 36)",
    )
    enroll_p.add_argument(
        "--interval",
        type=float,
        default=0.35,
        help="Minimum seconds between saved face samples (default: 0.35)",
    )
    enroll_p.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    enroll_p.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for MTCNN detection (default: auto)",
    )
    enroll_p.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable OpenCV preview window during capture",
    )

    # --- optimize ---
    opt_p = sub.add_parser("optimize", help="Optimize a universal adversarial perturbation.")
    opt_p.add_argument(
        "--input-dir",
        type=Path,
        default=ML_CORE_DIR / "data" / "enrollment",
        help="Directory containing enrollment face images",
    )
    opt_p.add_argument(
        "--output-dir",
        type=Path,
        default=ML_CORE_DIR / "outputs",
        help="Output directory for perturbation.npy, metadata.json, and preview.png",
    )
    opt_p.add_argument(
        "--synthetic",
        action="store_true",
        help="Run quick end-to-end test using generated synthetic face tensors",
    )
    opt_p.add_argument(
        "--no-align",
        action="store_true",
        help="Skip MTCNN alignment when --input-dir already contains aligned 160x160 faces",
    )
    opt_p.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of PGD optimization iterations (default: 100, or 30 with --synthetic)",
    )
    opt_p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Mini-batch size per PGD step (default: 8)",
    )
    opt_p.add_argument(
        "--eps",
        type=float,
        default=16.0 / 255.0,
        help="L_inf perturbation budget in [0, 1] pixel space (default: 16/255 ≈ 0.0627)",
    )
    opt_p.add_argument(
        "--lr",
        type=float,
        default=0.005,
        help="Adam-PGD learning rate (default: 0.005)",
    )
    opt_p.add_argument(
        "--perceptual",
        choices=("lpips", "ssim"),
        default="lpips",
        help="Perceptual penalty metric (default: lpips)",
    )
    opt_p.add_argument(
        "--perceptual-weight",
        type=float,
        default=0.5,
        help="Weight on perceptual penalty term (default: 0.5)",
    )
    opt_p.add_argument(
        "--eot-samples",
        type=int,
        default=1,
        help="Number of EoT+JPEG samples averaged per step (default: 1)",
    )
    opt_p.add_argument(
        "--no-diff-jpeg",
        action="store_true",
        help="Disable DiffJPEG compression inside the optimization loop",
    )
    opt_p.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device (default: auto)",
    )
    opt_p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    opt_p.add_argument("--quiet", action="store_true", help="Disable tqdm progress bar")
    opt_p.add_argument(
        "--ensemble",
        action="store_true",
        help="Phase 2: joint FaceNet + ArcFace differentiable optimization",
    )
    opt_p.add_argument(
        "--arcface-weights",
        type=Path,
        default=None,
        help="Optional path to local PyTorch (.pth/.pt) or ONNX ArcFace weights",
    )
    opt_p.add_argument(
        "--arcface-weight",
        type=float,
        default=0.5,
        help="Loss weight in (0, 1) for ArcFace when --ensemble is enabled (default: 0.5)",
    )
    opt_p.add_argument(
        "--mode",
        choices=("pgd", "universal", "generator"),
        default="pgd",
        help="Perturbation mode: 'pgd' (Phase 1 default, alias 'universal') or 'generator' (Phase 2/3)",
    )
    opt_p.add_argument(
        "--export-onnx",
        action="store_true",
        help="Phase 3: export CloakGenerator to generator.onnx (opset 17) when --mode generator",
    )
    opt_p.add_argument(
        "--target-image",
        type=Path,
        default=None,
        help="Phase 3: optional decoy face image for targeted identity cloaking",
    )
    opt_p.add_argument(
        "--target-weight",
        type=float,
        default=1.0,
        help="Weight on target decoy cosine similarity when --target-image is provided (default: 1.0)",
    )
    opt_p.add_argument(
        "--tv-weight",
        type=float,
        default=0.0,
        help="Phase 3: Total Variation smoothness penalty weight (default: 0.0, try 0.05)",
    )
    opt_p.add_argument(
        "--adaptive-ensemble",
        action="store_true",
        help="Phase 3: dynamically weight ensemble loss toward harder-to-fool recognizer",
    )
    opt_p.add_argument(
        "--check-weights",
        action="store_true",
        help="Report whether real ArcFace weights are loaded or using fallback surrogate",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command is None:
            if args.check_weights:
                return _cmd_check_weights()
            parser.print_help()
            return 2
        if args.command == "enroll":
            return _cmd_enroll(args)
        if args.command == "optimize":
            return _cmd_optimize(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
