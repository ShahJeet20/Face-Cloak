"""ui/main.py — FaceCloak UI entry point (Person 4).

Usage examples
--------------
# Mock mode (no hardware/models required):
  python main.py --mock

# Real pipeline, no virtual camera:
  python main.py --no-vcam

# Real pipeline with custom perturbation:
  python main.py --perturbation ../ml_core/perturbation.npy

# Full real mode:
  python main.py --camera 0 --width 1280 --height 720 --fps 30 --strength 1.2
"""

from __future__ import annotations

import argparse
import os
import sys

# ---------------------------------------------------------------------------
# PySide6 must be importable before anything else
# ---------------------------------------------------------------------------
try:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QPalette, QColor
    from PySide6.QtCore import Qt
except ImportError as e:
    print(f"[ERROR] PySide6 not installed: {e}")
    print("Install with:  pip install PySide6>=6.6.0")
    sys.exit(1)

# Add repo root to sys.path so sibling packages are importable
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _build_dark_palette() -> QPalette:
    palette = QPalette()
    dark = QColor("#1a1a1a")
    mid = QColor("#2a2a2a")
    text = QColor("#f0f0f0")
    accent = QColor("#00e676")
    highlight = QColor("#00c853")

    palette.setColor(QPalette.Window, dark)
    palette.setColor(QPalette.WindowText, text)
    palette.setColor(QPalette.Base, mid)
    palette.setColor(QPalette.AlternateBase, dark)
    palette.setColor(QPalette.ToolTipBase, text)
    palette.setColor(QPalette.ToolTipText, text)
    palette.setColor(QPalette.Text, text)
    palette.setColor(QPalette.Button, mid)
    palette.setColor(QPalette.ButtonText, text)
    palette.setColor(QPalette.BrightText, accent)
    palette.setColor(QPalette.Highlight, highlight)
    palette.setColor(QPalette.HighlightedText, QColor("#000000"))
    return palette


def resolve_perturbation_path(
    explicit_path: Optional[str] = None,
    repo_root: str = _REPO_ROOT,
) -> tuple[Optional[str], str]:
    """Auto-discover ml_core's trained perturbation or fall back to video_pipeline dummy."""
    if explicit_path:
        return explicit_path, os.path.basename(explicit_path)

    candidates = [
        (os.path.join(repo_root, "ml_core", "output", "my_cloak", "perturbation.npy"), "ml_core/output/my_cloak/perturbation.npy"),
        (os.path.join(repo_root, "ml_core", "output", "perturbation.npy"), "ml_core/output/perturbation.npy"),
        (os.path.join(repo_root, "ml_core", "outputs", "my_cloak", "perturbation.npy"), "ml_core/outputs/my_cloak/perturbation.npy"),
        (os.path.join(repo_root, "ml_core", "outputs", "perturbation.npy"), "ml_core/outputs/perturbation.npy"),
        (os.path.join(repo_root, "video_pipeline", "perturbation.npy"), "video_pipeline/perturbation.npy (dummy)"),
    ]
    for abs_path, label in candidates:
        if os.path.isfile(abs_path):
            return abs_path, label

    return None, "synthetic fallback (no perturbation.npy found)"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="facecloak-ui",
        description="FaceCloak — Adversarial Cloaking Dashboard (Person 4)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock mode (synthetic frames, no camera or models required).",
    )
    parser.add_argument(
        "--no-vcam",
        action="store_true",
        dest="no_vcam",
        help="Disable virtual camera output.",
    )
    parser.add_argument(
        "--perturbation",
        metavar="PATH",
        default=None,
        help="Path to perturbation.npy (auto-discovers ml_core output if omitted).",
    )
    parser.add_argument(
        "--mode",
        choices=("bbox", "mesh"),
        default="mesh",
        help="Face tracking & perturbation application mode (default: mesh).",
    )
    parser.add_argument(
        "--anti-flicker",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="anti_flicker",
        help="Enable temporal anti-flicker stabilization (default: enabled).",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=1,
        dest="max_faces",
        help="Maximum faces to track and cloak simultaneously (1-4, default: 1).",
    )
    parser.add_argument(
        "--adaptive-blend",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="adaptive_blend",
        help="Enable skin/edge-weighted adaptive perturbation blending (default: enabled).",
    )
    parser.add_argument(
        "--async-capture",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="async_capture",
        help="Enable threaded background camera frame capture (default: enabled).",
    )
    parser.add_argument(
        "--auto-boost",
        action=argparse.BooleanOptionalAction,
        default=True,
        dest="auto_boost",
        help="Automatically boost perturbation up to 1.50 for under-protected faces (default: enabled).",
    )
    parser.add_argument(
        "--generator",
        metavar="PATH",
        default=None,
        help="Path to neural CloakGenerator (.onnx or .pt) for live inference.",
    )
    parser.add_argument(
        "--camera",
        metavar="INDEX",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Capture width in pixels (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Capture height in pixels (default: 480).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Target frames per second (default: 30).",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Initial perturbation strength 0.0–2.0 (default: 1.0).",
    )
    parser.add_argument(
        "--scorer-throttle",
        metavar="N",
        type=int,
        default=8,
        dest="scorer_throttle",
        help="Run ProtectionScorer every N frames (default: 8).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    max_faces = max(1, min(4, int(args.max_faces)))
    pert_path, pert_source = resolve_perturbation_path(args.perturbation, _REPO_ROOT)
    print(
        f"[FaceCloak] Mode={args.mode} | MaxFaces={max_faces} | AntiFlicker={args.anti_flicker} "
        f"| AdaptiveBlend={args.adaptive_blend} | AsyncCapture={args.async_capture} "
        f"| Mock={args.mock} | Perturbation={pert_path or 'None'} ({pert_source})"
        + (f" | Generator={args.generator}" if args.generator else "")
    )

    app = QApplication(sys.argv)
    app.setApplicationName("FaceCloak")
    app.setOrganizationName("FaceCloakTeam")
    app.setPalette(_build_dark_palette())
    app.setStyle("Fusion")

    # Import MainWindow after QApplication is created
    from ui.src.main_window import MainWindow  # noqa: PLC0415

    window = MainWindow(
        mock=args.mock,
        no_vcam=args.no_vcam,
        perturbation_path=pert_path,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        strength=args.strength,
        scorer_throttle=args.scorer_throttle,
        mode=args.mode,
        anti_flicker=args.anti_flicker,
        perturbation_source=pert_source,
        max_faces=max_faces,
        adaptive_blend=args.adaptive_blend,
        async_capture=args.async_capture,
        auto_boost=args.auto_boost,
        generator_path=args.generator,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
