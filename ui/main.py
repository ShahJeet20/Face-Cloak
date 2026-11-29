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


def parse_args() -> argparse.Namespace:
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
        help="Path to perturbation.npy (float32, shape 160×160×3, range [-1,1]).",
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
    return parser.parse_args()


def main() -> int:
    args = parse_args()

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
        perturbation_path=args.perturbation,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        strength=args.strength,
        scorer_throttle=args.scorer_throttle,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
