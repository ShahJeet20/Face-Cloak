"""Standalone CLI and 3-panel OpenCV debug viewer for the Face-Cloak video pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.pipeline import CloakPipeline, FrameResult

WINDOW_NAME = "Face-Cloak Video Pipeline (Debug Preview)"
TRACKBAR_NAME = "Strength x100"

_PANEL_TITLES = ("Raw Feed", "Amplified Perturbation", "Cloaked Output")


class _PreviewRenderer:
    """Renders downscaled 3-panel debug previews into a single reused canvas."""

    def __init__(self, panel_size: Tuple[int, int] = (320, 240)) -> None:
        self.panel_w, self.panel_h = panel_size
        self.header_h = 26
        self.footer_h = 28
        self.total_w = self.panel_w * 3
        self.total_h = self.header_h + self.panel_h + self.footer_h
        self._canvas = np.empty((self.total_h, self.total_w, 3), dtype=np.uint8)

        # Pre-draw static header bar once.
        self._canvas[: self.header_h, :] = (20, 20, 20)
        for idx, title in enumerate(_PANEL_TITLES):
            cv2.putText(
                self._canvas,
                title,
                (idx * self.panel_w + 8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

    def render(
        self,
        result: FrameResult,
        show_overlay: bool = True,
        show_bbox: bool = True,
    ) -> np.ndarray:
        pw, ph = self.panel_w, self.panel_h
        y0, y1 = self.header_h, self.header_h + ph

        raw = result.raw_frame
        amp = (
            result.amplified_perturbation
            if result.amplified_perturbation is not None
            else np.zeros_like(raw)
        )
        cloak = result.cloaked_frame

        raw_panel = self._canvas[y0:y1, 0:pw]
        amp_panel = self._canvas[y0:y1, pw : 2 * pw]
        cloak_panel = self._canvas[y0:y1, 2 * pw : 3 * pw]

        cv2.resize(raw, (pw, ph), dst=raw_panel, interpolation=cv2.INTER_AREA)
        cv2.resize(amp, (pw, ph), dst=amp_panel, interpolation=cv2.INTER_AREA)
        cv2.resize(cloak, (pw, ph), dst=cloak_panel, interpolation=cv2.INTER_AREA)

        metrics = result.metrics
        if show_bbox:
            boxes = metrics.face_bboxes if metrics.face_bboxes else ((metrics.face_bbox,) if metrics.face_bbox is not None else ())
            frame_h, frame_w = raw.shape[:2]
            sx = pw / float(frame_w)
            sy = ph / float(frame_h)
            color = (0, 255, 120) if metrics.enabled else (0, 180, 255)
            for x, y, w, h in boxes:
                bx1 = int(round(x * sx))
                by1 = int(round(y * sy))
                bx2 = int(round((x + w) * sx))
                by2 = int(round((y + h) * sy))
                cv2.rectangle(raw_panel, (bx1, by1), (bx2, by2), color, 2)
                cv2.rectangle(amp_panel, (bx1, by1), (bx2, by2), (200, 200, 200), 1)

        footer = self._canvas[y1:, :]
        footer[:] = (15, 15, 15)
        if show_overlay:
            status_color = (80, 240, 120) if metrics.enabled else (80, 120, 255)
            status_text = (
                f"Cloak: {'ON' if metrics.enabled else 'OFF'} | "
                f"Str: {metrics.strength:.2f} | Faces: {metrics.face_count} | "
                f"FPS: {metrics.fps:.1f} | "
                f"Tot: {metrics.avg_total_ms:.1f}ms "
                f"(cap {metrics.avg_capture_ms:.1f} / det {metrics.avg_detect_ms:.1f} / "
                f"app {metrics.avg_apply_ms:.1f} / vcam {metrics.avg_vcam_ms:.1f})"
            )
            cv2.putText(
                self._canvas,
                status_text,
                (10, self.total_h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                status_color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                self._canvas,
                "[t] toggle [b] box [o] HUD [q] quit",
                (self.total_w - 255, self.total_h - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )

        return self._canvas


def parse_args() -> argparse.Namespace:
    default_pert = Path(__file__).resolve().parent / "perturbation.npy"

    parser = argparse.ArgumentParser(
        description="Run the Face-Cloak real-time adversarial virtual camera pipeline."
    )
    parser.add_argument(
        "--perturbation",
        type=Path,
        default=default_pert,
        help=f"Path to normalized float32 perturbation .npy file (default: {default_pert})",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Capture height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Target capture/vcam FPS (default: 30)")
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Initial perturbation strength in [0.0, max-strength] (default: 1.0)",
    )
    parser.add_argument(
        "--max-strength",
        type=float,
        default=2.0,
        help="Maximum strength slider value (default: 2.0)",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.35,
        help="EMA smoothing factor in (0, 1] for face bbox (default: 0.35)",
    )
    parser.add_argument(
        "--detect-width",
        type=int,
        default=320,
        help="Downscaled frame width for MediaPipe detection (default: 320)",
    )
    parser.add_argument(
        "--base-epsilon",
        type=float,
        default=6.0,
        help="Pixel-space perturbation budget at strength=1.0 (default: 6.0, hard ceiling <= 8.0)",
    )
    parser.add_argument(
        "--no-vcam",
        action="store_true",
        help="Disable pyvirtualcam output (useful for testing without OBS Virtual Camera)",
    )
    parser.add_argument(
        "--no-preview",
        "--headless",
        dest="headless",
        action="store_true",
        help="Run headless without opening the OpenCV debug window",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Hide the telemetry HUD overlay on the debug preview window",
    )
    parser.add_argument(
        "--mode",
        choices=("bbox", "mesh"),
        default="bbox",
        help="Tracking/application mode: 'bbox' (Phase 1 fast) or 'mesh' (Phase 2 Face Mesh warp)",
    )
    parser.add_argument(
        "--anti-flicker",
        action="store_true",
        help="Stabilize the warped perturbation field across consecutive frames",
    )
    parser.add_argument(
        "--temporal-alpha",
        type=float,
        default=0.80,
        help="Temporal blend factor in (0, 1] for --anti-flicker (default: 0.80)",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=1,
        help="Maximum number of faces to track and cloak simultaneously, 1-4 (default: 1)",
    )
    parser.add_argument(
        "--adaptive-blend",
        action="store_true",
        help="Modulate perturbation spatially by local luminance & edge energy to boost SSIM",
    )
    parser.add_argument(
        "--async-capture",
        action="store_true",
        help="Read webcam frames continuously on a background ThreadedCamera thread",
    )
    parser.add_argument(
        "--auto-boost",
        action="store_true",
        help="Automatically scale per-face strength up to 1.50 for under-protected faces (cos sim > 0.50 / protection < ~87%%)",
    )
    parser.add_argument(
        "--generator",
        type=Path,
        default=None,
        help="Optional path to Phase 2 generator.pt or .onnx model for per-frame cloaking",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Cap OpenCV's internal thread pool so it does not contend with MediaPipe XNNPACK on CPU.
    cv2.setNumThreads(2)

    if args.generator is None and not args.perturbation.exists():
        print(
            f"Error: Perturbation file not found at '{args.perturbation}'.\n"
            "Generate a dummy perturbation first:\n"
            "  python scripts/make_dummy_perturbation.py",
            file=sys.stderr,
        )
        return 1

    try:
        pipeline = CloakPipeline(
            perturbation_path=args.perturbation if args.perturbation.exists() else None,
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
            strength=args.strength,
            ema_alpha=args.ema_alpha,
            base_epsilon=args.base_epsilon,
            max_strength=args.max_strength,
            no_vcam=args.no_vcam,
            mode=args.mode,
            anti_flicker=args.anti_flicker,
            temporal_alpha=args.temporal_alpha,
            max_faces=args.max_faces,
            adaptive_blend=args.adaptive_blend,
            async_capture=args.async_capture,
            auto_boost=args.auto_boost,
            generator_path=args.generator,
            detect_max_width=args.detect_width,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    show_overlay = not args.no_overlay
    show_bbox = True
    renderer: Optional[_PreviewRenderer] = None if args.headless else _PreviewRenderer((320, 240))

    try:
        with pipeline:
            print(
                f"Pipeline started | Camera={args.camera} ({pipeline.width}x{pipeline.height}@{args.fps}fps) "
                f"| Mode={args.mode} | MaxFaces={args.max_faces} | AntiFlicker={args.anti_flicker} "
                f"| AdaptiveBlend={args.adaptive_blend} | AsyncCap={args.async_capture} "
                f"| VirtualCam={pipeline.vcam.device_name} | Headless={args.headless}"
            )
            if renderer is not None:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, renderer.total_w, renderer.total_h)
                max_slider = max(1, int(round(args.max_strength * 100)))
                init_slider = max(0, min(max_slider, int(round(pipeline.strength * 100))))
                cv2.createTrackbar(
                    TRACKBAR_NAME,
                    WINDOW_NAME,
                    init_slider,
                    max_slider,
                    lambda val: pipeline.set_strength(val / 100.0),
                )
                print("Controls: [t] toggle cloak | [b] toggle bbox | [o] toggle HUD | [q/ESC] quit")

            last_log_time = time.perf_counter()

            while True:
                result = pipeline.process_frame(compute_amplified=(renderer is not None))

                now = time.perf_counter()
                if now - last_log_time >= 2.0:
                    print(result.metrics.format_summary(use_rolling=True))
                    last_log_time = now

                if renderer is not None:
                    preview = renderer.render(
                        result,
                        show_overlay=show_overlay,
                        show_bbox=show_bbox,
                    )
                    cv2.imshow(WINDOW_NAME, preview)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # q or ESC
                        break
                    elif key == ord("t"):
                        new_state = pipeline.toggle_enabled()
                        print(f"Cloak {'ENABLED' if new_state else 'DISABLED'}")
                    elif key == ord("o"):
                        show_overlay = not show_overlay
                    elif key == ord("b"):
                        show_bbox = not show_bbox

                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 1
    finally:
        if renderer is not None:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
