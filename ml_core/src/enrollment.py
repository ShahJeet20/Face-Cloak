"""Webcam enrollment capture and 160x160 MTCNN face alignment."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

HEAD_POSE_PROMPTS: Tuple[str, ...] = (
    "Look STRAIGHT at the camera",
    "Slowly turn head LEFT",
    "Slowly turn head RIGHT",
    "Slowly tilt head UP",
    "Slowly tilt head DOWN",
)


def create_mtcnn(
    image_size: int = 160,
    margin: int = 14,
    device: Optional[torch.device] = None,
):
    """Instantiate facenet-pytorch MTCNN returning [0, 255] aligned crops."""
    from facenet_pytorch import MTCNN

    target_device = device if device is not None else torch.device("cpu")
    return MTCNN(
        image_size=image_size,
        margin=margin,
        min_face_size=40,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,
        keep_all=False,
        device=target_device,
    )


def _crop_tensor_to_uint8_rgb(face_tensor: torch.Tensor) -> np.ndarray:
    """Convert a (3, H, W) MTCNN output tensor in [0, 255] to uint8 (H, W, 3) RGB."""
    arr = face_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


class EnrollmentCapturer:
    """Captures diverse head-pose face crops from webcam and aligns to 160x160 RGB."""

    def __init__(
        self,
        output_dir: Union[str, Path],
        duration_sec: float = 15.0,
        max_frames: int = 36,
        sample_interval_sec: float = 0.35,
        camera_index: int = 0,
        image_size: int = 160,
        device: Optional[torch.device] = None,
    ) -> None:
        if duration_sec <= 0:
            raise ValueError("duration_sec must be > 0.")
        if max_frames <= 0:
            raise ValueError("max_frames must be > 0.")

        self.output_dir = Path(output_dir)
        self.duration_sec = float(duration_sec)
        self.max_frames = int(max_frames)
        self.sample_interval_sec = float(sample_interval_sec)
        self.camera_index = int(camera_index)
        self.image_size = int(image_size)
        self.device = device if device is not None else torch.device("cpu")

    def _open_camera(self) -> cv2.VideoCapture:
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Failed to open webcam at index {self.camera_index}. "
                "Verify the camera is connected and not in use by another app."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def capture(self, show_preview: bool = True) -> List[Path]:
        """Run interactive webcam enrollment and save aligned 160x160 RGB PNGs."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        mtcnn = create_mtcnn(image_size=self.image_size, device=self.device)
        cap = self._open_camera()

        saved_paths: List[Path] = []
        window_name = "Face-Cloak Enrollment (Press Q to finish early)"
        start_time = time.perf_counter()
        last_sample_time = -1e9

        try:
            while True:
                now = time.perf_counter()
                elapsed = now - start_time
                if elapsed >= self.duration_sec or len(saved_paths) >= self.max_frames:
                    break

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                boxes, probs = mtcnn.detect(frame_rgb)

                face_box = None
                if boxes is not None and len(boxes) > 0 and probs is not None and probs[0] is not None:
                    if float(probs[0]) >= 0.85:
                        face_box = boxes[0]

                if face_box is not None and (now - last_sample_time) >= self.sample_interval_sec:
                    aligned = mtcnn(frame_rgb)
                    if aligned is not None:
                        crop_rgb = _crop_tensor_to_uint8_rgb(aligned)
                        out_path = self.output_dir / f"face_{len(saved_paths):03d}.png"
                        cv2.imwrite(str(out_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
                        saved_paths.append(out_path)
                        last_sample_time = now

                if show_preview:
                    vis = frame_bgr.copy()
                    prompt_idx = min(
                        len(HEAD_POSE_PROMPTS) - 1,
                        int((elapsed / self.duration_sec) * len(HEAD_POSE_PROMPTS)),
                    )
                    prompt = HEAD_POSE_PROMPTS[prompt_idx]
                    remaining = max(0.0, self.duration_sec - elapsed)

                    if face_box is not None:
                        x1, y1, x2, y2 = [int(round(v)) for v in face_box]
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 230, 120), 2)

                    cv2.rectangle(vis, (0, 0), (vis.shape[1], 62), (20, 20, 20), -1)
                    cv2.putText(
                        vis,
                        prompt,
                        (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (80, 240, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        vis,
                        f"Captured: {len(saved_paths)}/{self.max_frames} | Time left: {remaining:.1f}s",
                        (12, 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (230, 230, 230),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, vis)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()

        if not saved_paths:
            raise RuntimeError(
                "No faces were captured during enrollment. Ensure good lighting and face visibility."
            )

        return saved_paths


def load_enrollment_images(
    input_dir: Union[str, Path],
    image_size: int = 160,
    align: bool = True,
    device: Optional[torch.device] = None,
    max_images: Optional[int] = None,
) -> torch.Tensor:
    """Load enrollment images from disk into a float32 tensor (N, 3, H, W) in [0, 1].

    If ``align=True``, runs MTCNN alignment when needed; if an image is already
    ``image_size x image_size`` and MTCNN finds no face (e.g., tightly cropped
    face inputs), it falls back cleanly to using the cropped image directly.
    """
    folder = Path(input_dir)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Enrollment directory not found: {folder}")

    paths: Sequence[Path] = sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if max_images is not None:
        paths = paths[:max_images]

    if not paths:
        raise FileNotFoundError(f"No image files found in enrollment directory: {folder}")

    mtcnn = create_mtcnn(image_size=image_size, device=device) if align else None
    crops: List[np.ndarray] = []

    for img_path in paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if mtcnn is not None:
            aligned = mtcnn(rgb)
            if aligned is not None:
                crops.append(_crop_tensor_to_uint8_rgb(aligned))
                continue
            # Tight pre-cropped 160x160 face images may skip MTCNN detection.
            if rgb.shape[0] == image_size and rgb.shape[1] == image_size:
                crops.append(rgb)
            continue

        if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
            rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        crops.append(rgb)

    if not crops:
        raise RuntimeError(
            f"Could not extract any valid {image_size}x{image_size} face crops from {folder}."
        )

    stacked = np.stack(crops, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()


def load_single_face_image(
    image_path: Union[str, Path],
    image_size: int = 160,
    align: bool = True,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Load and align a single face image into a float32 tensor (1, 3, H, W) in [0, 1]."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Target face image not found: {path}")

    bgr = cv2.imread(str(path))
    if bgr is None:
        raise RuntimeError(f"Failed to read target face image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if align:
        mtcnn = create_mtcnn(image_size=image_size, device=device)
        aligned = mtcnn(rgb)
        if aligned is not None:
            crop = _crop_tensor_to_uint8_rgb(aligned).astype(np.float32) / 255.0
            return torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).contiguous()

    if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)

    arr = rgb.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
