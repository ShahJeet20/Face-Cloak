"""pyvirtualcam wrapper for streaming cloaked frames to video conferencing apps."""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np


class VirtualCameraError(RuntimeError):
    """Raised when the virtual camera device cannot be opened or written to."""


class VirtualCameraOutput:
    """Thin wrapper around ``pyvirtualcam.Camera`` with clean no-op mode."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: int = 30,
        enabled: bool = True,
        backend: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.enabled = bool(enabled)
        self.backend = backend
        self.device = device
        self._cam: Any = None

    @property
    def is_open(self) -> bool:
        return self._cam is not None

    @property
    def device_name(self) -> str:
        if self._cam is not None:
            return str(getattr(self._cam, "device", "Virtual Camera"))
        return "Disabled (--no-vcam)"

    def open(self) -> None:
        """Initialize the underlying pyvirtualcam Camera if enabled."""
        if not self.enabled or self._cam is not None:
            return

        try:
            import pyvirtualcam
        except ImportError as exc:
            raise VirtualCameraError(
                "pyvirtualcam is not installed. Run 'pip install -r requirements.txt' or pass --no-vcam."
            ) from exc

        kwargs: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "fmt": pyvirtualcam.PixelFormat.RGB,
        }
        if self.backend is not None:
            kwargs["backend"] = self.backend
        if self.device is not None:
            kwargs["device"] = self.device

        try:
            self._cam = pyvirtualcam.Camera(**kwargs)
        except Exception as exc:
            raise VirtualCameraError(
                "Failed to open virtual camera. On Windows, ensure OBS Studio (28+) is installed "
                "and OBS Virtual Camera has been initialized/registered, or run with --no-vcam. "
                f"Original error: {exc}"
            ) from exc

    def send(self, frame_bgr: np.ndarray) -> None:
        """Convert BGR frame to RGB and send it to the virtual camera."""
        if not self.enabled:
            return
        if self._cam is None:
            raise VirtualCameraError("VirtualCameraOutput.send() called before open().")

        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(
                frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LANCZOS4
            )

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._cam.send(frame_rgb)

    def sleep_until_next_frame(self) -> None:
        if self._cam is not None:
            self._cam.sleep_until_next_frame()

    def close(self) -> None:
        if self._cam is not None:
            self._cam.close()
            self._cam = None

    def __enter__(self) -> "VirtualCameraOutput":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
