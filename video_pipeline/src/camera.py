"""Background threaded webcam capture for non-blocking frame acquisition."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, Tuple

import numpy as np


class ThreadedCamera:
    """Continuously grabs webcam frames on a background daemon thread.

    Eliminates blocking ``VideoCapture.read()`` stalls from the detection and
    warping loop while guaranteeing clean thread teardown via ``stop()`` or
    ``release()``.
    """

    def __init__(
        self,
        capture: Optional[Any] = None,
        opener: Optional[Callable[[], Any]] = None,
        owns_capture: bool = True,
        poll_sleep_sec: float = 0.002,
    ) -> None:
        if capture is None and opener is None:
            raise ValueError("Provide either an open 'capture' object or an 'opener' callable.")
        self._capture: Optional[Any] = capture
        self._opener = opener
        self._owns_capture = bool(owns_capture)
        self._poll_sleep_sec = max(0.0, float(poll_sleep_sec))

        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_count: int = 0
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    @property
    def capture(self) -> Optional[Any]:
        return self._capture

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._frame_count

    def start(self) -> "ThreadedCamera":
        """Open the capture device if needed and start the background reader thread."""
        if self.is_running:
            return self

        if self._capture is None:
            assert self._opener is not None
            self._capture = self._opener()

        self._running = True
        self._frame_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="FaceCloak-ThreadedCamera",
            daemon=True,
        )
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        while self._running:
            cap = self._capture
            if cap is None:
                break
            try:
                ok, frame = cap.read()
            except Exception as exc:
                self._last_error = str(exc)
                time.sleep(max(0.005, self._poll_sleep_sec))
                continue

            if ok and frame is not None:
                with self._lock:
                    self._latest_frame = frame
                    self._frame_count += 1
                    self._last_error = None
                self._frame_event.set()
            else:
                time.sleep(max(0.002, self._poll_sleep_sec))

    def read(self, timeout: float = 2.0) -> Tuple[bool, Optional[np.ndarray]]:
        """Return ``(True, latest_frame)`` once at least one frame has been captured."""
        if self._latest_frame is None and self._running:
            self._frame_event.wait(timeout=max(0.0, float(timeout)))

        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background capture thread cleanly without hanging."""
        self._running = False
        self._frame_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.1, float(timeout)))
        self._thread = None

    def release(self, timeout: float = 2.0) -> None:
        """Stop the capture thread and release the underlying capture device."""
        self.stop(timeout=timeout)
        if self._capture is not None and self._owns_capture:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None

    def __enter__(self) -> "ThreadedCamera":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
