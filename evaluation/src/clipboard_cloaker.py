"""Windows clipboard image cloaker (Phase 2 stretch deliverable).

Important scope note:
    This tool ONLY protects images that the user explicitly copies and cloaks
    before sharing (e.g., copying a photo or local screenshot to the clipboard
    before pasting into chat/social media). It does NOT prevent or alter
    screenshots captured remotely by someone else.
"""

from __future__ import annotations

import hashlib
import io
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageGrab

from .recognizer import IMAGE_EXTENSIONS, VictimRecognizer
from .upload_cloaker import UploadCloakResult, cloak_bgr_image

try:
    import win32clipboard  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional on non-Windows or minimal installs
    win32clipboard = None  # type: ignore[assignment]


@dataclass(slots=True)
class ClipboardCloakResult:
    """Outcome of a single clipboard cloaking attempt."""

    status: str  # "cloaked" | "no_image" | "unchanged" | "missing_pywin32" | "error"
    message: str
    metrics: Optional[UploadCloakResult] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if self.metrics is not None:
            payload["metrics"] = self.metrics.to_dict()
        return payload


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_dib_bytes(image_bgr: np.ndarray) -> bytes:
    """Convert a BGR uint8 array into Windows CF_DIB bytes (BMP minus 14-byte file header)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="BMP")
    bmp_bytes = buf.getvalue()
    if len(bmp_bytes) <= 14:
        raise RuntimeError("Failed to encode BMP/DIB payload.")
    return bmp_bytes[14:]


def _image_signature(pil_img: Image.Image) -> str:
    """Lossless hash of RGB pixel buffer + dimensions to avoid re-cloaking loops."""
    rgb_img = pil_img.convert("RGB")
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(f"{rgb_img.size[0]}x{rgb_img.size[1]}:".encode("ascii"))
    hasher.update(rgb_img.tobytes())
    return hasher.hexdigest()


def _read_clipboard_image() -> Optional[Image.Image]:
    """Read an image or copied single image file from the clipboard, or return None."""
    try:
        grabbed = ImageGrab.grabclipboard()
    except Exception:
        return None

    if isinstance(grabbed, Image.Image):
        return grabbed

    if isinstance(grabbed, list) and len(grabbed) == 1:
        candidate = Path(str(grabbed[0]))
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                with Image.open(candidate) as opened:
                    return opened.convert("RGB")
            except Exception:
                return None

    return None


def _write_clipboard_dib(dib_bytes: bytes) -> None:
    """Write CF_DIB bytes onto the Windows clipboard via pywin32."""
    if win32clipboard is None:
        raise RuntimeError("pywin32 (win32clipboard) is not installed.")

    win32clipboard.OpenClipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_DIB, dib_bytes)
    finally:
        win32clipboard.CloseClipboard()


def cloak_clipboard_once(
    perturbation_path: Optional[Union[str, Path]] = None,
    strength: float = 1.0,
    *,
    eps: Optional[float] = None,
    detect_face: bool = True,
    recognizer: Optional[VictimRecognizer] = None,
    facenet_threshold: float = 0.60,
    enable_arcface: bool = False,
    device: Optional[torch.device] = None,
    skip_hashes: Optional[set[str]] = None,
) -> ClipboardCloakResult:
    """Read an image from the Windows clipboard, cloak it via ``upload_cloaker``, and write DIB back.

    Only protects images the user explicitly cloaks before sharing; does not protect
    screenshots captured by someone else.
    """
    if win32clipboard is None:
        return ClipboardCloakResult(
            status="missing_pywin32",
            message=(
                "pywin32 (win32clipboard) is not installed. "
                "Install it on Windows with: pip install pywin32"
            ),
        )

    pil_img = _read_clipboard_image()
    if pil_img is None:
        return ClipboardCloakResult(
            status="no_image",
            message="Clipboard does not currently contain an image.",
        )

    in_sig = _image_signature(pil_img)
    if skip_hashes is not None and in_sig in skip_hashes:
        return ClipboardCloakResult(
            status="unchanged",
            message="Clipboard image already processed; skipping.",
        )

    try:
        clean_bgr = _pil_to_bgr(pil_img)
        cloaked_bgr, metrics = cloak_bgr_image(
            clean_bgr,
            perturbation_path=perturbation_path,
            strength=strength,
            eps=eps,
            detect_face=detect_face,
            recognizer=recognizer,
            facenet_threshold=facenet_threshold,
            enable_arcface=enable_arcface,
            device=device,
        )
        dib_bytes = _bgr_to_dib_bytes(cloaked_bgr)
        _write_clipboard_dib(dib_bytes)

        if skip_hashes is not None:
            out_rgb = cv2.cvtColor(cloaked_bgr, cv2.COLOR_BGR2RGB)
            out_sig = _image_signature(Image.fromarray(out_rgb, mode="RGB"))
            skip_hashes.clear()
            skip_hashes.add(in_sig)
            skip_hashes.add(out_sig)

        return ClipboardCloakResult(
            status="cloaked",
            message=(
                f"Cloaked clipboard image: protection={metrics.protection_score:.1f}%, "
                f"sim={metrics.cosine_similarity:.4f}, SSIM={metrics.ssim:.4f}."
            ),
            metrics=metrics,
        )
    except Exception as exc:
        return ClipboardCloakResult(
            status="error",
            message=f"Clipboard cloaking failed: {exc}",
        )


def watch_clipboard(
    perturbation_path: Optional[Union[str, Path]] = None,
    strength: float = 1.0,
    *,
    eps: Optional[float] = None,
    detect_face: bool = True,
    recognizer: Optional[VictimRecognizer] = None,
    facenet_threshold: float = 0.60,
    enable_arcface: bool = False,
    device: Optional[torch.device] = None,
    poll_interval: float = 0.75,
    max_iterations: Optional[int] = None,
    verbose: bool = True,
) -> int:
    """Poll the clipboard and cloak newly copied images without re-cloaking our own output.

    Returns the number of images successfully cloaked before stopping.
    """
    if win32clipboard is None:
        if verbose:
            print(
                "Clipboard watch unavailable: pywin32 (win32clipboard) is not installed. "
                "Install it on Windows with: pip install pywin32"
            )
        return 0

    if recognizer is None:
        recognizer = VictimRecognizer(
            facenet_threshold=facenet_threshold,
            enable_arcface=enable_arcface,
            device=device,
            verbose=False,
        )

    seen_hashes: set[str] = set()
    cloaked_count = 0
    iteration = 0

    if verbose:
        print(
            "Watching Windows clipboard for copied images (Ctrl+C to stop). "
            "Note: only protects images you cloak before sharing, not remote screenshots."
        )

    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        res = cloak_clipboard_once(
            perturbation_path=perturbation_path,
            strength=strength,
            eps=eps,
            detect_face=detect_face,
            recognizer=recognizer,
            facenet_threshold=facenet_threshold,
            enable_arcface=enable_arcface,
            device=device,
            skip_hashes=seen_hashes,
        )
        if res.status == "cloaked":
            cloaked_count += 1
            if verbose:
                print(res.message)
        elif res.status == "error" and verbose:
            print(res.message)

        if max_iterations is not None and iteration >= max_iterations:
            break
        if poll_interval > 0.0:
            time.sleep(poll_interval)

    return cloaked_count
