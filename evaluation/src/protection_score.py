"""Thread-safe live Protection Score & SSIM calculator for Person 4's UI."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .recognizer import VictimRecognizer, cosine_similarity

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


def map_similarity_to_protection(similarity: float, threshold: float = 0.60) -> float:
    """Map cosine similarity in [-1, 1] to protection score in [0.0, 100.0].

    - ``similarity <= 0.0`` -> ``100.0``
    - ``0.0 < similarity <= threshold`` -> linearly mapped into ``[85.0, 100.0]``
    - ``threshold < similarity <= 1.0`` -> linearly mapped into ``[0.0, 85.0)``
    """
    sim = float(np.clip(similarity, -1.0, 1.0))
    thr = float(np.clip(threshold, 0.05, 0.99))

    if sim <= 0.0:
        return 100.0
    if sim <= thr:
        return float(100.0 - 15.0 * (sim / thr))
    return float(max(0.0, 85.0 * (1.0 - sim) / (1.0 - thr)))


def compute_ssim(
    clean_bgr: np.ndarray,
    cloaked_bgr: np.ndarray,
    face_bbox: Optional[BBox] = None,
) -> float:
    """Compute perceptual SSIM in [0, 1] between two BGR uint8 images (or face ROI)."""
    if clean_bgr.shape != cloaked_bgr.shape:
        cloaked_bgr = cv2.resize(
            cloaked_bgr,
            (clean_bgr.shape[1], clean_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    a, b = clean_bgr, cloaked_bgr
    if face_bbox is not None:
        x, y, w, h = face_bbox
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(a.shape[1], x + w)
        y2 = min(a.shape[0], y + h)
        if x2 - x1 >= 7 and y2 - y1 >= 7:
            a = a[y1:y2, x1:x2]
            b = b[y1:y2, x1:x2]

    min_dim = min(a.shape[0], a.shape[1])
    if min_dim < 7:
        return 1.0
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    score = structural_similarity(a, b, win_size=win_size, channel_axis=-1, data_range=255)
    return float(np.clip(score, 0.0, 1.0))


@dataclass(slots=True)
class ProtectionScoreResult:
    """Structured live telemetry returned by ``ProtectionScorer.score()``."""

    cosine_similarity: float
    protection_score: float
    is_protected: bool
    inference_ms: float
    face_detected: bool
    ssim: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


class ProtectionScorer:
    """Thread-safe live protection scorer for Person 4's UI dashboard.

    Supports caching a clean reference embedding (or accepting a clean frame /
    precomputed embedding per call) and accepts an optional ``face_bbox`` from
    Person 1's tracker to skip redundant MTCNN detection on every video frame.
    """

    def __init__(
        self,
        recognizer: Optional[VictimRecognizer] = None,
        threshold: Optional[float] = None,
        enable_arcface: bool = False,
    ) -> None:
        self.recognizer = (
            recognizer
            if recognizer is not None
            else VictimRecognizer(enable_arcface=enable_arcface, verbose=False)
        )
        self.threshold = (
            float(threshold) if threshold is not None else self.recognizer.facenet_threshold
        )
        self._lock = threading.RLock()
        self._reference_embedding: Optional[np.ndarray] = None

    def _extract_from_frame(
        self,
        frame_bgr: np.ndarray,
        face_bbox: Optional[BBox] = None,
        detect_face: bool = True,
    ) -> Tuple[Optional[np.ndarray], bool]:
        if face_bbox is not None:
            x, y, w, h = face_bbox
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame_bgr.shape[1], x + w)
            y2 = min(frame_bgr.shape[0], y + h)
            if x2 > x1 and y2 > y1:
                roi = frame_bgr[y1:y2, x1:x2]
                return self.recognizer.extract_facenet_embedding(roi, detect_face=False)
        return self.recognizer.extract_facenet_embedding(frame_bgr, detect_face=detect_face)

    def set_reference_embedding(self, embedding: np.ndarray) -> None:
        """Store a normalized 512-D clean reference embedding safely across threads."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        with self._lock:
            self._reference_embedding = vec

    def set_reference_frame(
        self,
        clean_frame_bgr: np.ndarray,
        face_bbox: Optional[BBox] = None,
        detect_face: bool = True,
    ) -> bool:
        """Compute and cache the reference embedding from a clean webcam frame."""
        emb, detected = self._extract_from_frame(
            clean_frame_bgr, face_bbox=face_bbox, detect_face=detect_face
        )
        if emb is None:
            return False
        self.set_reference_embedding(emb)
        return detected or (face_bbox is not None)

    def clear_reference(self) -> None:
        with self._lock:
            self._reference_embedding = None

    def score(
        self,
        cloaked_frame_bgr: np.ndarray,
        clean_frame_bgr: Optional[np.ndarray] = None,
        reference_embedding: Optional[np.ndarray] = None,
        face_bbox: Optional[BBox] = None,
        detect_face: bool = True,
        compute_ssim_score: bool = False,
    ) -> ProtectionScoreResult:
        """Compute live cosine similarity, protection score [0-100], and inference time."""
        t_start = time.perf_counter()

        with self._lock:
            ref_emb = (
                np.asarray(reference_embedding, dtype=np.float32).reshape(-1)
                if reference_embedding is not None
                else self._reference_embedding
            )

        if ref_emb is None:
            if clean_frame_bgr is None:
                raise ValueError(
                    "Provide 'clean_frame_bgr', 'reference_embedding', or call set_reference_frame() first."
                )
            ref_emb, _ = self._extract_from_frame(
                clean_frame_bgr, face_bbox=face_bbox, detect_face=detect_face
            )

        cloak_emb, cloak_det = self._extract_from_frame(
            cloaked_frame_bgr, face_bbox=face_bbox, detect_face=detect_face
        )

        ssim_val: Optional[float] = None
        if compute_ssim_score and clean_frame_bgr is not None:
            ssim_val = compute_ssim(clean_frame_bgr, cloaked_frame_bgr, face_bbox=face_bbox)

        inference_ms = (time.perf_counter() - t_start) * 1000.0

        if ref_emb is None or cloak_emb is None:
            return ProtectionScoreResult(
                cosine_similarity=0.0,
                protection_score=0.0,
                is_protected=False,
                inference_ms=inference_ms,
                face_detected=False,
                ssim=ssim_val,
            )

        sim = cosine_similarity(ref_emb, cloak_emb)
        prot = map_similarity_to_protection(sim, threshold=self.threshold)
        return ProtectionScoreResult(
            cosine_similarity=sim,
            protection_score=prot,
            is_protected=bool(sim < self.threshold),
            inference_ms=inference_ms,
            face_detected=bool(cloak_det or face_bbox is not None),
            ssim=ssim_val,
        )

    def score_multi_face(
        self,
        cloaked_frame_bgr: np.ndarray,
        clean_frame_bgr: np.ndarray,
        face_bboxes: Optional[list[BBox]] = None,
        detect_face: bool = True,
        compute_ssim_score: bool = True,
    ) -> list[ProtectionScoreResult]:
        """Score one or more faces in a frame without crashing on 0, 1, or N faces."""
        if face_bboxes:
            return [
                self.score(
                    cloaked_frame_bgr,
                    clean_frame_bgr=clean_frame_bgr,
                    face_bbox=bbox,
                    detect_face=False,
                    compute_ssim_score=compute_ssim_score,
                )
                for bbox in face_bboxes
            ]

        return [
            self.score(
                cloaked_frame_bgr,
                clean_frame_bgr=clean_frame_bgr,
                face_bbox=None,
                detect_face=detect_face,
                compute_ssim_score=compute_ssim_score,
            )
        ]
