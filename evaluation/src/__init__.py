"""Core evaluation modules for victim recognition, live scoring, and robustness."""

from .clipboard_cloaker import (
    ClipboardCloakResult,
    cloak_clipboard_once,
    watch_clipboard,
)
from .protection_score import (
    ProtectionScoreResult,
    ProtectionScorer,
    compute_ssim,
    map_similarity_to_protection,
)
from .recognizer import (
    ArcFaceBackend,
    ComparisonResult,
    FaceNetBackend,
    VictimRecognizer,
    cosine_similarity,
)
from .robustness import RobustnessConfig, RobustnessEvaluator, RoundTripResult
from .upload_cloaker import (
    UploadCloakResult,
    apply_face_cloak_bgr,
    cloak_bgr_image,
    cloak_uploaded_photo,
)

__all__ = [
    "ArcFaceBackend",
    "ClipboardCloakResult",
    "ComparisonResult",
    "FaceNetBackend",
    "ProtectionScoreResult",
    "ProtectionScorer",
    "RobustnessConfig",
    "RobustnessEvaluator",
    "RoundTripResult",
    "UploadCloakResult",
    "VictimRecognizer",
    "apply_face_cloak_bgr",
    "cloak_bgr_image",
    "cloak_clipboard_once",
    "cloak_uploaded_photo",
    "compute_ssim",
    "cosine_similarity",
    "map_similarity_to_protection",
    "watch_clipboard",
]
