"""Face-Cloak Evaluation & Screenshot Defense module (Person 3)."""

from .src import (
    ClipboardCloakResult,
    ComparisonResult,
    FaceNetBackend,
    ProtectionScoreResult,
    ProtectionScorer,
    RobustnessConfig,
    RobustnessEvaluator,
    RoundTripResult,
    UploadCloakResult,
    VictimRecognizer,
    cloak_clipboard_once,
    cloak_uploaded_photo,
    compute_ssim,
    map_similarity_to_protection,
    watch_clipboard,
)

__all__ = [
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
    "cloak_clipboard_once",
    "cloak_uploaded_photo",
    "compute_ssim",
    "map_similarity_to_protection",
    "watch_clipboard",
]
