"""Core evaluation modules for victim recognition, live scoring, and robustness."""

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

__all__ = [
    "ArcFaceBackend",
    "ComparisonResult",
    "FaceNetBackend",
    "ProtectionScoreResult",
    "ProtectionScorer",
    "RobustnessConfig",
    "RobustnessEvaluator",
    "RoundTripResult",
    "VictimRecognizer",
    "compute_ssim",
    "cosine_similarity",
    "map_similarity_to_protection",
]
