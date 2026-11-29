"""Face-Cloak Evaluation & Screenshot Defense module (Person 3)."""

from .src import (
    ComparisonResult,
    FaceNetBackend,
    ProtectionScoreResult,
    ProtectionScorer,
    RobustnessConfig,
    RobustnessEvaluator,
    RoundTripResult,
    VictimRecognizer,
    compute_ssim,
    map_similarity_to_protection,
)

__all__ = [
    "ComparisonResult",
    "FaceNetBackend",
    "ProtectionScoreResult",
    "ProtectionScorer",
    "RobustnessConfig",
    "RobustnessEvaluator",
    "RoundTripResult",
    "VictimRecognizer",
    "compute_ssim",
    "map_similarity_to_protection",
]
