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
    ONNXArcFaceBackend,
    RecognizerTransferResult,
    TargetedEvalResult,
    VictimRecognizer,
    cosine_similarity,
)
from .report_generator import compute_optional_lpips, generate_evaluation_report
from .robustness import (
    RobustnessConfig,
    RobustnessEvaluator,
    RoundTripResult,
    plot_stress_test_chart,
)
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
    "ONNXArcFaceBackend",
    "ProtectionScoreResult",
    "ProtectionScorer",
    "RecognizerTransferResult",
    "RobustnessConfig",
    "RobustnessEvaluator",
    "RoundTripResult",
    "TargetedEvalResult",
    "UploadCloakResult",
    "VictimRecognizer",
    "apply_face_cloak_bgr",
    "cloak_bgr_image",
    "cloak_clipboard_once",
    "cloak_uploaded_photo",
    "compute_optional_lpips",
    "compute_ssim",
    "cosine_similarity",
    "generate_evaluation_report",
    "map_similarity_to_protection",
    "plot_stress_test_chart",
    "watch_clipboard",
]
