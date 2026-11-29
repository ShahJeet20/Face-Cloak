"""Core ML building blocks for adversarial face cloaking."""

from .diff_jpeg import DiffJPEG
from .enrollment import EnrollmentCapturer, load_enrollment_images
from .eot import EoTConfig, EoTPipeline
from .models import ArcFaceWrapper, EnsembleFaceEncoder, FaceEncoder, FaceNetWrapper, resolve_device
from .optimizer import (
    AdversarialOptimizer,
    OptimizationConfig,
    OptimizationResult,
    PerturbationGenerator,
    cloak_image,
    save_preview_image,
)

__all__ = [
    "AdversarialOptimizer",
    "ArcFaceWrapper",
    "DiffJPEG",
    "EnrollmentCapturer",
    "EnsembleFaceEncoder",
    "EoTConfig",
    "EoTPipeline",
    "FaceEncoder",
    "FaceNetWrapper",
    "OptimizationConfig",
    "OptimizationResult",
    "PerturbationGenerator",
    "cloak_image",
    "load_enrollment_images",
    "resolve_device",
    "save_preview_image",
]
