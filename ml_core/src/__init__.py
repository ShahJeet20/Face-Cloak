"""Core ML building blocks for adversarial face cloaking."""

from .diff_jpeg import DiffJPEG
from .enrollment import EnrollmentCapturer, load_enrollment_images, load_single_face_image
from .eot import EoTConfig, EoTPipeline
from .generator import CloakGenerator, export_generator_onnx, verify_generator_onnx
from .models import ArcFaceWrapper, EnsembleFaceEncoder, FaceEncoder, FaceNetWrapper, resolve_device
from .optimizer import (
    AdversarialOptimizer,
    OptimizationConfig,
    OptimizationResult,
    PerturbationGenerator,
    cloak_image,
    compute_total_variation_loss,
    save_preview_image,
)

__all__ = [
    "AdversarialOptimizer",
    "ArcFaceWrapper",
    "CloakGenerator",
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
    "compute_total_variation_loss",
    "export_generator_onnx",
    "load_enrollment_images",
    "load_single_face_image",
    "resolve_device",
    "save_preview_image",
    "verify_generator_onnx",
]
