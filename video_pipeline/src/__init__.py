"""Real-time adversarial face-cloaking video pipeline package."""

from .camera import ThreadedCamera
from .face_tracker import FaceRegion, FaceTracker
from .perturbation import (
    LiveGeneratorBackend,
    PerturbationApplier,
    compute_adaptive_blend_weights,
)
from .pipeline import CloakPipeline, FrameResult, PipelineMetrics
from .virtual_cam import VirtualCameraError, VirtualCameraOutput

__all__ = [
    "CloakPipeline",
    "FaceRegion",
    "FaceTracker",
    "FrameResult",
    "LiveGeneratorBackend",
    "PerturbationApplier",
    "PipelineMetrics",
    "ThreadedCamera",
    "VirtualCameraError",
    "VirtualCameraOutput",
    "compute_adaptive_blend_weights",
]
