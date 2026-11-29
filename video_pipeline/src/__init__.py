"""Real-time adversarial face-cloaking video pipeline package."""

from .face_tracker import FaceRegion, FaceTracker
from .perturbation import PerturbationApplier
from .pipeline import CloakPipeline, FrameResult, PipelineMetrics
from .virtual_cam import VirtualCameraError, VirtualCameraOutput

__all__ = [
    "CloakPipeline",
    "FaceRegion",
    "FaceTracker",
    "FrameResult",
    "PerturbationApplier",
    "PipelineMetrics",
    "VirtualCameraError",
    "VirtualCameraOutput",
]
