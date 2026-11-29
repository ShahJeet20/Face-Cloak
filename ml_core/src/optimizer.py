"""Universal PGD adversarial perturbation optimizer, export, and Person 3 hook."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .diff_jpeg import DiffJPEG
from .eot import EoTPipeline
from .generator import CloakGenerator, export_generator_onnx, verify_generator_onnx
from .models import EnsembleFaceEncoder, FaceEncoder

# Backward-compatible Phase 2 alias
PerturbationGenerator = CloakGenerator


@dataclass(slots=True)
class OptimizationConfig:
    """Configuration for PGD / Adam-PGD / Generator adversarial optimization."""

    eps: float = 16.0 / 255.0
    steps: int = 100
    batch_size: int = 8
    lr: float = 0.005
    perceptual_metric: str = "lpips"  # "lpips" | "ssim"
    perceptual_weight: float = 0.5
    eot_samples: int = 1
    use_diff_jpeg: bool = True
    jpeg_quality_range: Tuple[int, int] = (50, 95)
    seed: int = 42
    mode: str = "pgd"  # "pgd" | "universal" | "generator"
    tv_weight: float = 0.0
    adaptive_ensemble: bool = False
    target_weight: float = 1.0
    export_onnx: bool = False


@dataclass(slots=True)
class OptimizationResult:
    """Outputs and measured evaluation metrics from optimization."""

    perturbation_tensor: torch.Tensor  # (1, 3, 160, 160) in [-eps, eps]
    perturbation_npy: np.ndarray  # (160, 160, 3) float32 RGB normalized in [-1.0, 1.0]
    clean_cosine_similarity: float
    cloaked_cosine_similarity: float
    robust_cloaked_cosine_similarity: float
    final_ssim: float
    final_lpips: Optional[float]
    eps: float
    runtime_sec: float
    loss_history: List[float]
    perturbation_path: Optional[Path] = None
    metadata_path: Optional[Path] = None
    preview_path: Optional[Path] = None
    generator_path: Optional[Path] = None
    onnx_path: Optional[Path] = None
    model_metrics: Optional[Dict[str, Dict[str, float]]] = None
    target_clean_sim: Optional[float] = None
    target_cloaked_sim: Optional[float] = None
    onnx_telemetry: Optional[Dict[str, Any]] = None

    def to_metadata_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "clean_cosine_similarity": float(self.clean_cosine_similarity),
            "cloaked_cosine_similarity": float(self.cloaked_cosine_similarity),
            "robust_cloaked_cosine_similarity": float(self.robust_cloaked_cosine_similarity),
            "final_ssim": float(self.final_ssim),
            "final_lpips": float(self.final_lpips) if self.final_lpips is not None else None,
            "eps": float(self.eps),
            "eps_255": float(self.eps * 255.0),
            "runtime_sec": float(self.runtime_sec),
            "perturbation_shape": list(self.perturbation_npy.shape),
            "perturbation_dtype": str(self.perturbation_npy.dtype),
            "scale_note": "Normalized to [-1.0, 1.0] RGB by dividing delta in [0, 1] space by eps.",
        }
        if self.model_metrics is not None:
            payload["model_metrics"] = self.model_metrics
        if self.target_clean_sim is not None:
            payload["target_clean_sim"] = float(self.target_clean_sim)
        if self.target_cloaked_sim is not None:
            payload["target_cloaked_sim"] = float(self.target_cloaked_sim)
        if self.onnx_telemetry is not None:
            payload["onnx_telemetry"] = self.onnx_telemetry
        return payload


def compute_total_variation_loss(delta: torch.Tensor, eps: float = 16.0 / 255.0) -> torch.Tensor:
    """Smooth Charbonnier Total Variation + high-frequency Laplacian roughness penalty."""
    scale = max(float(eps), 1e-6)
    d_norm = delta / scale
    dy = d_norm[:, :, 1:, :] - d_norm[:, :, :-1, :]
    dx = d_norm[:, :, :, 1:] - d_norm[:, :, :, :-1]
    tv = torch.sqrt(dy * dy + 1e-6).mean() + torch.sqrt(dx * dx + 1e-6).mean()

    # Second-order finite difference suppresses 1-px checkerboard oscillations.
    d2y = d_norm[:, :, 2:, :] - 2.0 * d_norm[:, :, 1:-1, :] + d_norm[:, :, :-2, :]
    d2x = d_norm[:, :, :, 2:] - 2.0 * d_norm[:, :, :, 1:-1] + d_norm[:, :, :, :-2]
    lap = 0.5 * (torch.sqrt(d2y * d2y + 1e-6).mean() + torch.sqrt(d2x * d2x + 1e-6).mean())
    return tv + lap


def _build_default_lpips(device: torch.device) -> nn.Module:
    import lpips

    model = lpips.LPIPS(net="alex", verbose=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


def _default_ssim(cloaked_01: torch.Tensor, clean_01: torch.Tensor) -> torch.Tensor:
    from pytorch_msssim import ssim

    return ssim(cloaked_01, clean_01, data_range=1.0, size_average=True)


def save_preview_image(
    clean_01: torch.Tensor,
    delta: torch.Tensor,
    output_path: Union[str, Path],
    amplification_gain: float = 4.0,
) -> Path:
    """Save a side-by-side preview PNG: Clean | Amplified Perturbation | Cloaked."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    clean_img = clean_01[0].detach().cpu().clamp(0.0, 1.0)
    delta_img = delta[0].detach().cpu()
    cloaked_img = torch.clamp(clean_img + delta_img, 0.0, 1.0)

    amp_img = torch.clamp(0.5 + delta_img * amplification_gain, 0.0, 1.0)

    def _to_bgr_uint8(t: torch.Tensor) -> np.ndarray:
        rgb = np.clip(np.round(t.permute(1, 2, 0).numpy() * 255.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    panels = [
        ("Clean", _to_bgr_uint8(clean_img)),
        (f"Amplified x{amplification_gain:.0f}", _to_bgr_uint8(amp_img)),
        ("Cloaked", _to_bgr_uint8(cloaked_img)),
    ]

    labeled = []
    for title, img in panels:
        # Upscale 160x160 -> 256x256 for comfortable visual inspection.
        up = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(up, (0, 0), (256, 26), (20, 20, 20), -1)
        cv2.putText(
            up, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA
        )
        labeled.append(up)

    combined = np.hstack(labeled)
    cv2.imwrite(str(out), combined)
    return out


class AdversarialOptimizer:
    """Optimizes a universal L_inf-bounded perturbation against frozen face encoders."""

    def __init__(
        self,
        encoder: FaceEncoder,
        config: Optional[OptimizationConfig] = None,
        eot: Optional[EoTPipeline] = None,
        diff_jpeg: Optional[DiffJPEG] = None,
        device: Optional[torch.device] = None,
        lpips_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        ssim_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.config = config if config is not None else OptimizationConfig()
        if self.config.perceptual_metric not in ("lpips", "ssim"):
            raise ValueError(
                f"Unsupported perceptual_metric '{self.config.perceptual_metric}'. "
                "Use 'lpips' or 'ssim'."
            )
        if self.config.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.config.eps}.")
        if self.config.mode not in ("pgd", "universal", "generator"):
            raise ValueError(
                f"Unsupported mode '{self.config.mode}'. Use 'pgd', 'universal', or 'generator'."
            )

        self.device = device if device is not None else next(encoder.parameters()).device
        self.encoder = encoder.to(self.device).eval()
        self.eot = (eot if eot is not None else EoTPipeline()).to(self.device)
        if diff_jpeg is not None:
            self.diff_jpeg: Optional[DiffJPEG] = diff_jpeg.to(self.device)
        elif self.config.use_diff_jpeg:
            self.diff_jpeg = DiffJPEG(quality_range=self.config.jpeg_quality_range).to(self.device)
        else:
            self.diff_jpeg = None

        self._lpips_fn = lpips_fn
        self._ssim_fn = ssim_fn if ssim_fn is not None else _default_ssim

    def _get_lpips_fn(self) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self._lpips_fn is None:
            self._lpips_fn = _build_default_lpips(self.device)
        return self._lpips_fn

    def _compute_perceptual_penalty(
        self,
        cloaked_01: torch.Tensor,
        clean_01: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.perceptual_metric == "lpips":
            lpips_fn = self._get_lpips_fn()
            return lpips_fn(2.0 * cloaked_01 - 1.0, 2.0 * clean_01 - 1.0).mean()
        return 1.0 - self._ssim_fn(cloaked_01, clean_01)

    @torch.no_grad()
    def _prepare_targets(self, images: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        batch_size = max(1, self.config.batch_size)
        if isinstance(self.encoder, EnsembleFaceEncoder):
            return [c.to(self.device) for c in self.encoder.compute_centroids(images, batch_size=batch_size)]
        return self.encoder.compute_centroid(images, batch_size=batch_size).to(self.device)

    def _compute_similarity_loss(
        self,
        images_01: torch.Tensor,
        targets: Union[torch.Tensor, List[torch.Tensor]],
        adaptive: bool = False,
    ) -> torch.Tensor:
        if isinstance(self.encoder, EnsembleFaceEncoder):
            assert isinstance(targets, list)
            total, _ = self.encoder.weighted_cosine_similarity(
                images_01, targets, adaptive=adaptive
            )
            return total
        assert isinstance(targets, torch.Tensor)
        emb = self.encoder.embed(images_01)
        return (emb * targets).sum(dim=1).mean()

    @torch.no_grad()
    def _evaluate(
        self,
        images_01: torch.Tensor,
        targets: Union[torch.Tensor, List[torch.Tensor]],
        delta: torch.Tensor,
        eval_lpips: bool = True,
        decoy_targets: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
    ) -> Tuple[
        float,
        float,
        float,
        float,
        Optional[float],
        Optional[Dict[str, Dict[str, float]]],
        Optional[float],
        Optional[float],
    ]:
        """Measure clean vs. cloaked cosine similarity, robust similarity, SSIM, LPIPS, and target sims."""
        imgs = images_01.to(self.device)
        cloaked = torch.clamp(imgs + delta, 0.0, 1.0)
        robust_input = self.diff_jpeg(cloaked, quality=75) if self.diff_jpeg is not None else cloaked
        robust_aug = self.eot(robust_input)

        model_metrics: Optional[Dict[str, Dict[str, float]]] = None
        if isinstance(self.encoder, EnsembleFaceEncoder):
            assert isinstance(targets, list)
            clean_t, clean_per = self.encoder.weighted_cosine_similarity(imgs, targets)
            cloak_t, cloak_per = self.encoder.weighted_cosine_similarity(cloaked, targets)
            robust_t, robust_per = self.encoder.weighted_cosine_similarity(robust_aug, targets)
            clean_cos = float(clean_t.item())
            cloaked_cos = float(cloak_t.item())
            robust_cos = float(robust_t.item())
            model_metrics = {
                name: {
                    "clean_cosine_similarity": float(clean_per[name].item()),
                    "cloaked_cosine_similarity": float(cloak_per[name].item()),
                    "robust_cloaked_cosine_similarity": float(robust_per[name].item()),
                }
                for name in clean_per
            }
        else:
            assert isinstance(targets, torch.Tensor)
            clean_cos = float((self.encoder.embed(imgs) * targets).sum(dim=1).mean().item())
            cloaked_cos = float((self.encoder.embed(cloaked) * targets).sum(dim=1).mean().item())
            robust_cos = float((self.encoder.embed(robust_aug) * targets).sum(dim=1).mean().item())

        target_clean_sim: Optional[float] = None
        target_cloaked_sim: Optional[float] = None
        if decoy_targets is not None:
            target_clean_sim = float(self._compute_similarity_loss(imgs, decoy_targets).item())
            target_cloaked_sim = float(self._compute_similarity_loss(cloaked, decoy_targets).item())

        final_ssim = float(self._ssim_fn(cloaked, imgs).item())

        final_lpips: Optional[float] = None
        if eval_lpips:
            lpips_fn = self._get_lpips_fn()
            final_lpips = float(lpips_fn(2.0 * cloaked - 1.0, 2.0 * imgs - 1.0).mean().item())

        return (
            clean_cos,
            cloaked_cos,
            robust_cos,
            final_ssim,
            final_lpips,
            model_metrics,
            target_clean_sim,
            target_cloaked_sim,
        )

    def optimize(
        self,
        enrollment_images_01: torch.Tensor,
        output_dir: Optional[Union[str, Path]] = None,
        show_progress: bool = True,
        eval_lpips: bool = True,
        target_image_01: Optional[torch.Tensor] = None,
    ) -> OptimizationResult:
        """Optimize a universal perturbation (PGD or neural generator) across enrolled crops."""
        if enrollment_images_01.ndim != 4 or enrollment_images_01.shape[1:] != (3, 160, 160):
            raise ValueError(
                f"Expected enrollment tensor of shape (N, 3, 160, 160), got {tuple(enrollment_images_01.shape)}."
            )

        t_start = time.perf_counter()
        cfg = self.config
        torch.manual_seed(cfg.seed)

        images = enrollment_images_01.to(self.device)
        n_images = images.shape[0]
        targets = self._prepare_targets(images)

        decoy_targets: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
        if target_image_01 is not None:
            t_img = target_image_01.unsqueeze(0) if target_image_01.ndim == 3 else target_image_01
            if t_img.ndim != 4 or t_img.shape[1:] != (3, 160, 160):
                raise ValueError(
                    f"Expected target_image_01 of shape (1, 3, 160, 160), got {tuple(t_img.shape)}."
                )
            decoy_targets = self._prepare_targets(t_img.to(self.device))

        use_generator = cfg.mode == "generator"
        generator: Optional[CloakGenerator] = None
        delta: Optional[torch.Tensor] = None

        if use_generator:
            generator = CloakGenerator(eps=cfg.eps).to(self.device)
            adam = torch.optim.Adam(generator.parameters(), lr=cfg.lr)
            best_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
        else:
            # Tiny symmetric initialization inside [-0.05*eps, 0.05*eps]
            delta = (torch.rand((1, 3, 160, 160), device=self.device) * 2.0 - 1.0) * (0.05 * cfg.eps)
            delta.requires_grad_(True)
            adam = torch.optim.Adam([delta], lr=cfg.lr)
            best_delta = delta.detach().clone()

        best_loss = float("inf")
        loss_history: List[float] = []

        iterator = tqdm(range(cfg.steps), desc="Optimizing cloak", disable=not show_progress)
        for _step in iterator:
            if n_images <= cfg.batch_size:
                batch = images
            else:
                idx = torch.randint(0, n_images, (cfg.batch_size,), device=self.device)
                batch = images[idx]

            adam.zero_grad()

            if use_generator:
                assert generator is not None
                active_delta = generator(batch)
                cloaked = torch.clamp(batch + active_delta, 0.0, 1.0)
            else:
                assert delta is not None
                active_delta = delta
                cloaked = torch.clamp(batch + delta, 0.0, 1.0)

            cos_accum = torch.zeros((), device=self.device)
            decoy_accum = torch.zeros((), device=self.device)
            eot_n = max(1, cfg.eot_samples)
            for _ in range(eot_n):
                aug = self.eot(cloaked)
                if self.diff_jpeg is not None:
                    aug = self.diff_jpeg(aug)
                cos_accum = cos_accum + self._compute_similarity_loss(
                    aug, targets, adaptive=cfg.adaptive_ensemble
                )
                if decoy_targets is not None:
                    decoy_accum = decoy_accum + self._compute_similarity_loss(
                        aug, decoy_targets, adaptive=False
                    )

            cos_loss = cos_accum / float(eot_n)
            adv_loss = cos_loss
            if decoy_targets is not None:
                adv_loss = cos_loss - cfg.target_weight * (decoy_accum / float(eot_n))

            perc_loss = self._compute_perceptual_penalty(cloaked, batch)
            total_loss = adv_loss + cfg.perceptual_weight * perc_loss
            if cfg.tv_weight > 0.0:
                total_loss = total_loss + cfg.tv_weight * compute_total_variation_loss(
                    active_delta, eps=cfg.eps
                )

            total_loss.backward()
            adam.step()

            with torch.no_grad():
                loss_val = float(total_loss.item())
                loss_history.append(loss_val)
                if use_generator:
                    assert generator is not None
                    if loss_val < best_loss:
                        best_loss = loss_val
                        best_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
                else:
                    assert delta is not None
                    delta.clamp_(-cfg.eps, cfg.eps)
                    if loss_val < best_loss:
                        best_loss = loss_val
                        best_delta = delta.detach().clone()

            if show_progress:
                iterator.set_postfix(
                    cos=f"{cos_loss.item():.3f}",
                    perc=f"{perc_loss.item():.3f}",
                    loss=f"{loss_val:.3f}",
                )

        if use_generator:
            assert generator is not None
            generator.load_state_dict(best_state)
            generator.eval()
            with torch.no_grad():
                gen_deltas = generator(images)
                best_delta = gen_deltas.mean(dim=0, keepdim=True).clamp(-cfg.eps, cfg.eps)

        (
            clean_cos,
            cloaked_cos,
            robust_cos,
            final_ssim,
            final_lpips,
            model_metrics,
            target_clean_sim,
            target_cloaked_sim,
        ) = self._evaluate(
            images, targets, best_delta, eval_lpips=eval_lpips, decoy_targets=decoy_targets
        )
        runtime_sec = time.perf_counter() - t_start

        # Normalize delta from [-eps, eps] to [-1.0, 1.0] float32 (160, 160, 3) RGB for Person 1.
        pert_rgb = (
            (best_delta[0].detach().cpu().permute(1, 2, 0).numpy() / cfg.eps)
            .clip(-1.0, 1.0)
            .astype(np.float32)
        )

        result = OptimizationResult(
            perturbation_tensor=best_delta.detach().cpu(),
            perturbation_npy=pert_rgb,
            clean_cosine_similarity=clean_cos,
            cloaked_cosine_similarity=cloaked_cos,
            robust_cloaked_cosine_similarity=robust_cos,
            final_ssim=final_ssim,
            final_lpips=final_lpips,
            eps=cfg.eps,
            runtime_sec=runtime_sec,
            loss_history=loss_history,
            model_metrics=model_metrics,
            target_clean_sim=target_clean_sim,
            target_cloaked_sim=target_cloaked_sim,
        )

        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            pert_path = out_dir / "perturbation.npy"
            np.save(pert_path, pert_rgb)
            result.perturbation_path = pert_path

            preview_path = out_dir / "preview.png"
            save_preview_image(images[:1], best_delta, preview_path)
            result.preview_path = preview_path

            if use_generator and generator is not None:
                gen_path = out_dir / "generator.pt"
                torch.save(generator.state_dict(), gen_path)
                result.generator_path = gen_path

                if cfg.export_onnx:
                    onnx_path = out_dir / "generator.onnx"
                    export_generator_onnx(generator, onnx_path, opset_version=17)
                    result.onnx_path = onnx_path
                    result.onnx_telemetry = verify_generator_onnx(generator, onnx_path)

            meta_path = out_dir / "metadata.json"
            meta_payload = result.to_metadata_dict()
            meta_payload["config"] = asdict(cfg)
            meta_payload["encoder"] = self.encoder.name
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            result.metadata_path = meta_path

        return result


_MTCNN_CACHE: Dict[str, Any] = {}


def _detect_face_boxes_bgr(image_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Detect face bounding boxes in BGR image using cached CPU MTCNN."""
    from .enrollment import create_mtcnn

    if "mtcnn" not in _MTCNN_CACHE:
        _MTCNN_CACHE["mtcnn"] = create_mtcnn(image_size=160, device=torch.device("cpu"))
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    boxes, probs = _MTCNN_CACHE["mtcnn"].detect(rgb)
    if boxes is None or len(boxes) == 0:
        return None
    valid = [b for b, p in zip(boxes, probs) if p is not None and float(p) >= 0.7]
    return np.array(valid, dtype=np.float32) if valid else None


def cloak_image(
    image_bgr: np.ndarray,
    perturbation_path: Union[str, Path],
    strength: float = 1.0,
    eps: Optional[float] = None,
    detect_face: bool = True,
) -> np.ndarray:
    """Apply a saved ``perturbation.npy`` onto ``image_bgr`` (Person 3 hook).

    Reads ``eps`` automatically from a sibling ``metadata.json`` when ``eps`` is
    omitted (falling back to ``16/255``), detects faces in full photos when
    ``detect_face=True``, and falls back cleanly when passed a 160x160 face crop.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr must be a non-empty uint8 BGR image.")

    pert_path = Path(perturbation_path)
    if not pert_path.exists():
        raise FileNotFoundError(f"Perturbation file not found: {pert_path}")

    pert_rgb = np.load(pert_path, allow_pickle=False).astype(np.float32)
    if pert_rgb.ndim != 3 or pert_rgb.shape[2] != 3:
        raise ValueError(f"Expected perturbation shape (H, W, 3), got {pert_rgb.shape}.")

    if eps is None:
        meta_path = pert_path.with_name("metadata.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            eps = float(meta.get("eps", 16.0 / 255.0))
        else:
            eps = 16.0 / 255.0

    scale_255 = float(eps) * 255.0 * float(strength)
    if scale_255 <= 0.0:
        return image_bgr.copy()

    pert_bgr = pert_rgb[:, :, ::-1]
    out = image_bgr.copy()
    frame_h, frame_w = out.shape[:2]

    boxes = _detect_face_boxes_bgr(out) if detect_face else None

    if boxes is None:
        # Either detect_face=False or input is already a close-up/160x160 crop.
        if not detect_face or (frame_h == 160 and frame_w == 160):
            resized = cv2.resize(pert_bgr, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
            blended = np.clip(out.astype(np.float32) + resized * scale_255, 0.0, 255.0)
            return blended.astype(np.uint8)
        return out

    for box in boxes:
        x1 = max(0, int(round(box[0])))
        y1 = max(0, int(round(box[1])))
        x2 = min(frame_w, int(round(box[2])))
        y2 = min(frame_h, int(round(box[3])))
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        resized = cv2.resize(pert_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        roi = out[y1:y2, x1:x2].astype(np.float32)
        out[y1:y2, x1:x2] = np.clip(roi + resized * scale_255, 0.0, 255.0).astype(np.uint8)

    return out
