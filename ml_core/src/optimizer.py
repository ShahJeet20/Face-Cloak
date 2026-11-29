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

    eps: float = 14.0 / 255.0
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
    universal_multi_identity: Optional[bool] = None
    sim_threshold: float = 0.60
    epochs: Optional[int] = None
    l2_weight: float = 0.0
    onnx_output_path: Optional[Union[str, Path]] = None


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
    multi_identity_stats: Optional[Dict[str, Any]] = None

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
            "scale_format": "bounded_01",
            "scale_note": "Bounded L_inf delta in [-eps, +eps] for [0, 1] RGB space.",
        }
        if self.model_metrics is not None:
            payload["model_metrics"] = self.model_metrics
        if self.target_clean_sim is not None:
            payload["target_clean_sim"] = float(self.target_clean_sim)
        if self.target_cloaked_sim is not None:
            payload["target_cloaked_sim"] = float(self.target_cloaked_sim)
        if self.onnx_telemetry is not None:
            payload["onnx_telemetry"] = self.onnx_telemetry
        if self.multi_identity_stats is not None:
            payload["multi_identity_stats"] = self.multi_identity_stats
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
        dc_tint = ((cloaked_01 - clean_01).mean(dim=(2, 3)) ** 2).mean()
        if self.config.perceptual_metric == "lpips":
            lpips_fn = self._get_lpips_fn()
            lp = lpips_fn(2.0 * cloaked_01 - 1.0, 2.0 * clean_01 - 1.0).mean()
            ssim_pen = 1.0 - self._ssim_fn(cloaked_01, clean_01)
            return lp + 0.35 * ssim_pen + 0.25 * dc_tint
        return (1.0 - self._ssim_fn(cloaked_01, clean_01)) + 0.25 * dc_tint

    @torch.no_grad()
    def _prepare_targets(
        self,
        images: torch.Tensor,
        per_sample: Optional[bool] = None,
    ) -> Tuple[Union[torch.Tensor, List[torch.Tensor]], bool]:
        """Prepare either single centroid target or per-image identity targets.

        When ``per_sample is None``, automatically switches to multi-identity
        per-sample targets if ``mode == 'universal'`` or the input folder
        contains distinct people (min clean pairwise similarity < 0.65).
        """
        batch_size = max(1, self.config.batch_size)
        if isinstance(self.encoder, EnsembleFaceEncoder):
            sample_targets = [
                t.to(self.device)
                for t in self.encoder.compute_per_sample_embeddings(images, batch_size=batch_size)
            ]
            ref_embs = sample_targets[0]
        else:
            sample_targets = self.encoder.compute_per_sample_embeddings(
                images, batch_size=batch_size
            ).to(self.device)
            ref_embs = sample_targets

        use_multi = per_sample
        if use_multi is None:
            if self.config.mode == "universal":
                use_multi = True
            elif ref_embs.shape[0] >= 2:
                pair_sim = torch.matmul(ref_embs, ref_embs.T)
                use_multi = bool(float(pair_sim.min().item()) < 0.65)
            else:
                use_multi = False

        if use_multi:
            return sample_targets, True

        if isinstance(self.encoder, EnsembleFaceEncoder):
            assert isinstance(sample_targets, list)
            centroids = [
                torch.nn.functional.normalize(t.mean(dim=0, keepdim=True), p=2, dim=1)
                for t in sample_targets
            ]
            return centroids, False

        assert isinstance(sample_targets, torch.Tensor)
        centroid = torch.nn.functional.normalize(
            sample_targets.mean(dim=0, keepdim=True), p=2, dim=1
        )
        return centroid, False

    @staticmethod
    def _slice_targets(
        targets: Union[torch.Tensor, List[torch.Tensor]],
        idx: Optional[torch.Tensor],
        multi_identity: bool,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        if not multi_identity or idx is None:
            return targets
        if isinstance(targets, list):
            return [t[idx] for t in targets]
        return targets[idx]

    def _compute_similarity_loss(
        self,
        images_01: torch.Tensor,
        targets: Union[torch.Tensor, List[torch.Tensor]],
        adaptive: bool = False,
        balance_identities: bool = False,
    ) -> torch.Tensor:
        if isinstance(self.encoder, EnsembleFaceEncoder):
            assert isinstance(targets, list)
            total, _ = self.encoder.weighted_cosine_similarity(
                images_01,
                targets,
                adaptive=adaptive,
                balance_identities=balance_identities,
            )
            return total
        assert isinstance(targets, torch.Tensor)
        emb = self.encoder.embed(images_01)
        per_face = (emb * targets).sum(dim=1)
        if balance_identities and per_face.numel() > 1:
            # Focus gradient pressure on under-protected faces while avoiding over-distortion.
            hinge = torch.clamp(per_face + 0.05, min=0.0).mean()
            return 0.55 * hinge + 0.25 * per_face.max() + 0.20 * per_face.mean()
        return per_face.mean()

    @torch.no_grad()
    def _evaluate(
        self,
        images_01: torch.Tensor,
        targets: Union[torch.Tensor, List[torch.Tensor]],
        delta: torch.Tensor,
        eval_lpips: bool = True,
        decoy_targets: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        multi_identity: bool = False,
    ) -> Tuple[
        float,
        float,
        float,
        float,
        Optional[float],
        Optional[Dict[str, Dict[str, float]]],
        Optional[float],
        Optional[float],
        Optional[Dict[str, Any]],
    ]:
        """Measure clean vs. cloaked cosine similarity, robust similarity, SSIM, LPIPS, and target sims."""
        imgs = images_01.to(self.device)
        cloaked = torch.clamp(imgs + delta, 0.0, 1.0)
        robust_input = self.diff_jpeg(cloaked, quality=75) if self.diff_jpeg is not None else cloaked
        robust_aug = self.eot(robust_input)

        model_metrics: Optional[Dict[str, Dict[str, float]]] = None
        multi_stats: Optional[Dict[str, Any]] = None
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
            if multi_identity:
                primary_enc = self.encoder.encoders[0]
                primary_tgt = targets[0]
                per_face_cloak = (primary_enc.embed(cloaked) * primary_tgt).sum(dim=1)
                per_face_robust = (primary_enc.embed(robust_aug) * primary_tgt).sum(dim=1)
        else:
            assert isinstance(targets, torch.Tensor)
            per_face_clean = (self.encoder.embed(imgs) * targets).sum(dim=1)
            per_face_cloak = (self.encoder.embed(cloaked) * targets).sum(dim=1)
            per_face_robust = (self.encoder.embed(robust_aug) * targets).sum(dim=1)
            clean_cos = float(per_face_clean.mean().item())
            cloaked_cos = float(per_face_cloak.mean().item())
            robust_cos = float(per_face_robust.mean().item())

        if multi_identity:
            thr = float(self.config.sim_threshold)
            cloak_list = [float(v) for v in per_face_cloak.detach().cpu().tolist()]
            robust_list = [float(v) for v in per_face_robust.detach().cpu().tolist()]
            below_cnt = sum(1 for v in cloak_list if v < thr)
            multi_stats = {
                "num_faces": len(cloak_list),
                "threshold": thr,
                "mean_cloaked_similarity": float(sum(cloak_list) / max(1, len(cloak_list))),
                "max_cloaked_similarity": float(max(cloak_list)),
                "min_cloaked_similarity": float(min(cloak_list)),
                "max_robust_similarity": float(max(robust_list)),
                "faces_below_threshold": below_cnt,
                "fraction_below_threshold": float(below_cnt / max(1, len(cloak_list))),
            }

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
            multi_stats,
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
        targets, is_multi_id = self._prepare_targets(
            images, per_sample=cfg.universal_multi_identity
        )

        decoy_targets: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
        if target_image_01 is not None:
            t_img = target_image_01.unsqueeze(0) if target_image_01.ndim == 3 else target_image_01
            if t_img.ndim != 4 or t_img.shape[1:] != (3, 160, 160):
                raise ValueError(
                    f"Expected target_image_01 of shape (1, 3, 160, 160), got {tuple(t_img.shape)}."
                )
            decoy_targets, _ = self._prepare_targets(t_img.to(self.device), per_sample=False)

        use_generator = cfg.mode == "generator"
        generator: Optional[CloakGenerator] = None
        delta: Optional[torch.Tensor] = None

        if use_generator:
            generator = CloakGenerator(eps=cfg.eps).to(self.device)
            adam = torch.optim.AdamW(generator.parameters(), lr=cfg.lr, weight_decay=1e-4)
            best_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
        else:
            # Tiny symmetric initialization inside [-0.05*eps, 0.05*eps]
            delta = (torch.rand((1, 3, 160, 160), device=self.device) * 2.0 - 1.0) * (0.05 * cfg.eps)
            delta.requires_grad_(True)
            adam = torch.optim.Adam([delta], lr=cfg.lr)
            best_delta = delta.detach().clone()

        best_loss = float("inf")
        loss_history: List[float] = []

        if use_generator and cfg.epochs is not None and cfg.epochs > 0:
            assert generator is not None
            n_val = max(1, min(6, n_images // 6)) if n_images >= 6 else n_images
            perm_all = torch.randperm(n_images, device=self.device)
            if n_images >= 6:
                val_idx = perm_all[:n_val]
                train_idx = perm_all[n_val:]
            else:
                val_idx = perm_all
                train_idx = perm_all

            train_imgs = images[train_idx]
            train_tgts = self._slice_targets(targets, train_idx, multi_identity=is_multi_id)
            val_imgs = images[val_idx]
            val_tgts = self._slice_targets(targets, val_idx, multi_identity=is_multi_id)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                adam, T_max=max(1, int(cfg.epochs)), eta_min=max(1e-5, cfg.lr * 0.1)
            )
            bs = max(1, min(cfg.batch_size, train_imgs.shape[0]))
            for epoch in range(1, int(cfg.epochs) + 1):
                generator.train()
                ep_perm = torch.randperm(train_imgs.shape[0], device=self.device)
                ep_losses: List[float] = []
                for start in range(0, train_imgs.shape[0], bs):
                    b_idx = ep_perm[start : start + bs]
                    batch = train_imgs[b_idx]
                    batch_targets = self._slice_targets(train_tgts, b_idx, multi_identity=is_multi_id)

                    adam.zero_grad()
                    active_delta = generator(batch)
                    cloaked = torch.clamp(batch + active_delta, 0.0, 1.0)

                    cos_accum = torch.zeros((), device=self.device)
                    decoy_accum = torch.zeros((), device=self.device)
                    eot_n = max(1, cfg.eot_samples)
                    for _ in range(eot_n):
                        aug = self.eot(cloaked)
                        if self.diff_jpeg is not None:
                            aug = self.diff_jpeg(aug)
                        cos_accum = cos_accum + self._compute_similarity_loss(
                            aug,
                            batch_targets,
                            adaptive=cfg.adaptive_ensemble,
                            balance_identities=is_multi_id,
                        )
                        if decoy_targets is not None:
                            decoy_accum = decoy_accum + self._compute_similarity_loss(
                                aug, decoy_targets, adaptive=False
                            )

                    cos_loss = cos_accum / float(eot_n)
                    adv_loss = cos_loss - (
                        cfg.target_weight * (decoy_accum / float(eot_n))
                        if decoy_targets is not None
                        else 0.0
                    )
                    perc_loss = self._compute_perceptual_penalty(cloaked, batch)
                    total_loss = adv_loss + cfg.perceptual_weight * perc_loss
                    if cfg.tv_weight > 0.0:
                        total_loss = total_loss + cfg.tv_weight * compute_total_variation_loss(
                            active_delta, eps=cfg.eps
                        )
                    if cfg.l2_weight > 0.0:
                        total_loss = total_loss + cfg.l2_weight * (active_delta ** 2).mean()

                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
                    adam.step()
                    ep_losses.append(float(total_loss.item()))

                scheduler.step()
                generator.eval()
                with torch.no_grad():
                    val_res = generator(val_imgs)
                    val_cloaked = torch.clamp(val_imgs + val_res, 0.0, 1.0)
                    val_cos = float(
                        self._compute_similarity_loss(
                            val_cloaked, val_tgts, adaptive=False, balance_identities=False
                        ).item()
                    )
                    val_ssim = float(self._ssim_fn(val_cloaked, val_imgs).item())
                    mean_ep_loss = float(sum(ep_losses) / max(1, len(ep_losses)))
                    loss_history.append(mean_ep_loss)
                    val_score = val_cos + cfg.perceptual_weight * (1.0 - val_ssim)
                    if val_score < best_loss:
                        best_loss = val_score
                        best_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
                if show_progress:
                    print(
                        f"Epoch {epoch:2d}/{int(cfg.epochs)} | loss={mean_ep_loss:.4f} | "
                        f"val_cos={val_cos:.4f} | val_ssim={val_ssim:.4f}"
                    )
        else:
            iterator = tqdm(range(cfg.steps), desc="Optimizing cloak", disable=not show_progress)
            for _step in iterator:
                if n_images <= cfg.batch_size:
                    batch = images
                    batch_idx: Optional[torch.Tensor] = None
                else:
                    batch_idx = torch.randint(0, n_images, (cfg.batch_size,), device=self.device)
                    batch = images[batch_idx]
                batch_targets = self._slice_targets(targets, batch_idx, multi_identity=is_multi_id)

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
                        aug,
                        batch_targets,
                        adaptive=cfg.adaptive_ensemble,
                        balance_identities=is_multi_id,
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
                if cfg.l2_weight > 0.0:
                    total_loss = total_loss + cfg.l2_weight * (active_delta ** 2).mean()

                total_loss.backward()
                if use_generator:
                    assert generator is not None
                    torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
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
                        # Keep PGD delta roughly zero-centered per channel to avoid tinting.
                        delta.sub_(0.5 * delta.mean(dim=(2, 3), keepdim=True))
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
                gen_deltas = generator(images).clamp(-cfg.eps, cfg.eps)
                best_delta = gen_deltas.mean(dim=0, keepdim=True).clamp(-cfg.eps, cfg.eps)
                eval_delta = gen_deltas
        else:
            eval_delta = best_delta

        (
            clean_cos,
            cloaked_cos,
            robust_cos,
            final_ssim,
            final_lpips,
            model_metrics,
            target_clean_sim,
            target_cloaked_sim,
            multi_stats,
        ) = self._evaluate(
            images,
            targets,
            eval_delta,
            eval_lpips=eval_lpips,
            decoy_targets=decoy_targets,
            multi_identity=is_multi_id,
        )
        runtime_sec = time.perf_counter() - t_start

        # Save bounded L_inf delta directly in [-eps, +eps] ([0, 1] RGB space) for zero-rescaling blending.
        pert_rgb = (
            best_delta[0]
            .detach()
            .cpu()
            .permute(1, 2, 0)
            .numpy()
            .clip(-cfg.eps, cfg.eps)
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
            multi_identity_stats=multi_stats,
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
                    onnx_path = (
                        Path(cfg.onnx_output_path)
                        if cfg.onnx_output_path is not None
                        else (out_dir / "generator.onnx")
                    )
                    export_generator_onnx(generator, onnx_path, opset_version=17)
                    result.onnx_path = onnx_path
                    result.onnx_telemetry = verify_generator_onnx(generator, onnx_path)

            meta_path = out_dir / "metadata.json"
            meta_payload = result.to_metadata_dict()
            meta_payload["config"] = asdict(cfg)
            if meta_payload["config"].get("onnx_output_path") is not None:
                meta_payload["config"]["onnx_output_path"] = str(meta_payload["config"]["onnx_output_path"])
            meta_payload["encoder"] = self.encoder.name
            meta_json = json.dumps(meta_payload, indent=2)
            meta_path.write_text(meta_json, encoding="utf-8")
            result.metadata_path = meta_path
            if result.onnx_path is not None and result.onnx_path.parent.resolve() != out_dir.resolve():
                (result.onnx_path.parent / "metadata.json").write_text(meta_json, encoding="utf-8")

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

    eps_explicit = eps is not None
    meta: Dict[str, Any] = {}
    meta_path = pert_path.with_name("metadata.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if eps is None:
        eps = float(meta.get("eps", 14.0 / 255.0))

    max_abs_pert = float(np.max(np.abs(pert_rgb))) if pert_rgb.size > 0 else 0.0
    scale_format = str(meta.get("scale_format", "")).lower()
    if scale_format == "bounded_01":
        is_bounded_01 = True
    elif "normalized to [-1.0, 1.0]" in str(meta.get("scale_note", "")).lower():
        is_bounded_01 = False
    else:
        is_bounded_01 = 0.0 < max_abs_pert <= 0.25

    s = max(0.0, float(strength))
    if is_bounded_01:
        # Bounded [-eps, +eps] in [0, 1] space: apply clean_face + strength * perturbation cleanly.
        scale_255 = 255.0 * s
        max_clip = max(255.0, float(eps) * 255.0 * max(1.0, s))
    elif eps_explicit:
        scale_255 = float(eps) * 255.0 * s
        max_clip = 255.0
    else:
        # Legacy [-1.0, 1.0] normalized file: keep calibrated operating point.
        base_255 = min(float(eps) * 255.0, 6.5)
        curved_s = s if s <= 1.0 else (1.0 + 0.65 * (s - 1.0))
        scale_255 = min(10.5, base_255 * curved_s)
        max_clip = 10.5

    if scale_255 <= 0.0:
        return image_bgr.copy()

    pert_bgr = pert_rgb[:, :, ::-1]
    out = image_bgr.copy()
    frame_h, frame_w = out.shape[:2]

    boxes = _detect_face_boxes_bgr(out) if detect_face else None

    if boxes is None:
        # Either detect_face=False or input is already a close-up/160x160 crop.
        if not detect_face or (frame_h == 160 and frame_w == 160):
            resized = cv2.resize(pert_bgr, (frame_w, frame_h), interpolation=cv2.INTER_CUBIC)
            delta = np.clip(resized * scale_255, -max_clip, max_clip)
            blended = np.clip(out.astype(np.float32) + delta, 0.0, 255.0)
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
        resized = cv2.resize(pert_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
        delta = np.clip(resized * scale_255, -max_clip, max_clip)
        if w >= 16 and h >= 16:
            fx = max(1, int(round(w * 0.06)))
            fy = max(1, int(round(h * 0.06)))
            wx = np.ones(w, dtype=np.float32)
            wy = np.ones(h, dtype=np.float32)
            rx = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fx, dtype=np.float32)))
            ry = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fy, dtype=np.float32)))
            wx[:fx], wx[-fx:] = rx, rx[::-1]
            wy[:fy], wy[-fy:] = ry, ry[::-1]
            delta *= (wy[:, None] * wx[None, :])[:, :, None]
        roi = out[y1:y2, x1:x2].astype(np.float32)
        out[y1:y2, x1:x2] = np.clip(roi + delta, 0.0, 255.0).astype(np.uint8)

    return out
