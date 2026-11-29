"""Phase 3 neural perturbation generator, ONNX export, and parity/latency verification."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch
import torch.nn as nn


class _ConvGNBlock(nn.Module):
    """3x3 Conv -> GroupNorm -> SiLU block safe for batch_size=1 and ONNX opset 17."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        groups = 4 if out_ch % 4 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CloakGenerator(nn.Module):
    """Multi-scale neural perturbation generator outputting zero-centered [-eps, eps] deltas."""

    def __init__(self, eps: float = 16.0 / 255.0, base_channels: int = 24) -> None:
        super().__init__()
        self.eps = float(eps)
        c = max(8, int(base_channels))
        c2 = c * 2

        self.e1 = nn.Sequential(_ConvGNBlock(3, c, stride=1), _ConvGNBlock(c, c, stride=1))
        self.e2 = nn.Sequential(_ConvGNBlock(c, c2, stride=2), _ConvGNBlock(c2, c2, stride=1))
        self.e3 = nn.Sequential(_ConvGNBlock(c2, c2, stride=2), _ConvGNBlock(c2, c2, stride=1))

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d2 = _ConvGNBlock(c2 * 2, c2, stride=1)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d1 = _ConvGNBlock(c2 + c, c, stride=1)

        self.head = nn.Conv2d(c, 3, kernel_size=3, stride=1, padding=1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        f1 = self.e1(images_01)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        g2 = self.d2(torch.cat([self.up2(f3), f2], dim=1))
        g1 = self.d1(torch.cat([self.up1(g2), f1], dim=1))
        raw = self.head(g1)
        # Zero-center each RGB channel spatially so the head cannot collapse into a flat color tint.
        raw = raw - raw.mean(dim=(2, 3), keepdim=True)
        return torch.tanh(raw) * self.eps


def export_generator_onnx(
    generator: CloakGenerator,
    output_path: Union[str, Path],
    opset_version: int = 17,
) -> Path:
    """Export ``CloakGenerator`` to ONNX with opset 17 and dynamic batch size."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    was_training = generator.training
    orig_device = next(generator.parameters()).device
    cpu_gen = generator.eval().to(torch.device("cpu"))
    dummy_in = torch.zeros((1, 3, 160, 160), dtype=torch.float32, device=torch.device("cpu"))

    try:
        torch.onnx.export(
            cpu_gen,
            dummy_in,
            str(out_path),
            export_params=True,
            opset_version=int(opset_version),
            do_constant_folding=True,
            input_names=["input"],
            output_names=["perturbation"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "perturbation": {0: "batch_size"},
            },
        )
    except Exception as exc:
        if "onnx" in str(exc).lower():
            raise ImportError(
                "Exporting CloakGenerator to ONNX requires the 'onnx' package. "
                "Install it with: pip install onnx onnxruntime"
            ) from exc
        raise
    finally:
        generator.to(orig_device)
        if was_training:
            generator.train()

    return out_path


@torch.no_grad()
def verify_generator_onnx(
    generator: CloakGenerator,
    onnx_path: Union[str, Path],
    num_benchmark_runs: int = 10,
) -> Dict[str, Any]:
    """Verify PyTorch vs ONNX Runtime parity and benchmark average CPU latency (ms/frame)."""
    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_file}")

    was_training = generator.training
    orig_device = next(generator.parameters()).device
    cpu_gen = generator.eval().to(torch.device("cpu"))

    sample_batch = torch.rand((2, 3, 160, 160), dtype=torch.float32)
    sample_single = sample_batch[:1]

    # Benchmark PyTorch CPU latency
    _ = cpu_gen(sample_single)  # warmup
    t0 = time.perf_counter()
    for _ in range(max(1, num_benchmark_runs)):
        _ = cpu_gen(sample_single)
    torch_ms = (time.perf_counter() - t0) * 1000.0 / max(1, num_benchmark_runs)

    torch_out = cpu_gen(sample_batch).numpy()

    generator.to(orig_device)
    if was_training:
        generator.train()

    telemetry: Dict[str, Any] = {
        "onnx_path": str(onnx_file),
        "torch_cpu_latency_ms": round(float(torch_ms), 3),
        "onnxruntime_available": False,
    }

    try:
        import onnxruntime as ort
    except ImportError:
        return telemetry

    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {input_name: sample_batch.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))

    single_np = sample_single.numpy()
    _ = sess.run(None, {input_name: single_np})  # warmup
    t1 = time.perf_counter()
    for _ in range(max(1, num_benchmark_runs)):
        _ = sess.run(None, {input_name: single_np})
    ort_ms = (time.perf_counter() - t1) * 1000.0 / max(1, num_benchmark_runs)

    telemetry.update(
        {
            "onnxruntime_available": True,
            "parity_max_abs_diff": max_abs_diff,
            "parity_passed": bool(max_abs_diff < 1e-4 and ort_out.shape == torch_out.shape),
            "onnx_cpu_latency_ms": round(float(ort_ms), 3),
        }
    )
    return telemetry
