"""Generate a realistic dummy adversarial perturbation tensor (.npy) for testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def generate_dummy_perturbation(size: int = 160, seed: int = 42) -> np.ndarray:
    """Create a normalized float32 (size, size, 3) perturbation in [-1.0, 1.0].

    Combines multi-frequency sinusoidal interference patterns, channel-coupled
    color shifts, and a soft facial-region emphasis envelope so it behaves
    similarly to a real universal adversarial perturbation during visual tests.
    """
    if size < 16:
        raise ValueError(f"size must be >= 16, got {size}")

    rng = np.random.default_rng(seed)
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    pert = np.zeros((size, size, 3), dtype=np.float32)
    freqs = (6.0, 11.0, 19.0, 29.0)

    for ch in range(3):
        layer = np.zeros((size, size), dtype=np.float32)
        for freq in freqs:
            theta = rng.uniform(0.0, np.pi)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            proj = xx * np.cos(theta) + yy * np.sin(theta)
            layer += np.sin(freq * np.pi * proj + phase).astype(np.float32)
        layer /= float(len(freqs))
        layer += 0.25 * rng.normal(0.0, 1.0, size=(size, size)).astype(np.float32)
        pert[:, :, ch] = layer

    # Emphasize central face features (eyes/nose/mouth region) with a soft envelope.
    envelope = np.exp(-1.4 * ((xx / 0.85) ** 2 + (yy / 0.95) ** 2)).astype(np.float32)
    pert *= envelope[:, :, None]

    # Zero-center and normalize peak magnitude to [-1.0, 1.0].
    pert -= pert.mean(axis=(0, 1), keepdims=True)
    max_abs = float(np.max(np.abs(pert)))
    if max_abs > 1e-8:
        pert /= max_abs

    return np.clip(pert, -1.0, 1.0).astype(np.float32)


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "perturbation.npy"

    parser = argparse.ArgumentParser(
        description="Generate a dummy float32 adversarial perturbation (.npy) for video_pipeline testing."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help=f"Output .npy file path (default: {default_out})",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=160,
        help="Spatial resolution (size x size x 3) of the perturbation (default: 160)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    pert = generate_dummy_perturbation(size=args.size, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, pert)

    print(f"Saved dummy perturbation to: {args.output}")
    print(
        f"  shape={pert.shape}, dtype={pert.dtype}, "
        f"min={pert.min():.4f}, max={pert.max():.4f}, mean={pert.mean():.6f}"
    )


if __name__ == "__main__":
    main()
