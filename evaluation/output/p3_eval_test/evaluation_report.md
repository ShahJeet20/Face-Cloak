# Face-Cloak Evaluation Benchmark Report

_Generated: 2026-11-29 22:05:05_

## 1. Executive Summary

| Metric | Value | Notes |
|---|---|---|
| **Clean Cosine Similarity** | `1.0000` | Uncloaked baseline identity match |
| **Cloaked Cosine Similarity** | `0.7872` | Match threshold = `0.60` |
| **Protection Score (%)** | `45.2%` | Higher = stronger identity evasion |
| **Perceptual Quality (SSIM)** | `0.9964` | 1.0000 = visually identical |
| **Perceptual Distance (LPIPS)** | `0.0014` | Lower = less perceptible change |
| **Stress-Test Survival Rate** | `0.0%` | Fraction of degradations remaining below threshold |

## 2. Cross-Model Transferability

| Recognizer | Status | Clean Sim | Cloaked Sim | Protection Score | Protected |
|---|---|---:|---:|---:|---|
| FaceNet | ok | 1.0000 | 0.7872 | 45.2% | No |

## 4. Platform Compression & Degradation Stress-Test

| Condition | Cosine Similarity | Protection Score (%) | SSIM | Protected |
|---|---:|---:|---:|---|
| Baseline (Cloaked) | 0.7872 | 45.2% | 0.9964 | FAIL |
| JPEG Q=95 | 0.7784 | 47.1% | 0.9891 | FAIL |
| JPEG Q=75 | 0.7834 | 46.0% | 0.9724 | FAIL |
| JPEG Q=50 | 0.7860 | 45.5% | 0.9654 | FAIL |
| JPEG Q=30 | 0.7803 | 46.7% | 0.9579 | FAIL |
| Resize 50% | 0.7855 | 45.6% | 0.9836 | FAIL |
| Resize 35% | 0.7979 | 43.0% | 0.9788 | FAIL |
| Gaussian Blur | 0.7843 | 45.8% | 0.9882 | FAIL |
| Brightness/Contrast | 0.7641 | 50.1% | 0.9116 | FAIL |

## 5. Robustness Curve

![Cosine Similarity vs. Platform Degradation](robustness_curve.png)
