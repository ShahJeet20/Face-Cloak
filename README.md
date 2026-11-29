# Face-Cloak 🛡️

**Real-Time Adversarial Facial Privacy Cloaking for Live Video & Photos**

Face-Cloak protects your biometric identity against unauthorized facial recognition systems (FaceNet, ArcFace) in real time—without visibly distorting your face. It applies imperceptible, mesh-warped adversarial perturbations to live webcam feeds (streamed via OBS Virtual Camera) and static photos, while surviving real-world platform compression like JPEG, resizing, blur, and lighting shifts.

---

## Key Highlights & Verified Benchmarks

| Metric                    | Verified Result           | Details                                                                 |
| :------------------------ | :------------------------ | :---------------------------------------------------------------------- |
| **Live Multi-Face Speed** | **~28.6 FPS** (`27.0 ms`) | Real-time 2-face mesh tracking + adaptive blend on CPU                  |
| **ONNX Neural Generator** | **36.9 FPS** (`23.4 ms`)  | `generator.onnx` live inference with async capture                      |
| **Protection Score**      | **95% Protected**         | Cosine similarity dropped to **`0.190`** (vs. `0.60` match threshold)   |
| **Visual Quality (SSIM)** | **0.9920**                | Virtually imperceptible to the human eye                                |
| **Platform Stress-Test**  | **100% Pass (9/9)**       | Survives JPEG Q=95→Q=30, 35% resize, Gaussian blur, and lighting jitter |

---

## Architecture (4-Module Monorepo)

```text
Face-Cloak/
├── ml_core/          # PGD & targeted perturbation optimization, neural generator, ONNX export
├── video_pipeline/   # MediaPipe Face Mesh warping, multi-face tracking, adaptive blend, async capture, OBS VCam
├── evaluation/       # FaceNet/ArcFace scoring, photo upload cloaker, platform stress-test & report generator
└── ui/               # PyQt desktop app (Live Video Cloak, Photo Upload Cloaker, Stress-Test & Report)
```
