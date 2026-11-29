# FaceCloak — Q&A Preparation

Anticipated questions from the audience / evaluators, with prepared answers.

---

## 1. "What if the attacker knows you're using FaceCloak and adapts?"

**Short answer:** Our perturbation is computed offline via white-box PGD against FaceNet. An adaptive attacker who knows we're using FaceCloak could try to detect and strip the perturbation. However:

- The perturbation is `ε = 0.05` in L∞ — below typical denoising thresholds
- DiffJPEG and EoT make the perturbation robust to the most common signal-processing attacks (compression, blur)
- A fully adaptive attacker with access to your enrolled embedding could theoretically compute a counter-perturbation, but that requires stealing your private enrollment data
- Future work: adversarially robust perturbation generation (Carlini–Wagner or certified defenses)

---

## 2. "Does it work on ArcFace or other recognition models?"

**Short answer:** Partially — 60–70% transfer rate.

- FaceCloak optimizes against FaceNet (InceptionResnetV1, vggface2 weights)
- Person 3's robustness evaluation tests against ArcFace (InsightFace) for black-box transfer
- Full transferability would require an ensemble loss combining both models during optimization
- This is the primary next-step item on our roadmap

---

## 3. "Won't heavy JPEG compression destroy the perturbation?"

**Short answer:** DiffJPEG mitigation helps significantly; below quality 55, protection degrades.

- We simulate JPEG in the PGD loop using a differentiable JPEG approximation (`diff_jpeg.py`)
- Robustness curve (Person 3): protection holds at JPEG quality ≥ 55, CRF ≤ 32
- WhatsApp and Facebook compress at quality ~85 — well within our safe zone
- Extreme compression (quality < 50) can degrade protection to cosine sim ~0.55 — still near the threshold, but no longer guaranteed

---

## 4. "Could someone use this to evade law enforcement surveillance?"

**Short answer:** We've built in a consent gate; misuse is acknowledged but limited by design.

- Enrollment requires the cloaked person to actively participate (10–20 s webcam session)
- You can only cloak your *own* enrolled identity; it won't cloak a stranger's face
- The perturbation is face-specific and face-region-only — a full-body or scene won't be anonymized
- Ethical disclosure: like any privacy tool (VPN, encryption), dual-use potential exists. We believe consent-gated privacy tools are net-positive.

---

## 5. "Why FaceNet and not a more modern model?"

**Short answer:** FaceNet (InceptionResnetV1 / vggface2) is widely used, open-source, and runs on CPU. Modern models (ArcFace, AdaFace, CosFace) are on our roadmap.

- Open research datasets (VGGFace2, LFW) show FaceNet achieves 99.6% accuracy — still industry-relevant
- Many deployed systems use FaceNet-class models (Clearview AI, law enforcement tools)
- Extending to ArcFace: `facenet-pytorch` can be replaced with InsightFace ONNX models with minimal API changes (Person 3 has the stub)

---

## 6. "Is 20–30 FPS actually real-time? That seems slow."

**Short answer:** Yes — video is typically 24–30 FPS; we match it on CPU. GPU pushes to 60+.

- Person 1's pipeline benchmarks: **94 FPS** (MediaPipe + no-face frame), **~25–30 FPS** with active face detection and perturbation application
- The bottleneck is MediaPipe face detection; we mitigate it by running detection on a 320px downscaled frame
- With a mid-range GPU (RTX 3060), inference drops from ~10ms to <2ms — well above 60 FPS
- Virtual camera (`pyvirtualcam`) adds ~0.5ms overhead when enabled

---

## 7. "What's the SSIM hit? Can you tell the face is cloaked?"

**Short answer:** At default strength 1.0, SSIM ≈ 0.98–0.99. Humans cannot see the difference.

- Perturbation ε = 0.05 (5% of pixel range) is below the human just-noticeable difference (JND) threshold of ~8%
- SSIM above 0.97 is considered "visually lossless" in image compression literature
- The amplified perturbation panel in the UI intentionally exaggerates the pattern for demonstrability — the actual cloaked output looks identical to the raw feed to human observers

---

## 8. "What happens if two different people enroll with the same camera?"

**Short answer:** Each person generates their own `perturbation.npy`. They don't interfere.

- Enrollment → embedding centroid → perturbation are all per-identity
- The monorepo supports saving named perturbation files (e.g., `alice_perturbation.npy`, `bob_perturbation.npy`)
- Loading the wrong perturbation will not cause a crash — it just won't cloak the right face effectively
- Future work: multi-identity enrollment and automatic perturbation selection based on detected face ID

---

## 9. "Screenshot defense — does that actually work?"

**Short answer:** Yes, for screenshots of a *cloaked* image. It doesn't retroactively protect unguarded photos.

- The screenshot defense (Person 3, Phase 2) means: when you export or share a cloaked image, the perturbation is baked into the pixels
- Any downstream recognition system (upload to Facebook, reverse-image search) will see the cloaked embedding, not the real one
- **Limitation:** existing unguarded photos of your face are not protected. FaceCloak is forward-looking — cloak before you share.

---

## 10. "How did you split the work across four people?"

| Person | Responsibility |
|--------|---------------|
| Person 1 | Real-time webcam pipeline, MediaPipe face detection, perturbation application, virtual camera |
| Person 2 | PGD + EoT + DiffJPEG optimization engine, enrollment capture, model wrappers |
| Person 3 | ProtectionScorer, robustness benchmarks (JPEG/resize/H.264), ArcFace evaluation |
| Person 4 | PySide6 dashboard, demo, pitch materials (this module) |

All four modules communicate via clean typed interfaces (`FrameResult`, `CloakArtifact`, `ProtectionScoreResult`) defined in the shared `schemas.py`. Each module runs standalone with mocks so development was truly parallel.
