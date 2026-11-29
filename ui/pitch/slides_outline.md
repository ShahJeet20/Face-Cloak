# FaceCloak — Pitch Deck Slide Outline

---

## Slide 1 — The Problem
**Title:** Your Face Is Being Harvested — Without Your Consent

- Facial recognition deployed at scale: surveillance cameras, social media scrapers, photo-upload databases
- A single unguarded photo can link you to every other photo of your face online
- Screenshots bypass consent: even if you delete a post, adversaries may have already captured your face
- **Key tension:** We share images freely; recognition AI never forgets

---

## Slide 2 — Adversarial ML Concept
**Title:** Imperceptible Pixels, Maximum Confusion

- Adversarial examples: small, human-invisible perturbations that dramatically shift a model's output
- Applied to faces: add a carefully computed noise pattern → recognition model sees a completely different identity
- The same cloaked face still looks normal to humans; cameras, printers, and screenshots transmit it faithfully
- Threat model: white-box (FaceNet) + transfer to black-box (ArcFace)

```
 Original photo         Cloaked photo         Model output
 ──────────────         ─────────────         ────────────
 [your face]      +Δ → [your face + noise] → "Unknown person"
 cosine sim: 0.85                              cosine sim: 0.15
```

---

## Slide 3 — System Architecture
**Title:** Four Modules, One Real-Time Pipeline

```
┌──────────────────┐    FrameResult    ┌──────────────────┐
│  video_pipeline  │ ────────────────► │       ui/        │
│  (Person 1)      │                   │   (Person 4)     │
│  MediaPipe det.  │                   │  PySide6 dashboard│
│  ROI perturbation│◄──────────────── │  ControlPanel    │
└──────────────────┘   set_enabled()   └────────┬─────────┘
                                                │ ProtectionScorer
         perturbation.npy                       │ (throttled)
              ▲                                 ▼
┌──────────────────┐              ┌──────────────────────┐
│    ml_core/      │              │     evaluation/      │
│   (Person 2)     │              │     (Person 3)       │
│  PGD + EoT +     │              │  FaceNet recognizer  │
│  DiffJPEG opt.   │              │  Protection scorer   │
│  Enrollment cap. │              │  Robustness curves   │
└──────────────────┘              └──────────────────────┘
```

---

## Slide 4 — The Optimization Engine
**Title:** PGD + Expectation over Transformations + DiffJPEG

**Core algorithm (ml_core/):**
1. **Enroll:** Capture 10–20 s webcam footage; extract 10+ face crops → embedding centroid  
2. **PGD attack:** Iteratively perturb an image to maximize distance from enrollment embedding  
   - Loss: `max(0, cos_sim(embed(x+δ), embed(x_ref)) − κ)` (impersonation margin)  
3. **EoT (Expectation over Transformations):** Average gradient across random augmentations (rotation, brightness, scale) → perturbation survives real-world variation  
4. **DiffJPEG:** Differentiable JPEG simulation in the loop → perturbation survives compression  
5. **Constraint:** `||δ||_∞ ≤ ε = 0.05` (imperceptible noise budget)

---

## Slide 5 — Match-Score Collapse
**Title:** Cosine Similarity: 0.85 → 0.15

| Condition | Cosine Similarity | Verdict |
|-----------|-------------------|---------|
| Raw face (no cloak) | 0.85 | ✗ Matched |
| Cloaked face (strength 1.0) | 0.15 | ✓ Protected |
| Cloaked + JPEG q=75 | 0.21 | ✓ Protected |
| Cloaked + resize 50% | 0.28 | ✓ Protected |
| Cloaked + H.264 CRF=28 | 0.34 | ✓ Protected |

Threshold for recognition: **0.60**

---

## Slide 6 — Robustness Curves (Person 3 Data)
**Title:** Perturbation Survives Real-World Degradation

- **JPEG compression:** Protection holds down to quality factor ~55  
- **Resize:** Protection holds down to 40% of original resolution  
- **H.264 video encoding:** Protection holds at CRF ≤ 32  
- Degradation measured as: `Δ cosine_sim vs. compression strength`  
- Charts: two line plots (sim vs. JPEG quality; sim vs. resize ratio) with threshold line at 0.60

---

## Slide 7 — Live Demo Cue
**Title:** See It Working — Real Time

> *[Switch to FaceCloak dashboard — `python main.py --no-vcam`]*

**Demo flow:**  
1. Face on camera — raw cosine similarity badge reads ~0.85 (red "MATCHED")  
2. Hit **CLOAK ON** — similarity drops live toward 0.15 (green "PROTECTED")  
3. Slide **Strength** from 1.0 → 2.0 — watch protection score climb to 95%  
4. Toggle cloak OFF and ON — badge responds in real time  
5. Hit **R** — start recording for `demo_backup.mp4`  

---

## Slide 8 — Limitations & Ethics
**Title:** Honest Caveats

**Limitations:**
- White-box only: optimized for FaceNet; partial transfer to ArcFace (~60–70%)  
- Aggressive JPEG (quality < 50) can degrade protection  
- Requires per-person enrollment (~30 s); not a plug-and-play universal cloak  
- Real-time CPU throughput: ~20–30 FPS; GPU recommended for production  

**Ethics:**
- **User consent is baked in:** you can only cloak your own enrolled face  
- Cannot be weaponized to cloak someone else's face without their enrollment session  
- Adversarial cloaking is a defensive privacy tool, not an attack on recognition infrastructure  
- Potential dual-use concern: bad actors could use it to evade surveillance — acknowledged  

---

## Slide 9 — Next Steps
**Title:** Where We Go From Here

| Priority | Work Item |
|----------|-----------|
| Short-term | ArcFace ensemble loss for stronger black-box transfer |
| Short-term | Persistent perturbation between sessions (cached `.npy`) |
| Medium | Mobile inference with TFLite/CoreML |
| Medium | Photo upload cloaker (Person 3 Phase 2) |
| Long-term | Adaptive perturbation that tracks face pose live |
| Long-term | Plugin for major photo-sharing apps |
