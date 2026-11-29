# FaceCloak — Live Demo Script

**Duration:** 3 minutes  
**Setup:** FaceCloak dashboard open (`python main.py --no-vcam`), camera aimed at presenter's face, projector connected.

---

## 0:00 – 0:30 | Introduction

**Say:**
> "What you're looking at is FaceCloak — a real-time adversarial privacy system.  
> On the left panel you can see my raw webcam feed, in the middle we'll see the
> perturbation pattern, and on the right the cloaked output.  
> Notice the **cosine similarity badge** at the bottom right — right now it reads
> about **0.85**, which is what a face recognition system would see.
> That yellow line is the match threshold: anything above 0.60 means you're identified."

**Action:** Point at the badge — ensure the audience can see it.

---

## 0:30 – 1:30 | Cloak ON / OFF Toggle

**Say:**
> "Watch what happens when I enable cloaking."

**Action:** Click **🛡 CLOAK ON** (or press `Space`).

**Say (while protection score rises):**
> "The similarity badge is now dropping — watch it cross that yellow threshold line…
> We're now sitting at around **0.15** — the model thinks I'm nobody it's ever seen.
> My face looks identical to you, but the algorithm is completely confused."

**Pause 10 seconds.** Let the audience observe the numbers.

**Action:** Click **✗ CLOAK OFF**.

**Say:**
> "And the moment I turn cloaking off, similarity recovers — I'm matched again.
> This happens frame by frame, in real time, at **~25 FPS on a standard CPU**."

---

## 1:30 – 2:30 | Strength Slider + Protection Score

**Say:**
> "The **strength slider** controls how aggressively we perturb the face region.
> At strength 1.0 we're already protected — but let's push it higher."

**Action:** Click **🛡 CLOAK ON**. Slowly drag **Strength** from 1.0 → 1.8.

**Say:**
> "Protection score just hit **95%**. The perturbation in the middle panel gets more
> visible at high strength — that's the trade-off: invisibility vs robustness.
> At strength 1.0 the SSIM is above 0.98 — essentially lossless to human eyes."

**Action:** Drag Strength back to 1.0. Show SSIM recovering to ~0.99.

**Say:**
> "Even after JPEG compression, video encoding, or resizing by 50%, the protection
> holds. Person 3 ran the robustness benchmarks — the cosine similarity stays below
> 0.60 down to JPEG quality 55 and CRF 32."

---

## 2:30 – 3:00 | Wrap & Handoff

**Action (optional):** Press `R` to start recording, then press `R` again to stop.

**Say:**
> "We just recorded a demo clip to `demo_backup.mp4` for the submission.
> FaceCloak is a full four-module system: video pipeline, adversarial ML core,
> evaluation suite, and this dashboard — all running in one monorepo.
> Questions?"

---

## Fallback Plan

| Scenario | Recovery |
|----------|----------|
| Camera not detected | Add `--mock` flag: `python main.py --mock --no-vcam` — synthetic frames demonstrate all UI features |
| PySide6 crash | Show `demo_backup.mp4` in VLC on the projector |
| Low FPS (< 15) | Reduce window size; mention GPU would push to 60+ FPS |
| Similarity stays high | Confirm `perturbation.npy` exists: `python main.py --mock` will still demonstrate score collapse in mock mode |

---

## Technical Checks Before Demo

```
# 1. Verify install
pip install -r ui/requirements.txt

# 2. Run headless tests (all must pass)
python -m pytest ui/tests/ -v

# 3. Test mock mode
python main.py --mock --no-vcam

# 4. Test real camera (if available)
python main.py --no-vcam --camera 0

# 5. Record backup clip in mock mode
# (press R in the UI, record 30 s, press R again)
```
