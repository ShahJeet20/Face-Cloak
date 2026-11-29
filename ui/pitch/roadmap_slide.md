# FaceCloak — Phase 2 Engineering Roadmap

**Title:** From Hackathon Prototype to Production Privacy Shield

---

## Roadmap Overview

| Pillar | Goal | Key Technologies | Target Outcome |
|---|---|---|---|
| **1. GPU Acceleration** | Real-time 60+ FPS with minimal CPU load | ONNX Runtime (`CUDA` / `DirectML` on Windows) | Offload FaceNet, ArcFace, and MediaPipe/neural generator inference from CPU to GPU |
| **2. Stronger Ensembles** | Robust transferability against unknown recognizers | ArcFace (`IR-SE50`), AdaFace, Black-Box API testing | Joint multi-backbone PGD/generator training + automated black-box API evaluation |
| **3. One-Click Installer** | Zero-setup desktop install for non-technical users | PyInstaller + Inno Setup + bundled OBS Virtual Cam check | Single `.exe` Windows installer with automatic virtual camera driver verification |
| **4. Cross-Platform Testing** | Reliable protection across OSes & video apps | macOS (`OBS` / `CoreMediaIO`), Linux (`v4l2loopback`) | End-to-end QA matrix on Zoom, Google Meet, Microsoft Teams, and WhatsApp Desktop |

---

## Detailed Milestones

### 1. GPU Acceleration (`ONNX Runtime: CUDA & DirectML`)
- Export `FaceNet`, `ArcFace`, and Phase 2 generator networks to **ONNX** (`opset 17`) with FP16 quantization.
- Run inference via **ONNX Runtime** using `CUDAExecutionProvider` (NVIDIA GPUs) and `DmlExecutionProvider` (DirectML for Intel/AMD/NVIDIA Windows laptops).
- **Impact:** Drops per-frame inference below `2 ms`, freeing CPU headroom for video conferencing apps (Zoom/Meet) and pushing throughput from ~25–30 FPS to **60+ FPS**.

### 2. Stronger Adversarial Ensembles (`ArcFace + AdaFace + Black-Box APIs`)
- Expand the Phase 2 `EnsembleFaceEncoder` beyond **FaceNet + ArcFace** to include **AdaFace** (quality-adaptive margin recognition widely used in low-resolution/webcam surveillance).
- Add automated **black-box transferability benchmarks** against commercial/cloud face verification APIs (e.g., AWS Rekognition, Azure Face, InsightFace `buffalo_l`).
- **Impact:** Ensures perturbations remain effective even when downstream scrapers upgrade or switch recognition backbones.

### 3. One-Click Windows Installer (`PyInstaller + Inno Setup`)
- Package the PySide6 dashboard, `video_pipeline/`, `evaluation/`, and pre-downloaded model weights using **PyInstaller** (`--onedir` bundle).
- Wrap with **Inno Setup** to create a signed `FaceCloak-Setup.exe` with Start Menu shortcuts, uninstaller, and a pre-flight check guiding OBS Virtual Camera activation.
- **Impact:** Eliminates Python virtual environments and CLI commands for non-technical privacy users.

### 4. Cross-Platform Virtual Camera & App Matrix
- **Windows:** `pyvirtualcam` + OBS Virtual Camera (Zoom, Meet, Teams, WhatsApp Desktop).
- **macOS:** OBS Virtual Camera / `CoreMediaIO` DAL/Camera Extension support (Apple Silicon & Intel).
- **Linux:** Kernel `v4l2loopback` virtual camera device (`/dev/video*`) tested in Chromium Meet, Zoom, and Teams.
- **Impact:** Consistent adversarial protection regardless of user OS or calling platform.
