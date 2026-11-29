# Face-Cloak: Video Pipeline (`video_pipeline/`)

Real-time adversarial face-cloaking video pipeline (**Person 1** module) for live video calls on Windows.

## Structure

```text
video_pipeline/
├── main.py                             # Standalone CLI + 3-panel OpenCV debug viewer
├── requirements.txt                    # Python dependencies (Python 3.11+)
├── scripts/
│   └── make_dummy_perturbation.py      # Generates test perturbation.npy
├── src/
│   ├── __init__.py
│   ├── face_tracker.py                 # MediaPipe face detection + EMA smoothing
│   ├── perturbation.py                 # Perturbation loader, ROI blender, amplified view
│   ├── virtual_cam.py                  # pyvirtualcam (OBS Virtual Camera) wrapper
│   └── pipeline.py                     # Core CloakPipeline class & telemetry
└── tests/
    └── test_pipeline.py                # Unit tests (no webcam/OBS required)
```

---

## Setup Instructions (Windows, Python 3.11+)

### 1. Create & Activate Virtual Environment

From inside `video_pipeline/`:

```powershell
cd video_pipeline
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. OBS Virtual Camera Setup (for Zoom / Google Meet / WhatsApp Desktop)

1. Install **OBS Studio (28 or newer)** from [obsproject.com](https://obsproject.com/).
   - OBS 28+ includes the native **OBS Virtual Camera** driver registered with Windows DirectShow/Media Foundation.
2. Open OBS Studio once and verify **Start Virtual Camera** works (you can stop it afterward; `pyvirtualcam` drives the OBS Virtual Camera backend directly once registered).
3. Run `python main.py` (without `--no-vcam`).
4. In Zoom, Google Meet, or WhatsApp Desktop, open **Video Settings** and select **OBS Virtual Camera** as your camera.

> **Testing without OBS:** Pass `--no-vcam` to skip opening the virtual camera:
> ```powershell
> python main.py --no-vcam
> ```

### 3. Generate Dummy Perturbation & Run

```powershell
python scripts/make_dummy_perturbation.py
python main.py --no-vcam

# Phase 2: Landmark-warped mesh mode with temporal anti-flicker stabilization
python main.py --no-vcam --mode mesh --anti-flicker

# Phase 3: Multi-face + adaptive luminance blending + threaded capture (+ optional generator)
python main.py --no-vcam --mode mesh --anti-flicker --max-faces 2 --adaptive-blend --async-capture
```

#### Debug Window Controls
- **Slider (`Strength x100`)**: Adjust strength from `0.00` to `2.00`
- **`t`**: Toggle cloak ON / OFF
- **`b`**: Toggle face bounding box overlay
- **`o`**: Toggle telemetry HUD overlay
- **`q` or `ESC`**: Quit

---

## Team Integration Contracts

### Person 2 (ML Core) — `perturbation.npy` Contract
- **Format:** NumPy `.npy` file containing a `float32` array.
- **Supported shapes:** `(H, W, 3)` (RGB), `(3, H, W)` (CHW), or `(1, 3, H, W)` (PyTorch NCHW).
- **Value range:** Normalized to `[-1.0, 1.0]` centered around `0.0`.
  - At `strength=1.0`, the pipeline scales the delta by `base_epsilon` (default `20.0` pixel levels in `[0, 255]`, configurable via `--base-epsilon`).
- **Hot-swapping at runtime:**
  ```python
  pipeline.update_perturbation("path/to/new_perturbation.npy")
  # or pass a numpy array directly:
  pipeline.update_perturbation(pert_tensor, input_color_space="RGB")
  ```

### Person 4 (UI) — `CloakPipeline` API Contract

```python
from video_pipeline.src.pipeline import CloakPipeline

pipeline = CloakPipeline(
    perturbation_path="video_pipeline/perturbation.npy",
    camera_index=0,
    width=640,
    height=480,
    fps=30,
    no_vcam=False,
)

with pipeline:
    while running:
        result = pipeline.process_frame()

        # 3-panel BGR frames (uint8, shape HxWx3)
        raw = result.raw_frame
        amplified = result.amplified_perturbation
        cloaked = result.cloaked_frame

        # Real measured metrics
        m = result.metrics
        print(m.fps, m.capture_ms, m.detect_ms, m.apply_ms, m.vcam_ms, m.total_ms)

        # Thread-safe live controls (safe to call from UI slider/toggle callbacks)
        pipeline.set_enabled(True)
        pipeline.set_strength(1.25)
```

`FrameResult` also supports dictionary-style access (`result["raw_frame"]`, `result["amplified_perturbation"]`, `result["cloaked_frame"]`, `result["metrics"]`).
