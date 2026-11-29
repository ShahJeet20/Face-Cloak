# ui/ — FaceCloak Dashboard (Person 4)

Real-time adversarial face-cloaking dashboard built with **PySide6**. Dark-mode, 3-panel video display with live cosine-similarity badge, protection score gauge, strength slider, and telemetry strip. Runs standalone via `--mock` mode with no camera or ML models required.

---

## Quick Start

```bash
cd Face-Cloak/ui

# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run in mock mode (no camera, no models)
python main.py --mock

# 4. Run headless unit tests
python -m pytest tests/ -v
# or
python -m unittest discover -s tests -v
```

---

## Usage

```
python main.py [OPTIONS]

Options:
  --mock                    Synthetic frames, no camera or models required
  --no-vcam                 Disable virtual camera output
  --perturbation PATH       Path to perturbation.npy (160×160×3, float32, [-1,1])
  --camera INDEX            OpenCV camera index (default: 0)
  --width INT               Capture width (default: 640)
  --height INT              Capture height (default: 480)
  --fps FLOAT               Target FPS (default: 30)
  --strength FLOAT          Initial perturbation strength 0.0–2.0 (default: 1.0)
  --scorer-throttle N       Run ProtectionScorer every N frames (default: 8)
```

**Keyboard shortcuts:**
- `Space` — Toggle cloak ON / OFF
- `R` — Toggle recording → `ui/recordings/demo_backup.mp4`

---

## File Layout

```
ui/
├── requirements.txt          # PySide6, opencv-python, numpy, Pillow
├── __init__.py
├── main.py                   # CLI entry point (argparse + QApplication)
├── src/
│   ├── __init__.py
│   ├── controls.py           # Sidebar widgets (toggle, slider, score cards, telemetry)
│   ├── upload_tab.py         # Phase 2 Photo Upload Cloaker tab + background worker
│   ├── video_panels.py       # 3-panel video strip + cosine similarity badge
│   ├── worker.py             # QThread workers (PipelineWorker, ScorerWorker, RecordingController)
│   └── main_window.py        # QMainWindow wiring Live Video + Photo Upload tabs
├── tests/
│   ├── __init__.py
│   └── test_ui.py            # Headless unit tests (QT_QPA_PLATFORM=offscreen)
└── pitch/
    ├── slides_outline.md     # 9-slide deck outline
    ├── roadmap_slide.md      # Phase 2 engineering roadmap slide
    ├── demo_script.md        # 3-minute live demo script + fallback plan
    └── qa_prep.md            # 10 anticipated Q&A pairs
```

---

## Integration Contracts

### Person 1 → UI (`video_pipeline/`)
```python
from video_pipeline.src.pipeline import CloakPipeline, FrameResult, PipelineMetrics

# FrameResult fields:
result.raw_frame          # np.ndarray  (H, W, 3) uint8 BGR
result.amplified_perturbation  # Optional[np.ndarray]
result.cloaked_frame      # np.ndarray  (H, W, 3) uint8 BGR
result.metrics            # PipelineMetrics(fps, det_ms, app_ms, vcam_ms, total_ms)

# Thread-safe control:
pipeline.set_enabled(bool)
pipeline.set_strength(float)   # 0.0 – 2.0
pipeline.toggle_enabled()
```

### Person 3 → UI (`evaluation/`)
```python
from evaluation.src.protection_score import ProtectionScorer, ProtectionScoreResult

scorer.set_reference_frame(clean_bgr, face_bbox=None)
result = scorer.score(cloaked_bgr, face_bbox=None)

# ProtectionScoreResult fields:
result.cosine_similarity   # float  [0, 1]
result.protection_score    # float  [0, 100]
result.is_protected        # bool   (cosine_sim < 0.60)
result.inference_ms        # float
result.ssim                # float  [0, 1]
```

Both integrations degrade gracefully to **mock mode** if the sibling package is not on `sys.path`.

---

## Mock Mode Details

When `--mock` is passed:
- **PipelineWorker** generates synthetic BGR frames (animated oval face-like blob) at the target FPS using only NumPy + OpenCV.
- **ScorerWorker** simulates a realistic trajectory: cosine similarity decays from 0.85 → 0.12 when cloak is ON, recovers to 0.85 when OFF.
- No webcam, no ML models, no virtual camera driver required.

---

## Running Unit Tests

```bash
# From Face-Cloak/ui/
python -m pytest tests/test_ui.py -v

# Or from Face-Cloak/ root:
python -m pytest ui/tests/test_ui.py -v
```

Tests covered:
1. `TestProtectionScoreCard` — colour thresholds (red/amber/green) for 5 score values
2. `TestStrengthSlider` — default value, set_value, step rounding, signal emission
3. `TestMockWorkerFrames` — shape/dtype of emitted frames, toggle does not crash
4. `TestScorerWorkerThrottle` — throttle ratio, dict keys, value ranges
5. `TestRecordingController` — start/stop, write frame, noop when not recording
6. `TestSimilarityBadge` — protected/matched state, value label, clamping
7. `TestVideoLabel` — valid frame, None, empty array

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| PySide6 (not PyQt6) | LGPL licence; same API; better Python 3.11 support |
| QThread (not asyncio) | OpenCV VideoCapture is blocking; QThread cleanly isolates the loop |
| Scorer throttled to every 8 frames | FaceNet inference ~12ms; 30fps × 8 = ~3 scorer calls/sec — plenty for live display |
| `QT_QPA_PLATFORM=offscreen` in tests | Allows CI headless runs with no X server or display driver |
| Dark `#1a1a1a` / `#00e676` palette | Maximum contrast on projector; matches adversarial-AI aesthetic |

---

## Phase 2 Implemented

- `src/upload_tab.py` — Dark-mode **Photo Upload Cloaker** tab wrapping `evaluation/src/upload_cloaker.py` on a background `QThread` (with `--mock` fallback), drag-and-drop/browse, Original vs. Cloaked preview, before/after Cosine Similarity, Protection Score, SSIM badges, and Save Cloaked Photo.
- `pitch/roadmap_slide.md` — Engineering roadmap slide covering GPU acceleration (`ONNX Runtime`), stronger ensembles (`ArcFace` + `AdaFace`), one-click Windows installer, and cross-platform virtual camera testing.
