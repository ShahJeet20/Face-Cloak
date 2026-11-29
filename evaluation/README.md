# Face-Cloak: Evaluation & Screenshot Defense (`evaluation/`)

Evaluation, live protection scoring, and robustness benchmarking suite (**Person 3** module).

## Structure

```text
evaluation/
├── main.py                        # CLI (`compare`, `robustness`, `roundtrip`)
├── requirements.txt               # Python dependencies (Python 3.11+)
├── src/
│   ├── __init__.py
│   ├── recognizer.py              # FaceNet (+ optional ArcFace) similarity evaluator
│   ├── protection_score.py        # Thread-safe live ProtectionScorer & SSIM helper
│   └── robustness.py              # JPEG, Resize, H.264 CRF sweeps, roundtrip & plots
└── tests/
    └── test_evaluation.py         # Offline unit tests (no webcam/dataset required)
```

---

## Setup Instructions (Windows, Python 3.11+)

From inside `evaluation/`:

```powershell
cd evaluation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional: Install `ffmpeg` on Windows (for H.264 CRF Video Compression Tests)

```powershell
winget install Gyan.FFmpeg
```

Reopen PowerShell afterward and verify `ffmpeg -version` works. If `ffmpeg` is not installed, `robustness` skips the H.264 CRF sweep cleanly with a warning instead of crashing.

### Optional: ArcFace Support

If your machine has C++ build tools / prebuilt wheels for InsightFace:

```powershell
pip install insightface onnxruntime
```

When `insightface` is absent, `VictimRecognizer` automatically falls back to FaceNet-only mode with a clear status message.

---

## Running Tests & Benchmarks

### 1. Run Offline Unit Tests

```powershell
python -m unittest discover -s tests -v
```

### 2. Run Synthetic Robustness Curve Benchmark

Generates `evaluation/results/robustness_results.csv` and `evaluation/results/robustness_curves.png` (downloads FaceNet VGGFace2 weights on first run):

```powershell
python main.py robustness --synthetic
```

### 3. Evaluate Real Folders / Perturbation File from Person 2

```powershell
python main.py robustness --clean-dir ..\ml_core\data\enrollment --perturbation ..\ml_core\outputs\perturbation.npy
```

### 4. Compare Single Pair or Real-World Round-Trip (WhatsApp / Instagram)

```powershell
python main.py compare --clean clean.jpg --cloaked cloaked.png
python main.py roundtrip --clean clean.jpg --cloaked cloaked.png --roundtrip whatsapp_downloaded.jpg
```

---

## Team Integration Contracts

### Person 4 (`ui/`) — Live `ProtectionScorer`

```python
from evaluation.src.protection_score import ProtectionScorer

scorer = ProtectionScorer()
scorer.set_reference_frame(clean_frame_bgr, face_bbox=face_bbox)

# Inside the live video loop (pass face_bbox from Person 1 to skip redundant MTCNN detection):
score_res = scorer.score(
    cloaked_frame_bgr,
    clean_frame_bgr=raw_frame_bgr,
    face_bbox=face_bbox,
    compute_ssim_score=True,
)
print(score_res.protection_score, score_res.cosine_similarity, score_res.is_protected, score_res.inference_ms)
```
