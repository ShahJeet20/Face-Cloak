# Face-Cloak: Adversarial ML Core (`ml_core/`)

Universal adversarial perturbation generator (**Person 2** module) using EoT + DiffJPEG + PGD with perceptual constraints (`LPIPS` / `SSIM`).

## Structure

```text
ml_core/
├── main.py                      # CLI (`enroll`, `optimize`, `--synthetic`)
├── requirements.txt             # Python dependencies (Python 3.11+)
├── src/
│   ├── __init__.py
│   ├── enrollment.py            # Webcam enrollment + MTCNN 160x160 alignment
│   ├── models.py                # Frozen InceptionResnetV1 (VGGFace2) wrapper + centroid
│   ├── eot.py                   # Differentiable Expectation over Transformation
│   ├── diff_jpeg.py             # Self-contained differentiable JPEG (Q in [50, 95])
│   └── optimizer.py             # PGD optimizer, metrics/preview export & Person 3 hook
└── tests/
    └── test_ml_core.py          # Offline unit tests using synthetic tensors
```

---

## Setup Instructions (Windows, Python 3.11+)

From inside `ml_core/`:

```powershell
cd ml_core
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **NVIDIA GPU (optional):** If you have CUDA 12.1 and want GPU acceleration, install the CUDA PyTorch build before `pip install -r requirements.txt`:
> ```powershell
> pip install "torch>=2.2.0,<=2.3.0" "torchvision>=0.17.0,<=0.18.0" --index-url https://download.pytorch.org/whl/cu121
> ```

---

## Running Enrollment & Optimization

### 1. Run Unit Tests (Offline Synthetic)

```powershell
python -m unittest discover -s tests -v
```

### 2. Quick End-to-End Smoke Test (`--synthetic`)

Verifies FaceNet, LPIPS, EoT, DiffJPEG, and artifact exports without needing a webcam:

```powershell
python main.py optimize --synthetic
```

### 3. Real Enrollment + Optimization

```powershell
# Step 1: Capture ~15s of face angles from webcam (saves 160x160 RGB PNGs)
python main.py enroll --duration 15

# Step 2: Optimize universal perturbation (outputs perturbation.npy, metadata.json, preview.png)
python main.py optimize --input-dir data/enrollment --output-dir outputs
```

Or run on pre-saved face images without opening the webcam:

```powershell
python main.py optimize --input-dir path\to\face_images --output-dir outputs --perceptual lpips
```

### 4. Phase 2: Joint FaceNet + ArcFace Ensemble & Generator Mode

```powershell
# Joint FaceNet + ArcFace ensemble PGD (uses local ArcFace weights if present, else fallback surrogate)
python main.py optimize --synthetic --ensemble

# With explicit local ArcFace weights:
python main.py optimize --input-dir data/enrollment --ensemble --arcface-weights weights\arcface_ir_se50.pth

# Neural perturbation generator mode (exports perturbation.npy + generator.pt):
python main.py optimize --synthetic --mode generator
```

### 5. Phase 3: ONNX Export, Targeted Cloaking, TV Smoothness & Adaptive Ensemble

```powershell
# Smoothness-regularized PGD (--tv-weight suppresses pixel checkerboard artifacts)
python main.py optimize --synthetic --tv-weight 0.05

# Targeted decoy cloaking (push away from user identity & toward target decoy face)
python main.py optimize --input-dir data/enrollment --target-image path\to\decoy.jpg

# Adaptive ensemble + ArcFace weights diagnostic check
python main.py --check-weights
python main.py optimize --synthetic --ensemble --adaptive-ensemble

# Export Phase 3 CloakGenerator to ONNX (opset 17) + parity/latency check
python main.py optimize --synthetic --mode generator --export-onnx
```

---

## Team Integration Contracts

### Person 1 (`video_pipeline/`) — `perturbation.npy`
- Path: `ml_core/outputs/perturbation.npy`
- Shape & dtype: `(160, 160, 3)` `float32` in **RGB** order.
- Value range: Normalized to `[-1.0, 1.0]` by dividing the $[-\epsilon, \epsilon]$ perturbation by `eps` (default `eps = 16/255`).
- Test directly in `video_pipeline/`:
  ```powershell
  python main.py --perturbation ..\ml_core\outputs\perturbation.npy --base-epsilon 16 --no-vcam
  ```

### Person 3 (`evaluation/`) — `cloak_image()`
```python
from ml_core.src.optimizer import cloak_image

cloaked_bgr = cloak_image(
    image_bgr,
    perturbation_path="ml_core/outputs/perturbation.npy",
    strength=1.0,
)
```

### Person 4 (`ui/`) — Enrollment, Optimization & Metrics
- Invoke `EnrollmentCapturer` and `AdversarialOptimizer` directly or via CLI (`main.py enroll` / `main.py optimize`).
- Read `ml_core/outputs/metadata.json` for `clean_cosine_similarity`, `cloaked_cosine_similarity`, `robust_cloaked_cosine_similarity`, `final_ssim`, `final_lpips`, `eps`, and `runtime_sec`.
