# Stack Research: YOLOv4 Face Detection for COOP Training

**Domain:** Computer Vision - Face Detection with YOLOv4
**Researched:** 2026-03-16
**Confidence:** HIGH

## Recommended Stack

### Core Technologies

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| **PyTorch** | 2.5.1+ | Deep learning framework | Industry standard for CV research, excellent documentation, native YOLO support, Colab pre-installed |
| **Tianxiaomo/pytorch-YOLOv4** | Latest (4.5k+ stars) | YOLOv4 PyTorch implementation | Production-ready YOLOv4 with ONNX/TensorRT export, Apache-2.0 license, active maintenance |
| **Google Colab** | GPU runtime (T4/V100) | Development platform | Free GPU access, shareable notebooks, PyTorch pre-installed, ideal for educational demos |
| **Python** | 3.10+ | Programming language | PyTorch 2.5+ requires Python 3.10+, Colab supports natively |

### Supporting Libraries

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| **torchvision** | 0.20.1+ | Vision utilities and transforms | Required for data preprocessing and augmentation |
| **opencv-python** | 4.10.0+ | Image processing and visualization | Load images, draw bounding boxes, preprocessing |
| **numpy** | 2.0+ | Numerical computing | Array operations, coordinate transformations |
| **pillow** | 10.0+ | Image format handling | PGM to PNG conversion (Yale dataset format) |
| **pandas** | 2.0+ | Data manipulation | Metric storage, CSV exports for results |
| **scikit-learn** | 1.5+ | K-Fold cross-validation | `StratifiedKFold` for robust small-dataset evaluation |
| **matplotlib** | 3.9+ | Visualization | Training curves, ROC/PR curves, confusion matrix |
| **seaborn** | 0.13+ | Enhanced visualization | Heatmaps for confusion matrix, styled plots |
| **tqdm** | 4.66+ | Progress bars | Training progress monitoring |
| **pyyaml** | 6.0+ | Configuration files | data.yaml for YOLO training configuration |

### Development Tools

| Tool | Purpose | Notes |
|------|---------|-------|
| **TensorRT** | Optional inference acceleration | Export via ONNX from pytorch-YOLOv4 for 2-3x speedup |
| **ONNX** | Model interoperability | Intermediate format for TensorRT export |
| **wandb** | Optional experiment tracking | Useful for multiple K-Fold runs, not required |

## Installation

### Google Colab (Primary Environment)

```bash
# Core PyTorch with CUDA 11.8 support (Colab standard)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# YOLOv4 implementation (clone and install)
git clone https://github.com/Tianxiaomo/pytorch-YOLOv4.git
cd pytorch-YOLOv4
pip install -r requirements.txt

# Supporting libraries (may already be in Colab)
pip install opencv-python numpy pandas scikit-learn matplotlib seaborn pyyaml tqdm pillow
```

### Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install with specific versions for reproducibility
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python==4.10.0.84 numpy==2.2.0 pandas==2.2.0 scikit-learn==1.6.0
pip install matplotlib==3.9.0 seaborn==0.13.0 pyyaml==6.0.1 tqdm==4.66.0 pillow==10.4.0
```

## Alternatives Considered

| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| **Tianxiaomo/pytorch-YOLOv4** | **Ultralytics/YOLOv8** | If project accepts modern YOLO variant instead of strict YOLOv4 requirement; YOLOv8 has better documentation and active maintenance |
| **Tianxiaomo/pytorch-YOLOv4** | **WongKinYiu/yolov4** | If you need exact paper implementation; note: may have steeper learning curve |
| **Tianxiaomo/pytorch-YOLOv4** | **AlexeyAB/darknet** | If C/C++ implementation is acceptable; NOT PyTorch-native, harder to integrate with Colab workflows |

## What NOT to Use

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| **TensorFlow/Keras YOLOv4** | Less community support for YOLOv4 specifically; ecosystem favors PyTorch for object detection | PyTorch-based implementations |
| **KerasCV** | Limited YOLOv4 support; better suited for classification tasks | PyTorch YOLOv4 implementations |
| **Simple train/test split** | Yale dataset is too small (~165 images); single split yields unreliable metrics | K-Fold cross-validation (K=5 or K=10) |
| **YOLOv5 Ultralytics** | YOLOv4 architecture is specified in requirements; YOLOv5 is different architecture | Tianxiaomo/pytorch-YOLOv4 |
| **Random split** | May introduce data leakage (same subject across train/test) | Stratified K-Fold by subject ID |
| **Custom dataset classes** | YOLO ecosystem expects specific format; reinventing causes integration pain | Standard YOLO format (TXT annotations + data.yaml) |

## Stack Patterns by Variant

**If training time exceeds 4 hours:**
- Use ONNX export + TensorRT inference
- Reduce image size from 640 to 416
- Reduce batch size to 8 if OOM occurs
- Use pre-trained COCO weights for transfer learning

**If GPU memory is insufficient (Colab T4 with 16GB):**
- Reduce batch size to 8 (from default 16)
- Reduce image size to 320 or 416
- Enable gradient accumulation to simulate larger batch size
- Use `torch.cuda.empty_cache()` between folds

**If educational value is higher priority:**
- Keep architecture modular (backbone/neck/head separation)
- Add extensive comments explaining each YOLOv4 component
- Include visualization of feature maps
- Implement loss function from scratch for demonstration

## Version Compatibility

| Package A | Compatible With | Notes |
|-----------|-----------------|-------|
| PyTorch 2.5+ | Python 3.10+, CUDA 11.8+ | Colab uses CUDA 11.8 by default |
| torchvision 0.20.1+ | PyTorch 2.5+ | Must match PyTorch version |
| pytorch-YOLOv4 | PyTorch 1.8+ | Tested with 2.5, compatible |
| scikit-learn 1.6+ | numpy 1.19+ | For K-Fold utilities |
| opencv-python 4.10+ | numpy 1.18+ | For image processing |

### Colab Environment Verification

Colab typically provides:
- Python 3.10.x
- CUDA 11.8 / cuDNN 8.6
- PyTorch 2.x (check with `torch.__version__`)

Always verify with:
```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
```

## Sources

- **PyTorch** — Official documentation at pytorch.org (installation commands, version requirements, CUDA compatibility) [HIGH]
- **Tianxiaomo/pytorch-YOLOv4** — GitHub repository (4.5k+ stars, Apache-2.0, ONNX/TensorRT support) [HIGH]
- **Ultralytics/ultralytics** — GitHub repository (modern YOLO implementation, YOLOv8/YOLOv26, Python>=3.8 requirement) [HIGH]
- **AlexeyAB/darknet** — GitHub repository (original C/C++ YOLOv4, reference implementation) [MEDIUM]
- **PRD_YOLOv4_Yale_Dataset.md** — Project requirements (specified libraries, performance targets) [HIGH]

---
*Stack research for: YOLOv4 Face Detection for COOP Training*
*Researched: 2026-03-16*
