# Phase 5: Inference & Visualization - Research

**Researched:** 2026-03-17
**Domain:** YOLOv4 inference pipeline, Non-Maximum Suppression, matplotlib/seaborn visualization, OpenCV detection overlay
**Confidence:** HIGH

## Summary

Phase 5 builds the inference and visualization layer on top of the trained YOLOv4 model (Phase 3) and evaluation metrics (Phase 4). The Tianxiaomo/pytorch-YOLOv4 framework already provides essential inference utilities: `do_detect()` in `tool/torch_utils.py` handles model inference with preprocessing, `post_processing()` in `tool/utils.py` handles confidence filtering and per-class NMS using `nms_cpu()`, and `plot_boxes_cv2()` provides basic OpenCV bounding box drawing. The framework's inference output format is a tuple of `(box_array, confs)` where `box_array` has shape `[batch, num, 1, 4]` with normalized coordinates and `confs` has shape `[batch, num, num_classes]`.

The visualization work requires matplotlib/seaborn for metric curves (loss curves, PR curves, ROC curves) and OpenCV for detection overlays on images. All required libraries are already installed in the environment: matplotlib 3.10.6, seaborn 0.13.2, opencv-python 4.12.0.88, and scikit-learn 1.7.2. The existing `compute_metrics.py` module already returns the data needed for PR curves (via `compute_precision_recall_f1` at multiple thresholds) and ROC curves (via `compute_auc_roc` which returns `fpr`, `tpr`, `thresholds` arrays). The training history dict from `train_model()` already tracks `train_loss` and `val_map` per epoch, which is exactly what the loss curve visualization needs.

The main implementation work involves: (1) wrapping the Tianxiaomo inference utilities into a clean Python API that loads a checkpoint, runs inference on test images, and returns standardized detection results, (2) implementing NMS with the required IoU threshold of 0.45 (the framework's `nms_cpu` already does this), (3) creating matplotlib visualization functions for loss curves, PR curves, and ROC curves, and (4) creating OpenCV visualization for drawing bounding boxes with confidence scores on test images.

**Primary recommendation:** Wrap the existing Tianxiaomo `do_detect()` and `post_processing()` functions into a clean inference pipeline script, reuse `compute_auc_roc()` for ROC data and run `compute_precision_recall_f1()` at multiple confidence thresholds for PR curves, and create separate visualization scripts using matplotlib/seaborn for charts and OpenCV for detection overlays.

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| INF-01 | Run inference on test images with trained model, obtain bounding box predictions with confidence scores | Tianxiaomo `do_detect()` handles preprocessing and model forward pass; `post_processing()` decodes raw outputs into boxes with confidence scores. Wrap these into `scripts/run_inference.py`. |
| INF-02 | Apply NMS with IoU threshold 0.45 to remove duplicate detections | Tianxiaomo `nms_cpu()` in `tool/utils.py` implements standard NMS. `post_processing()` already calls it with configurable `nms_thresh` parameter. Use 0.45 as the threshold. |
| INF-03 | Visualize loss curves (train/val loss per epoch) using matplotlib/seaborn | Training history from `train_model()` returns `{"train_loss": [...], "val_map": [...]}`. Plot with matplotlib line chart, dual y-axis for loss and mAP. |
| INF-04 | Visualize Precision-Recall curve at different confidence thresholds | Run `compute_precision_recall_f1()` at multiple thresholds (0.05 to 0.95 in steps of 0.05) and plot precision vs recall. Mark optimal F1 point. |
| INF-05 | Visualize ROC curve with AUC score | `compute_auc_roc()` already returns `fpr`, `tpr`, `thresholds`, `auc`. Plot directly with matplotlib. |
| INF-06 | Visualize sample predictions with bounding boxes and confidence scores using OpenCV | Tianxiaomo `plot_boxes_cv2()` provides base implementation. Enhance with cleaner styling, confidence text, and face class label. |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| torch | 2.9.1 | Model loading, inference, GPU acceleration | Already used throughout project for YOLOv4 |
| matplotlib | 3.10.6 | Loss curves, PR curves, ROC curves | Standard Python plotting library, already installed |
| seaborn | 0.13.2 | Enhanced plot styling and aesthetics | Built on matplotlib, provides cleaner defaults |
| opencv-python | 4.12.0.88 | Bounding box drawing on images, image I/O | Already used in framework, standard for CV tasks |
| numpy | 2.2.6 | Array operations for NMS, metric computation | Already used throughout project |
| scikit-learn | 1.7.2 | ROC curve data (already used in compute_metrics.py) | Already used for AUC/ROC computation |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| pillow | 11.3.0 | Image format conversion (PGM to RGB) | When loading Yale PGM images for visualization |
| torchvision | 0.24.1 | Image transforms, tensor-to-image conversion | Preprocessing images for inference |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| matplotlib | plotly | Interactive but adds dependency, not needed for static report images |
| OpenCV drawing | PIL/Pillow drawing | OpenCV is already in framework, more control over font rendering |
| Custom NMS | torchvision.ops.nms | GPU-accelerated but overkill for small dataset; framework NMS is tested |

**Installation:**
```bash
# All packages already installed - no additional installs needed
pip install matplotlib seaborn opencv-python numpy scikit-learn torch torchvision
```

## Architecture Patterns

### Recommended Project Structure
```
scripts/
    run_inference.py          # INF-01, INF-02: Inference pipeline with NMS
    visualize_training.py     # INF-03: Loss curve visualization
    visualize_metrics.py      # INF-04, INF-05: PR curve and ROC curve
    visualize_detections.py   # INF-06: Bounding box overlay on images
```

### Pattern 1: Inference Pipeline Wrapper
**What:** Wraps Tianxiaomo's `do_detect()` and `post_processing()` into a clean API that accepts a checkpoint path, image path(s), and configuration, returning standardized detection dicts.
**When to use:** Any time inference needs to be run on images.
**Example:**
```python
# Source: pytorch-YOLOv4/tool/torch_utils.py do_detect()
import sys
import cv2
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'pytorch-YOLOv4'))
from tool.torch_utils import do_detect
from tool.utils import post_processing, nms_cpu

def run_inference(
    model,
    image_path: str,
    conf_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    image_size: int = 416,
    use_cuda: bool = True,
) -> list:
    """Run inference on a single image and return detections.

    Returns list of dicts: [{"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int}]
    Box coordinates are absolute pixels relative to original image size.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    height, width = img.shape[:2]

    # Resize and convert for model input
    sized = cv2.resize(img, (image_size, image_size))
    sized = cv2.cvtColor(sized, cv2.COLOR_BGR2RGB)

    # do_detect returns list of bboxes per batch image
    # Each bbox: [x1_norm, y1_norm, x2_norm, y2_norm, obj_conf, cls_conf, cls_id]
    boxes_batch = do_detect(model, sized, conf_thresh, nms_thresh, use_cuda)
    boxes = boxes_batch[0]  # First (only) image in batch

    # Convert normalized coordinates to absolute pixel coordinates
    detections = []
    for box in boxes:
        detections.append({
            "bbox": [
                float(box[0] * width),
                float(box[1] * height),
                float(box[2] * width),
                float(box[3] * height),
            ],
            "confidence": float(box[4]),
            "class_id": int(box[6]),
        })

    return detections
```

### Pattern 2: Visualization Function Pattern
**What:** Each visualization function accepts data and an output path, creates the plot, saves to file, and optionally returns the figure for Colab inline display.
**When to use:** All visualization functions (loss curves, PR curves, ROC curves, detection overlays).
**Example:**
```python
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns

def plot_loss_curves(
    training_history: dict,
    output_path: str,
    show: bool = False,
) -> plt.Figure:
    """Plot training/validation loss curves.

    Args:
        training_history: Dict with 'train_loss' and 'val_map' lists.
        output_path: Path to save the figure (PNG).
        show: Whether to display inline (for Colab).

    Returns:
        matplotlib Figure object.
    """
    sns.set_style("whitegrid")

    fig, ax1 = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(training_history["train_loss"]) + 1)

    # Training loss on left y-axis
    color_loss = "#e74c3c"
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Training Loss", color=color_loss, fontsize=12)
    ax1.plot(epochs, training_history["train_loss"], color=color_loss,
             linewidth=2, label="Train Loss")
    ax1.tick_params(axis="y", labelcolor=color_loss)

    # Validation mAP on right y-axis
    ax2 = ax1.twinx()
    color_map = "#2ecc71"
    ax2.set_ylabel("Validation mAP@0.5", color=color_map, fontsize=12)
    ax2.plot(epochs, training_history["val_map"], color=color_map,
             linewidth=2, label="Val mAP@0.5")
    ax2.tick_params(axis="y", labelcolor=color_map)

    fig.suptitle("Training Loss and Validation mAP@0.5", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)

    return fig
```

### Pattern 3: Detection Format Standardization
**What:** Convert between Tianxiaomo's output format (normalized coords as list of 7-element lists) and the project's standard detection dict format used in `compute_metrics.py`.
**When to use:** Bridge between inference output and metrics computation input.
**Example:**
```python
def tianxiaomo_to_detection_dicts(
    boxes: list,
    image_width: int,
    image_height: int,
) -> list:
    """Convert Tianxiaomo detection format to standard detection dicts.

    Tianxiaomo format per box: [x1_norm, y1_norm, x2_norm, y2_norm, obj_conf, cls_conf, cls_id]
    Standard dict format: {"bbox": [x1, y1, x2, y2], "confidence": float, "class_id": int}

    Args:
        boxes: List of 7-element lists from post_processing()
        image_width: Original image width for denormalization
        image_height: Original image height for denormalization

    Returns:
        List of detection dicts compatible with compute_metrics.py
    """
    detections = []
    for box in boxes:
        detections.append({
            "bbox": [
                float(box[0] * image_width),
                float(box[1] * image_height),
                float(box[2] * image_width),
                float(box[3] * image_height),
            ],
            "confidence": float(box[4]),
            "class_id": int(box[6]),
        })
    return detections
```

### Anti-Patterns to Avoid
- **Re-implementing NMS from scratch:** The framework's `nms_cpu()` in `tool/utils.py` is already tested. Do not write a custom NMS implementation.
- **Mixing normalized and absolute coordinates:** Tianxiaomo outputs normalized [0,1] coordinates. Always denormalize before passing to `compute_metrics.py` which expects absolute pixel coordinates.
- **Hardcoding confidence thresholds:** Always make thresholds configurable parameters with sensible defaults (conf=0.25, nms=0.45).
- **Plotting without saving:** Always save figures to files before `plt.show()`. Colab sessions can disconnect mid-display.
- **Loading full model for visualization-only tasks:** Visualization functions that just plot data (loss curves, PR curves) should NOT require model loading. Only inference functions need the model.

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| Non-Maximum Suppression | Custom NMS algorithm | `tool/utils.nms_cpu()` from Tianxiaomo framework | Edge cases with identical scores, numerical precision, already tested |
| Model inference preprocessing | Custom image normalization | `tool/torch_utils.do_detect()` | Handles BGR/RGB, float/int, batch dimensions correctly |
| ROC curve data | Manual TPR/FPR computation | `sklearn.metrics.roc_curve` via `compute_auc_roc()` | Handles edge cases, ties, monotonicity |
| Precision-Recall at thresholds | Manual threshold sweep | `sklearn.metrics.precision_recall_curve` | Handles edge cases better than manual sweep |
| Plot styling | Manual matplotlib formatting | `seaborn.set_style("whitegrid")` | Consistent, professional styling with minimal code |

**Key insight:** The Tianxiaomo framework already handles the hard parts of inference (coordinate decoding, anchor offset calculation, multi-scale detection merging). The inference script should be a thin wrapper, not a reimplementation.

## Common Pitfalls

### Pitfall 1: Coordinate System Mismatch
**What goes wrong:** Tianxiaomo `post_processing()` returns normalized coordinates [0, 1], but `compute_metrics.py` expects absolute pixel coordinates [x1, y1, x2, y2]. Passing normalized coords to metrics yields near-zero IoU values and incorrect metrics.
**Why it happens:** Different conventions in detection frameworks (YOLO uses normalized, COCO uses absolute).
**How to avoid:** Always multiply by image width/height when converting from Tianxiaomo output to detection dicts. Add assertion: `assert all(c > 1.0 for c in bbox if image_size > 1)` for sanity checking.
**Warning signs:** All IoU values near 0.0, all predictions classified as FP.

### Pitfall 2: Inference Mode Not Set
**What goes wrong:** Running inference with model in training mode (model.train()) produces different batch norm behavior and worse results.
**Why it happens:** Forgetting to call `model.eval()` before inference, or the `do_detect()` call doesn't set it for all submodules.
**How to avoid:** The `do_detect()` function already calls `model.eval()`, but verify this explicitly. Also wrap in `torch.no_grad()` context.
**Warning signs:** Non-deterministic inference results, unusually noisy detections.

### Pitfall 3: Yale PGM Image Format
**What goes wrong:** OpenCV's `imread()` loads PGM images as grayscale (1 channel), but the model expects 3-channel RGB input.
**Why it happens:** Yale dataset uses PGM format (single channel grayscale).
**How to avoid:** Convert grayscale to 3-channel: `if len(img.shape) == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)`. Phase 1 may have already converted to PNG, but handle both cases.
**Warning signs:** Shape mismatch errors, model expecting 3 channels.

### Pitfall 4: matplotlib Backend in Headless Environment
**What goes wrong:** `plt.show()` crashes in headless environments (Colab without display, CI/CD).
**Why it happens:** Default matplotlib backend requires display.
**How to avoid:** Use `matplotlib.use('Agg')` at module top for non-interactive rendering. Save figures with `fig.savefig()` before any `plt.show()` call. Make `show` parameter optional.
**Warning signs:** `TclError: no display name`, `RuntimeError: main thread is not in main loop`.

### Pitfall 5: Large Image Counts in Batch Inference
**What goes wrong:** Loading all test images into GPU memory at once causes OOM on Colab.
**Why it happens:** Trying to batch all 33 validation images (per fold) into a single forward pass.
**How to avoid:** Process images one at a time or in small batches (batch_size=1 or 4). The `do_detect()` function handles single images.
**Warning signs:** CUDA OOM errors during inference.

### Pitfall 6: Confidence Threshold Too High for PR Curve
**What goes wrong:** PR curve has very few data points, looks like a step function rather than smooth curve.
**Why it happens:** Using too few or too high confidence thresholds when sweeping.
**How to avoid:** Sweep from 0.05 to 0.95 in steps of 0.05 (19 points minimum). Or use `sklearn.metrics.precision_recall_curve` which automatically selects thresholds.
**Warning signs:** PR curve with fewer than 5 data points.

## Code Examples

### Example 1: NMS with Tianxiaomo Framework
```python
# Source: pytorch-YOLOv4/tool/utils.py
from tool.utils import post_processing

# Model output is tuple: (box_array, confs)
# box_array: [batch, num_boxes, 1, 4] (normalized coords)
# confs: [batch, num_boxes, num_classes]

# post_processing applies conf_thresh filter + per-class NMS
conf_thresh = 0.25
nms_thresh = 0.45  # Required by INF-02

# Returns: list of lists per batch image
# Each detection: [x1_norm, y1_norm, x2_norm, y2_norm, obj_conf, cls_conf, cls_id]
bboxes_batch = post_processing(img, conf_thresh, nms_thresh, output)
```

### Example 2: PR Curve Using sklearn
```python
# Source: scikit-learn docs for precision_recall_curve
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt

# y_true: binary labels (1=TP, 0=FP) from IoU matching
# y_scores: confidence scores
precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
ap = average_precision_score(y_true, y_scores)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(recall, precision, linewidth=2, color="#3498db")
ax.fill_between(recall, precision, alpha=0.2, color="#3498db")
ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title(f"Precision-Recall Curve (AP={ap:.3f})", fontsize=14)
ax.set_xlim([0.0, 1.05])
ax.set_ylim([0.0, 1.05])
fig.savefig("pr_curve.png", dpi=150, bbox_inches="tight")
```

### Example 3: ROC Curve Visualization
```python
# Source: Already implemented in compute_metrics.py compute_auc_roc()
from scripts.compute_metrics import compute_auc_roc
import matplotlib.pyplot as plt

roc_result = compute_auc_roc(predictions, ground_truth, iou_threshold=0.5)
fpr = roc_result["fpr"]
tpr = roc_result["tpr"]
auc_score = roc_result["auc"]

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, linewidth=2, color="#e74c3c",
        label=f"ROC Curve (AUC = {auc_score:.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curve - Face Detection", fontsize=14)
ax.legend(loc="lower right", fontsize=11)
fig.savefig("roc_curve.png", dpi=150, bbox_inches="tight")
```

### Example 4: Detection Overlay with OpenCV
```python
# Source: pytorch-YOLOv4/tool/utils.py plot_boxes_cv2() (enhanced)
import cv2
import numpy as np

def draw_detections(
    image: np.ndarray,
    detections: list,
    class_names: list = None,
    color: tuple = (0, 255, 0),
) -> np.ndarray:
    """Draw bounding boxes and confidence scores on image.

    Args:
        image: BGR image as numpy array
        detections: List of {"bbox": [x1,y1,x2,y2], "confidence": float, "class_id": int}
        class_names: List of class name strings
        color: BGR color tuple for boxes

    Returns:
        Image with drawn detections (new copy, not mutated)
    """
    result = np.copy(image)
    height, width = result.shape[:2]
    thickness = max(1, int(0.6 * (height + width) / 600))

    for det in detections:
        x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
        conf = det["confidence"]
        cls_id = det["class_id"]

        # Draw bounding box
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)

        # Label text
        label = f"{class_names[cls_id] if class_names else 'face'}: {conf:.2f}"
        font_scale = 0.6
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )

        # Background rectangle for text
        cv2.rectangle(result, (x1, y1 - text_h - baseline - 4),
                       (x1 + text_w, y1), color, -1)

        # Text
        cv2.putText(result, label, (x1, y1 - baseline - 2),
                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1,
                     cv2.LINE_AA)

    return result
```

### Example 5: Loading Checkpoint for Inference
```python
# Source: scripts/train_model.py CheckpointManager
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'pytorch-YOLOv4'))
from models import Yolov4

def load_model_for_inference(
    checkpoint_path: str,
    num_classes: int = 1,
    device: str = "cuda",
) -> torch.nn.Module:
    """Load trained YOLOv4 model from checkpoint for inference.

    Args:
        checkpoint_path: Path to checkpoint .pth file (from train_model.py)
        num_classes: Number of detection classes (1 for face)
        device: Device string ("cuda" or "cpu")

    Returns:
        Model in inference mode on specified device.
    """
    model = Yolov4(yolov4conv137weight=None, n_classes=num_classes, inference=True)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)
    model.eval()

    return model
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Manual threshold sweep for PR curves | `sklearn.metrics.precision_recall_curve` | Stable since sklearn 0.20 | Automatic threshold selection, handles ties correctly |
| Custom ROC computation | `sklearn.metrics.roc_curve` + `roc_auc_score` | Stable since sklearn 0.18 | Gold-standard implementation, handles edge cases |
| matplotlib classic style | seaborn styling + matplotlib 3.x | matplotlib 3.0+ (2018) | Cleaner defaults, better color palettes |
| OpenCV `imwrite` for display | matplotlib `fig.savefig()` for charts, OpenCV for overlays | N/A | Use each for its strength: matplotlib for data charts, OpenCV for pixel manipulation |

**Deprecated/outdated:**
- `plt.hold(True)` removed in matplotlib 3.0 -- no longer needed
- `cv2.cv.CV_` constants replaced with `cv2.` prefix

## Open Questions

1. **Training history format from actual training runs**
   - What we know: `train_model()` returns `{"train_loss": [...], "val_map": [...], "gradient_norms": [...]}` as documented in Phase 3 code
   - What's unclear: Whether actual training runs also save validation loss separately (currently only val_map is tracked)
   - Recommendation: The loss curve visualization should plot train_loss and val_map on dual y-axes. If val_loss is needed separately, it can be added to the training history dict.

2. **Number of test images available for inference demo**
   - What we know: Yale dataset has ~165 images, split into K folds with ~33 per validation fold
   - What's unclear: Whether a separate held-out test set exists or if inference demo uses validation images
   - Recommendation: Use validation images from a specific fold for inference visualization. Document which fold is used.

3. **Output directory for saved visualizations**
   - What we know: Checkpoints go to Google Drive. No output directory convention established yet.
   - What's unclear: Where visualization PNG files should be saved
   - Recommendation: Save to `outputs/visualizations/` directory, with Google Drive path as configurable alternative for Colab.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest 9.0.2 |
| Config file | none (uses pytest defaults) |
| Quick run command | `python -m pytest tests/ -x -q` |
| Full suite command | `python -m pytest tests/ -v` |

### Phase Requirements to Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| INF-01 | Run inference on test images, get bbox predictions with confidence | unit | `python -m pytest tests/test_inference.py::test_run_inference -x` | No -- Wave 0 |
| INF-02 | Apply NMS with IoU threshold 0.45 | unit | `python -m pytest tests/test_inference.py::test_nms_application -x` | No -- Wave 0 |
| INF-03 | Visualize loss curves with matplotlib/seaborn | unit | `python -m pytest tests/test_visualization.py::test_plot_loss_curves -x` | No -- Wave 0 |
| INF-04 | Visualize Precision-Recall curve | unit | `python -m pytest tests/test_visualization.py::test_plot_pr_curve -x` | No -- Wave 0 |
| INF-05 | Visualize ROC curve with AUC score | unit | `python -m pytest tests/test_visualization.py::test_plot_roc_curve -x` | No -- Wave 0 |
| INF-06 | Draw bounding boxes and confidence on test images | unit | `python -m pytest tests/test_visualization.py::test_draw_detections -x` | No -- Wave 0 |

### Sampling Rate
- **Per task commit:** `python -m pytest tests/test_inference.py tests/test_visualization.py -x -q`
- **Per wave merge:** `python -m pytest tests/ -v`
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps
- [ ] `tests/test_inference.py` -- covers INF-01, INF-02 (inference pipeline and NMS tests)
- [ ] `tests/test_visualization.py` -- covers INF-03, INF-04, INF-05, INF-06 (all visualization tests)
- [ ] Add Phase 5 fixtures to `tests/conftest.py` (sample training history, sample detections, sample images)

## Sources

### Primary (HIGH confidence)
- Tianxiaomo/pytorch-YOLOv4 `tool/utils.py` -- `nms_cpu()`, `post_processing()`, `plot_boxes_cv2()` implementations verified by direct code reading
- Tianxiaomo/pytorch-YOLOv4 `tool/torch_utils.py` -- `do_detect()`, `get_region_boxes()` implementations verified by direct code reading
- Tianxiaomo/pytorch-YOLOv4 `demo.py` -- inference pipeline usage pattern verified by direct code reading
- Project `scripts/compute_metrics.py` -- `compute_auc_roc()` returns fpr/tpr/thresholds/auc, verified by direct code reading
- Project `scripts/train_model.py` -- training history format `{"train_loss": [...], "val_map": [...]}`, verified by direct code reading

### Secondary (MEDIUM confidence)
- matplotlib 3.10.x API -- `plt.subplots()`, `fig.savefig()`, dual y-axis with `ax.twinx()` -- standard stable API
- seaborn 0.13.x API -- `sns.set_style()` -- standard stable API
- scikit-learn 1.7.x API -- `precision_recall_curve`, `roc_curve`, `roc_auc_score` -- stable API since 0.20+
- OpenCV 4.x API -- `cv2.rectangle()`, `cv2.putText()`, `cv2.imread()` -- stable API

### Tertiary (LOW confidence)
- None

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH - All libraries already installed and used in project, versions verified
- Architecture: HIGH - Follows established project patterns from Phases 1-4, Tianxiaomo framework code directly inspected
- Pitfalls: HIGH - Based on direct code reading of coordinate formats, image formats, and framework conventions

**Research date:** 2026-03-17
**Valid until:** 2026-04-17 (stable libraries, no fast-moving dependencies)
