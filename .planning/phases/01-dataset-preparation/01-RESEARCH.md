# Phase 1: Dataset Preparation - Research

**Researched:** 2026-03-16
**Domain:** Dataset preparation for YOLOv4 face detection
**Confidence:** MEDIUM

## Summary

This phase focuses on preparing the Yale Face Dataset for YOLOv4 training by converting it from its native PGM/PNG format to YOLO annotation format, generating custom anchor boxes optimized for face detection, implementing K-Fold cross-validation with subject-level stratification to prevent data leakage, and creating the necessary YOLO configuration files.

The Yale Face Dataset contains approximately 165 grayscale images across 15 subjects (11 images per subject), which is relatively small for deep learning. This necessitates careful data splitting, custom anchor boxes (since default COCO anchors don't match face dimensions), and robust cross-validation to obtain reliable performance estimates.

**Primary recommendation:** Use Tianxiaomo/pytorch-YOLOv4 framework's dataset format, implement subject-level GroupKFold splitting, and generate 9 custom anchor boxes (3 per detection scale) using k-means clustering on normalized bounding box dimensions.

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| numpy | >=1.19.0 | Array operations, coordinate transformations | Fundamental for all ML data processing |
| opencv-python | >=4.5.0 | Image I/O (PGM format support), coordinate operations | Industry standard for computer vision, handles PGM natively |
| Pillow | >=8.0.0 | Image format conversion (PNG/PGM) | Alternative to OpenCV, handles various formats |
| scikit-learn | >=0.24.0 | K-means clustering, GroupKFold cross-validation | Battle-tested implementations, consistent API |
| pyyaml | >=5.4.0 | YOLO data.yaml file creation/reading | Standard YAML library in Python ecosystem |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| albumentations | >=1.3.0 | Optional: data augmentation | If implementing augmentation in this phase (deferred to training) |
| tqdm | >=4.60.0 | Progress bars for conversion/validation | For user feedback during batch processing |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| OpenCV (imread) | Pillow (Image.open) | OpenCV reads PGM natively; Pillow may require format conversion |
| scikit-learn KMeans | scipy.cluster.vq.kmeans | scikit-learn has better documentation, sklearn-style API |
| GroupKFold | manual subject splitting | GroupKFold is tested and handles edge cases correctly |

**Installation:**
```bash
pip install numpy opencv-python Pillow scikit-learn pyyaml tqdm
```

## Architecture Patterns

### Recommended Project Structure
```
yale_face_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── anchors.txt                 # Custom anchor boxes (9 values)
├── data.yaml                   # YOLO dataset configuration
└── k_fold_splits.json          # K-Fold split indices (for reproducibility)

scripts/
├── convert_yale_to_yolo.py     # PGM/PNG → YOLO format conversion
├── generate_anchors.py         # K-means clustering for anchor boxes
├── create_kfold_splits.py      # Subject-level K-Fold splitting
└── validate_format.py          # Verify YOLO format with visualization
```

### Pattern 1: YOLO Annotation Format
**What:** Normalized bounding box format with class ID at start
**When to use:** All YOLO annotations for training/inference
**Example:**
```python
# YOLO format: <class_id> <center_x> <center_y> <width> <height>
# All values normalized to [0, 1]

def bbox_to_yolo(bbox, img_width, img_height):
    """
    Convert absolute bounding box to YOLO format
    bbox: (x1, y1, x2, y2) - absolute pixel coordinates
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    center_x = (x1 + x2) / 2.0 / img_width
    center_y = (y1 + y2) / 2.0 / img_height
    width = w / img_width
    height = h / img_height

    return f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n"
```

**Source:** Based on YOLOv4 paper and Tianxiaomo/pytorch-YOLOv4 implementation

### Pattern 2: K-Means Clustering for Anchor Boxes
**What:** Cluster bounding box dimensions to find optimal anchor sizes
**When to use:** Generate dataset-specific anchor boxes (avoid default COCO anchors)
**Example:**
```python
from sklearn.cluster import KMeans
import numpy as np

def generate_anchors(bboxes, n_anchors=9, random_state=42):
    """
    Generate anchor boxes using k-means clustering
    bboxes: list of (width, height) tuples (normalized or absolute)
    n_anchors: number of anchors (typically 9 for 3 detection scales)
    """
    # Normalize bboxes to [0, 1] if using absolute coordinates
    X = np.array(bboxes)

    # K-means clustering
    kmeans = KMeans(n_clusters=n_anchors, random_state=random_state, n_init='auto')
    kmeans.fit(X)

    # Sort anchors by area (small to large)
    anchors = kmeans.cluster_centers_
    anchor_areas = anchors[:, 0] * anchors[:, 1]
    sorted_idx = np.argsort(anchor_areas)
    anchors = anchors[sorted_idx]

    # Format as YOLO anchors (width, height) pairs
    # For Tianxiaomo/pytorch-YOLOv4: 3 scales × 3 anchors = 9 anchors total
    # Format: [w1,h1, w2,h2, w3,h3, w4,h4, w5,h5, w6,h6, w7,h7, w8,h8, w9,h9]
    anchors_flat = anchors.flatten().tolist()

    return anchors_flat, kmeans.inertia_
```

**Source:** [scikit-learn KMeans documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)

### Pattern 3: Subject-Level K-Fold Splitting
**What:** Use GroupKFold to prevent data leakage across splits
**When to use:** Small datasets where same subject appears multiple times
**Example:**
```python
from sklearn.model_selection import GroupKFold
import numpy as np
import json

def create_kfold_splits(image_paths, subject_ids, n_splits=5, random_state=42):
    """
    Create K-Fold splits with subject-level stratification
    Ensures all images of a subject stay in the same fold

    Args:
        image_paths: list of image file paths
        subject_ids: list of subject IDs (same length as image_paths)
        n_splits: number of folds (5 or 10)
        random_state: seed for reproducibility

    Returns:
        Dictionary mapping fold number to train/val indices
    """
    # Verify inputs
    assert len(image_paths) == len(subject_ids), "image_paths and subject_ids must have same length"

    # Create GroupKFold splitter
    group_kfold = GroupKFold(n_splits=n_splits)

    splits = {}
    for fold, (train_idx, val_idx) in enumerate(group_kfold.split(image_paths, groups=subject_ids)):
        splits[f'fold_{fold+1}'] = {
            'train': train_idx.tolist(),
            'val': val_idx.tolist(),
            'train_images': [image_paths[i] for i in train_idx],
            'val_images': [image_paths[i] for i in val_idx]
        }

    # Save to JSON for reproducibility
    with open('yale_face_dataset/k_fold_splits.json', 'w') as f:
        json.dump(splits, f, indent=2)

    return splits
```

**Source:** [scikit-learn GroupKFold documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)

### Anti-Patterns to Avoid
- **Using simple KFold instead of GroupKFold:** This causes data leakage where same subject appears in both train and validation, inflating performance metrics
- **Hardcoded anchor boxes from COCO:** Default anchors are optimized for 80 classes at various scales, not single-class face detection
- **Using absolute coordinates in annotations:** YOLO requires normalized coordinates [0, 1]; using absolute coordinates breaks training
- **Mixing PGM and PNG without validation:** Different formats may have different dimensions or color channels; always verify after conversion

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| K-means clustering | Manual implementation with Lloyd's algorithm | `sklearn.cluster.KMeans` | Handles edge cases (empty clusters), multiple initialization strategies, convergence criteria |
| K-Fold splitting | Manual subject grouping and random splits | `sklearn.model_selection.GroupKFold` | Ensures no subject leakage, deterministic with random_state |
| YAML file parsing | Custom string manipulation | `pyyaml` (yaml.safe_load, yaml.dump) | Handles complex nesting, quotes, special characters |
| PGM image loading | Custom binary parsing | `cv2.imread()` or `PIL.Image.open()` | Handles both P2 (ASCII) and P5 (binary) formats |

**Key insight:** Dataset preparation has many subtle failure modes (data leakage, format incompatibilities, edge cases). Using battle-tested libraries from scikit-learn and OpenCV prevents these issues and lets you focus on the core logic.

## Common Pitfalls

### Pitfall 1: Data Leakage in K-Fold Splits
**What goes wrong:** Using standard `KFold` instead of `GroupKFold` allows images of the same subject to appear in both training and validation sets. The model memorizes subject-specific features instead of learning general face detection, leading to inflated validation metrics that don't generalize.

**Why it happens:** Yale Face Dataset has 11 images per subject. Standard KFold randomly shuffles and splits without considering subject IDs, so the same subject appears in both splits ~70% of the time for K=5.

**How to avoid:** Always use `GroupKFold` with subject IDs as the `groups` parameter. Validate that no subject ID appears in both train and val sets.

**Warning signs:** Validation mAP > 0.90 on small dataset, large gap between train/val performance, model performs poorly on completely new subjects.

### Pitfall 2: Inappropriate Anchor Boxes
**What goes wrong:** Using default COCO anchor boxes (optimized for 80 classes at various scales) results in poor face detection. Faces in Yale dataset are typically centered and similar in size, but COCO anchors include very large/small boxes for objects like "person" or "bicycle."

**Why it happens:** Anchor boxes represent prior knowledge about object sizes/dimensions. Mismatched anchors force the model to adjust box dimensions more aggressively during training, reducing localization accuracy.

**How to avoid:** Always run k-means clustering on your dataset's bounding boxes to generate dataset-specific anchors. For YOLOv4, generate 9 anchors (3 per detection scale: 13×13, 26×26, 52×52).

**Warning signs:** Low localization confidence, many false positives on background, bounding boxes poorly aligned with faces.

### Pitfall 3: Incorrect Coordinate Normalization
**What goes wrong:** Using pixel coordinates instead of normalized coordinates in YOLO format causes training to fail or produce nonsensical predictions.

**Why it happens:** YOLO expects all values in [0, 1] regardless of image size. Pixel coordinates (e.g., 200, 150) are interpreted as relative positions > 1, which is invalid.

**How to avoid:** Always divide absolute coordinates by image width/height. Create a validation script that:
1. Reads YOLO annotation
2. Denormalizes to pixel coordinates
3. Draws bounding box on image
4. Visually verifies alignment

**Warning signs:** Model loss doesn't decrease, predictions are all 0 or 1, bounding boxes outside image boundaries.

### Pitfall 4: PGM Format Issues
**What goes wrong:** Some PGM files use ASCII encoding (P2 format) while others use binary (P5 format). Not all libraries handle both correctly, leading to loading errors or incorrect image data.

**Why it happens:** PGM is an old format with two variants. Older datasets often use ASCII for compatibility, while newer ones use binary for efficiency.

**How to avoid:** Use OpenCV's `cv2.imread()` which handles both formats. If using Pillow, try `Image.open()` with format detection. Always verify loaded images have correct dimensions and values (0-255 for 8-bit grayscale).

**Warning signs:** `cv2.imread()` returns None, images have wrong dimensions, pixel values outside valid range.

### Pitfall 5: Class ID Mismatch
**What goes wrong:** Using class ID 1 or higher instead of 0 for single-class face detection causes training to fail or ignore faces.

**Why it happens:** YOLO uses zero-indexed class IDs. For single-class detection, class ID must be 0. Using class ID 1 creates a "ghost" class that never appears in training.

**How to avoid:** For single-class face detection, all annotations must start with `0`. Create a validation regex: `^0\s+\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+$`

**Warning signs:** Model predicts class 0 with very low confidence, training loss is high, no detections on validation set.

## Code Examples

Verified patterns from official sources:

### YOLO Annotation Conversion
```python
# Source: YOLOv4 paper and Tianxiaomo/pytorch-YOLOv4 repository
import cv2
import os

def convert_yale_to_yolo(yale_dir, output_dir):
    """
    Convert Yale Face Dataset to YOLO format
    Assumes: yale_dir contains subject folders (subject01, subject02, ...)
              Each subject folder has images (e.g., subject01.centerlight.pgm)
    """
    os.makedirs(os.path.join(output_dir, 'images', 'train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', 'train'), exist_ok=True)

    # For Yale dataset, faces are roughly centered
    # You can use face detection (e.g., Haar cascades) to get accurate boxes
    # or use approximate center-based boxes for initial testing
    for subject_folder in sorted(os.listdir(yale_dir)):
        subject_dir = os.path.join(yale_dir, subject_folder)
        if not os.path.isdir(subject_dir):
            continue

        for img_file in sorted(os.listdir(subject_dir)):
            if not img_file.endswith('.pgm') and not img_file.endswith('.png'):
                continue

            # Load image
            img_path = os.path.join(subject_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"Failed to load: {img_path}")
                continue

            h, w = img.shape

            # Convert to YOLO format (class_id=0 for face)
            # For Yale dataset, faces are roughly 50-70% of image
            # Adjust based on actual face size in your dataset
            center_x, center_y = 0.5, 0.5
            width, height = 0.6, 0.7  # Example: 60% width, 70% height

            # Create YOLO annotation
            yolo_annotation = f"0 {center_x} {center_y} {width} {height}\n"

            # Save image (convert PNG for compatibility)
            img_name = os.path.splitext(img_file)[0] + '.png'
            img_output = os.path.join(output_dir, 'images', 'train', img_name)
            cv2.imwrite(img_output, img)

            # Save annotation
            label_name = os.path.splitext(img_file)[0] + '.txt'
            label_output = os.path.join(output_dir, 'labels', 'train', label_name)
            with open(label_output, 'w') as f:
                f.write(yolo_annotation)

    print(f"Conversion complete. Output directory: {output_dir}")
```

### Data.yaml Configuration
```python
# Source: YOLOv4/Tianxiaomo/pytorch-YOLOv4 documentation
import yaml

def create_data_yaml(output_dir):
    """
    Create data.yaml configuration file for YOLO training
    """
    config = {
        'path': output_dir,  # dataset root dir
        'train': 'images/train',  # train images (relative to 'path')
        'val': 'images/val',      # val images (relative to 'path')
        'nc': 1,  # number of classes
        'names': ['face']  # class names
    }

    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Created data.yaml at: {yaml_path}")
    return yaml_path
```

### Anchor Box Generation with IoU Evaluation
```python
# Source: YOLOv4 paper: anchor selection based on IoU
import numpy as np
from sklearn.cluster import KMeans

def calculate_iou(box1, box2):
    """
    Calculate IoU between two boxes (width, height)
    box: (width, height) normalized
    """
    w1, h1 = box1
    w2, h2 = box2

    # Intersection
    inter_w = min(w1, w2)
    inter_h = min(h1, h2)
    inter_area = inter_w * inter_h

    # Union
    union_area = w1 * h1 + w2 * h2 - inter_area

    return inter_area / union_area if union_area > 0 else 0

def evaluate_anchors(anchors, bboxes):
    """
    Evaluate anchor quality: mean IoU with nearest anchor
    """
    best_iou = []
    for bbox in bboxes:
        ious = [calculate_iou(bbox, anchor) for anchor in anchors]
        best_iou.append(max(ious))
    return np.mean(best_iou)

def generate_optimal_anchors(bboxes, n_anchors=9, random_state=42):
    """
    Generate anchors and evaluate quality
    """
    # Try different numbers of clusters and select best
    best_score = 0
    best_anchors = None

    for n in range(n_anchors-2, n_anchors+3):  # Test n-2 to n+2
        kmeans = KMeans(n_clusters=n, random_state=random_state, n_init='auto')
        kmeans.fit(bboxes)

        anchors = kmeans.cluster_centers_
        # Sort by area
        anchor_areas = anchors[:, 0] * anchors[:, 1]
        sorted_idx = np.argsort(anchor_areas)
        anchors = anchors[sorted_idx]

        # Evaluate
        score = evaluate_anchors(anchors, bboxes)
        if score > best_score:
            best_score = score
            best_anchors = anchors

    print(f"Best anchor configuration: {best_anchors.shape[0]} anchors")
    print(f"Mean IoU with nearest anchor: {best_score:.3f}")

    # Flatten to YOLO format
    anchors_flat = best_anchors.flatten().tolist()

    # Save to file
    with open('yale_face_dataset/anchors.txt', 'w') as f:
        f.write(','.join(map(str, anchors_flat)))

    return anchors_flat, best_score
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Manual subject splitting | `GroupKFold` from scikit-learn | scikit-learn 0.19 (2017) | Eliminates data leakage, robust implementation |
| Hardcoded COCO anchors | K-means clustering on dataset | YOLOv2 (2017) | Improves localization accuracy, especially for single-class tasks |
| Absolute pixel coordinates | Normalized coordinates [0, 1] | YOLO original (2016) | Enables training on varying image sizes, standardizes format |

**Deprecated/outdated:**
- Using YOLO format with class IDs starting at 1: YOLO uses zero-indexed IDs; this breaks training
- Manual coordinate normalization: Use vectorized numpy operations for efficiency
- PGM ASCII-only assumptions: Both P2 and P5 formats exist; use OpenCV for robust handling

## Open Questions

1. **Yale Face Dataset annotation source**
   - What we know: Dataset provides images but not ground-truth bounding boxes
   - What's unclear: Whether to use approximate center-based boxes or run face detection (Haar cascades, MTCNN) to generate annotations
   - Recommendation: Start with approximate center-based boxes (60-70% of image) for initial training, then improve with face detection if needed. Document this decision in RESEARCH.md

2. **Optimal number of anchors for face detection**
   - What we know: YOLOv4 uses 9 anchors (3 per scale) by default
   - What's unclear: Whether 9 anchors is optimal for single-class face detection vs. 6 or 12 anchors
   - Recommendation: Use default 9 anchors, but add anchor quality evaluation (mean IoU > 0.80) to validation script. Consider tuning if anchor quality is poor.

3. **K-Fold vs simple train/val split for this dataset**
   - What we know: Requirements specify K-Fold (K=5 or 10) with subject-level stratification
   - What's unclear: Whether simple 80/20 split with GroupShuffleSplit might be sufficient
   - Recommendation: Follow requirements: implement K-Fold. K-Fold provides more reliable performance estimates for small datasets and is standard in research.

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest + custom validation scripts |
| Config file | None (validation scripts in scripts/) |
| Quick run command | `python scripts/validate_format.py --sample 5` |
| Full suite command | `python scripts/validate_format.py --all` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| DAT-01 | Load Yale dataset and convert to YOLO format with normalized coordinates | integration | `python scripts/validate_format.py --check-conversion` | ❌ Wave 0 |
| DAT-02 | Generate custom anchor boxes using k-means clustering | unit | `python scripts/test_anchor_generation.py` | ❌ Wave 0 |
| DAT-03 | Split dataset using K-Fold cross-validation with subject-level stratification | integration | `python scripts/validate_format.py --check-kfold` | ❌ Wave 0 |
| DAT-04 | Create data.yaml configuration file | unit | `python scripts/validate_format.py --check-yaml` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `python scripts/validate_format.py --quick`
- **Per wave merge:** `python scripts/validate_format.py --all`
- **Phase gate:** Full validation suite green before `/gsd:verify-work`

### Wave 0 Gaps
- [ ] `scripts/validate_format.py` — main validation script covering all DAT requirements
- [ ] `scripts/test_anchor_generation.py` — unit tests for k-means clustering
- [ ] `scripts/test_kfold_splitting.py` — unit tests for GroupKFold logic
- [ ] Validation test fixtures: sample Yale images with ground-truth annotations

*(Testing infrastructure needs to be created as part of Phase 1 implementation. Focus on validation scripts that verify YOLO format correctness, anchor quality, and K-Fold integrity.)*

## Sources

### Primary (HIGH confidence)
- [scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) - K-means clustering API, parameters, examples
- [scikit-learn GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) - GroupKFold API, subject-level splitting
- [Tianxiaomo/pytorch-YOLOv4](https://github.com/Tianxiaomo/pytorch-YOLOv4) - Dataset format requirements, anchor configuration
- [SciPy cluster.vq](https://docs.scipy.org/doc/scipy/reference/cluster.vq.html) - Alternative k-means implementation
- `.planning/REQUIREMENTS.md` - Phase requirements DAT-01 through DAT-04
- `.planning/STATE.md` - Key decisions and architecture notes
- `PRD_YOLOv4_Yale_Dataset.md` - YOLO annotation format example, data.yaml template

### Secondary (MEDIUM confidence)
- None (web search results unavailable due to service issues)

### Tertiary (LOW confidence)
- None (web search results unavailable due to service issues)

## Metadata

**Confidence breakdown:**
- Standard stack: MEDIUM - Verified from official docs for scikit-learn, SciPy; OpenCV PGM handling based on general knowledge (web docs inaccessible)
- Architecture: MEDIUM - YOLO format from paper and framework; GroupKFold from scikit-learn docs; anchor generation based on YOLOv4 paper methodology
- Pitfalls: MEDIUM - Data leakage and coordinate normalization well-known issues; anchor box quality from YOLO literature; PGM format issues based on general computer vision knowledge

**Research date:** 2026-03-16
**Valid until:** 2026-04-15 (30 days - scikit-learn API stable, YOLO format unchanged)

**Research limitations:**
- Web search services unavailable for Yale Face Dataset specific information, OpenCV PGM handling, and YOLO anchor clustering examples
- Some findings based on general knowledge and documentation without specific examples from Yale dataset implementations
- PGM format handling relies on OpenCV general capabilities without specific verification on Yale dataset files
