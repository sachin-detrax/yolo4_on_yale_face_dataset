# Architecture Research

**Domain:** YOLOv4 Face Detection
**Researched:** 2026-03-16
**Confidence:** HIGH

## Standard Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Training Pipeline Layer                    │
├─────────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────────┐  │
│  │ Training    │  │ Validation   │  │ Evaluation & Metrics    │  │
│  │ Loop        │  │ Loop         │  │ Computation             │  │
│  └──────┬──────┘  └──────┬───────┘  └──────────┬──────────────┘  │
│         │                │                      │                  │
│         ▼                ▼                      ▼                  │
├─────────────────────────────────────────────────────────────────────┤
│                         Model Layer                                 │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                   YOLOv4 Architecture                         │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │  ┌─────────────────┐      ┌─────────────────┐                │  │
│  │  │ Detection Head  │      │  Loss Function  │                │  │
│  │  │ (3 scales)      │◄────►│ (CIoU + BCE)    │                │  │
│  │  └────────┬────────┘      └─────────────────┘                │  │
│  │           │                                                   │  │
│  │  ┌────────▼────────┐                                           │  │
│  │  │ Neck: PANet     │      ┌─────────────────┐                │  │
│  │  │ Feature Pyramid │◄────►│  Anchor Boxes   │                │  │
│  │  └────────┬────────┘      │  K-means        │                │  │
│  │           │               └─────────────────┘                │  │
│  │  ┌────────▼────────┐                                           │  │
│  │  │ Backbone:       │                                           │  │
│  │  │ CSPDarknet53    │      ┌─────────────────┐                │  │
│  │  │ + SPP + Mish    │◄────►│  Weights Mgmt   │                │  │
│  │  └─────────────────┘      │  (COCO pretrained)│               │  │
│  │                           └─────────────────┘                │  │
│  └──────────────────────────────────────────────────────────────┘  │
├─────────────────────────────────────────────────────────────────────┤
│                         Data Processing Layer                      │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────────┐  │
│  │ Dataset      │  │ Data         │  │ K-Fold Cross-Validation │  │
│  │ Loader       │  │ Augmentation │  │ (K=5 or K=10)          │  │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬──────────────┘  │
│         │                 │                      │                  │
├─────────┴─────────────────┴──────────────────────┴──────────────────┤
│                         Storage Layer                              │
├─────────────────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────────┐  │
│  │ Raw      │  │ YOLO     │  │ Model    │  │ Training Logs &   │  │
│  │ Images   │  │ Labels   │  │ Weights  │  │ Checkpoints        │  │
│  │ (Yale)   │  │ (.txt)   │  │ (.pth/.  │  │                    │  │
│  │          │  │          │  │ weights) │  │                    │  │
│  └──────────┘  └──────────┘  └──────────┘  └────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| Dataset Loader | Load images and YOLO-format annotations, apply train/val/test splits | PyTorch Dataset class with custom `__getitem__` |
| Data Augmentation | Apply random transformations (flip, rotate, color jitter, mosaic) | torchvision.transforms or Albumentations |
| K-Fold Cross-Validation | Split small dataset into K folds for robust evaluation | sklearn.model_selection.KFold |
| CSPDarknet53 Backbone | Extract hierarchical features from input images | Custom PyTorch Module with CSP blocks |
| Spatial Pyramid Pooling (SPP) | Pool features at multiple scales for context aggregation | SPP module after backbone |
| PANet Neck | Build feature pyramid with top-down and bottom-up fusion | Custom Module with upsampling/downsampling |
| Detection Head | Predict bounding boxes, objectness, class scores at 3 scales | Convolution layers with anchor boxes |
| Loss Function | Compute localization, confidence, and classification losses | CIoU loss + Binary Cross-Entropy |
| Anchor Box Generator | Generate default anchor boxes via K-means clustering | K-means on training annotations |
| Training Loop | Forward pass, loss computation, backward pass, optimizer step | PyTorch training loop with checkpointing |
| Evaluation Engine | Compute mAP, Precision, Recall, F1, AUC metrics | Custom metrics computation with IoU matching |
| Visualization Engine | Generate loss curves, detection results, confusion matrix | matplotlib/seaborn plotting |
| Configuration Manager | Load and manage hyperparameters and training settings | YAML or Python configuration files |

## Recommended Project Structure

```
yolov4_yale_detection/
├── data/                           # Dataset directory
│   ├── raw/                        # Original Yale Face Dataset images
│   ├── processed/                  # Preprocessed images (PNG/JPG)
│   ├── labels/                     # YOLO format annotations (.txt)
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── data.yaml                   # YOLO data configuration
├── models/                         # Model architecture definitions
│   ├── backbone.py                 # CSPDarknet53 implementation
│   ├── neck.py                     # PANet implementation
│   ├── head.py                     # YOLO detection head
│   └── yolov4.py                   # Complete YOLOv4 model assembly
├── utils/                          # Utility functions
│   ├── dataset.py                  # Dataset loader and augmentation
│   ├── loss.py                     # Loss functions (CIoU, BCE)
│   ├── metrics.py                  # Evaluation metrics (mAP, etc.)
│   ├── anchors.py                  # Anchor box generation
│   ├── visualization.py            # Plotting and visualization
│   └── config.py                   # Configuration management
├── weights/                        # Model weights storage
│   ├── yolov4_coco.pth             # Pretrained COCO weights
│   └── checkpoints/                # Training checkpoints
│       ├── best.pth
│       └── last.pth
├── logs/                           # Training logs
│   ├── train.log                   # Training progress log
│   └── tensorboard/                # TensorBoard event files
├── results/                        # Evaluation results
│   ├── metrics.json                # Final metrics
│   ├── confusion_matrix.png        # Confusion matrix visualization
│   ├── pr_curve.png                # Precision-Recall curve
│   ├── roc_curve.png               # ROC curve
│   └── detections/                 # Sample detection results
│       ├── train/
│       └── test/
├── notebooks/                      # Jupyter notebooks
│   └── yolov4_yale_detection.ipynb # Main training notebook
├── docs/                           # Documentation
│   ├── DATASET_PREPARATION.md
│   ├── TRAINING_GUIDE.md
│   └── EVALUATION_RESULTS.md
├── config/                         # Configuration files
│   └── hyp.yaml                    # Hyperparameters configuration
├── scripts/                        # Standalone scripts
│   ├── train.py                    # Training script
│   ├── detect.py                   # Inference script
│   ├── val.py                      # Validation script
│   └── generate_anchors.py         # Anchor box generation
├── requirements.txt                # Python dependencies
├── README.md                       # Project overview
└── .gitignore                      # Git ignore rules
```

### Structure Rationale

- **data/**: Separates raw and processed data, clear train/val/test organization for K-Fold
- **models/**: Modular architecture allows component-level understanding and testing
- **utils/**: Shared utilities prevent code duplication, clear separation of concerns
- **weights/**: Isolates large binary files from code, checkpoint management for training continuity
- **logs/**: Training logs separate from code,便于 TensorBoard monitoring
- **results/**: Artifacts separate from code,便于 presentation and comparison
- **notebooks/**: Colab-compatible workflow, interactive experimentation
- **docs/**: Documentation separate from code, educational focus for COOP candidates
- **config/**: Hyperparameter management separate from implementation
- **scripts/**: Standalone execution for automation, debugging, and deployment

## Architectural Patterns

### Pattern 1: Three-Tier Feature Extraction (Backbone-Neck-Head)

**What:** Classic object detection architecture with hierarchical feature processing. Backbone extracts low-to-high level features, neck fuses multi-scale features, head produces final detections.

**When to use:** All modern object detection systems (YOLO, SSD, Faster R-CNN variants)

**Trade-offs:**
- Pros: Clear separation of concerns, modular development, easy to swap components
- Cons: More complex than end-to-end, requires careful feature dimension matching

**Example:**
```python
# Three-tier composition
class YOLOv4(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = CSPDarknet53()    # Feature extraction
        self.neck = PANet()              # Feature fusion
        self.head = YOLOHead()           # Detection prediction

    def forward(self, x):
        # Tier 1: Extract features at multiple scales
        features = self.backbone(x)      # Returns [C3, C4, C5]

        # Tier 2: Fuse multi-scale features
        pyramid_features = self.neck(features)

        # Tier 3: Predict detections at 3 scales
        detections = self.head(pyramid_features)  # Returns [P3, P4, P5]

        return detections
```

### Pattern 2: Feature Pyramid with Top-Down and Bottom-Up Fusion (PANet)

**What:** Combines high-level semantic features (large receptive field) with low-level spatial features (fine details) through bidirectional fusion.

**When to use:** Multi-scale detection tasks where objects vary significantly in size

**Trade-offs:**
- Pros: Handles scale variation well, improves small object detection
- Cons: Higher memory usage, more computation

**Example:**
```python
class PANet(nn.Module):
    def forward(self, c3, c4, c5):
        # Top-down pathway (high to low resolution)
        p5 = self.lateral_c5(c5)
        p4 = self.upsample(p5) + self.lateral_c4(c4)
        p3 = self.upsample(p4) + self.lateral_c3(c3)

        # Bottom-up pathway (low to high resolution)
        n3 = self.bottom_c3(p3)
        n4 = self.downsample(n3) + self.bottom_c4(p4)
        n5 = self.downsample(n4) + self.bottom_c5(p5)

        return n3, n4, n5  # Multi-scale features for detection head
```

### Pattern 3: Anchor-Based Detection with K-Means Clustering

**What:** Pre-defined anchor boxes represent common object aspect ratios and scales, matched to ground truth for training.

**When to use:** YOLOv4 and earlier variants; provides good initialization for bounding box regression

**Trade-offs:**
- Pros: Faster convergence, handles scale variation, well-established approach
- Cons: Requires tuning anchor sizes, anchor-free alternatives exist

**Example:**
```python
def kmeans_anchors(annotations, k=9):
    """Generate anchor boxes using K-means clustering on ground truth boxes"""
    boxes = np.array([ann['box'] for ann in annotations])
    # Normalize dimensions by image size
    boxes_norm = boxes / boxes[:, 2:]  # center_x, center_y, w, h format

    # K-means on width and height only
    wh = boxes_norm[:, 2:]
    indices = np.random.choice(len(wh), k, replace=False)
    anchors = wh[indices]

    # Iterate until convergence
    for _ in range(1000):
        distances = 1 - iou(anchors, wh)
        assignments = np.argmin(distances, axis=1)
        new_anchors = np.array([wh[assignments == i].mean(axis=0) for i in range(k)])

        if np.allclose(anchors, new_anchors):
            break
        anchors = new_anchors

    return anchors * 416  # Scale to input resolution
```

### Pattern 4: Multi-Loss Function with Components

**What:** Separate loss components for localization, objectness, and classification, each with appropriate weighting.

**When to use:** Object detection tasks requiring balanced optimization of multiple objectives

**Trade-offs:**
- Pros: Clear optimization targets, balanced training, interpretable loss monitoring
- Cons: Requires careful hyperparameter tuning for loss weights

**Example:**
```python
class YOLOv4Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ciou_loss = CIoULoss()          # Localization
        self.bce_loss = nn.BCEWithLogitsLoss() # Confidence & classification

    def forward(self, predictions, targets):
        # predictions: [batch, 3*scale^2, (5 + num_classes), grid_h, grid_w]
        # targets: Similar structure but sparse (only assigned anchors)

        # Component 1: Localization loss (CIoU)
        # Only for assigned anchors (positive samples)
        box_loss = self.ciou_loss(
            predictions[..., :4][assigned],
            targets[..., :4][assigned]
        )

        # Component 2: Confidence loss (objectness)
        # Binary: is there an object at this anchor?
        obj_loss = self.bce_loss(
            predictions[..., 4][assigned],
            targets[..., 4][assigned]
        )
        no_obj_loss = self.bce_loss(
            predictions[..., 4][unassigned],
            targets[..., 4][unassigned]
        )

        # Component 3: Classification loss (single class for faces)
        cls_loss = self.bce_loss(
            predictions[..., 5:][assigned],
            targets[..., 5:][assigned]
        )

        # Weighted combination
        total_loss = box_loss + obj_loss + no_obj_loss + cls_loss

        return total_loss, {
            'box_loss': box_loss.item(),
            'obj_loss': obj_loss.item(),
            'no_obj_loss': no_obj_loss.item(),
            'cls_loss': cls_loss.item()
        }
```

## Data Flow

### Training Data Flow

```
┌─────────────┐
│ Yale Dataset│
│ (165 images)│
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Annotation Generation                │
│ - Detect face region                 │
│ - Convert to YOLO format             │
│ - Create .txt files per image        │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ K-Fold Split (K=5 or K=10)           │
│ - Stratified by subject              │
│ - Fold 1: Train=4/5, Val=1/5        │
│ - Repeat for K folds                 │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Data Augmentation (Training only)    │
│ - Random horizontal flip (p=0.5)     │
│ - Random rotation (-10° to +10°)     │
│ - Color jitter                       │
│ - Mosaic (optional)                 │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ DataLoader (PyTorch)                │
│ - Batch loading                     │
│ - Normalization                     │
│ - Resize to 416x416                 │
└──────┬───────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Forward Pass                                  │
├─────────────────────────────────────────────────────────────────┤
│ Input (B,3,416,416)                                              │
│     ↓                                                            │
│ Backbone: CSPDarknet53 ────────────────────────────────────────→│
│     ↓              ↓              ↓                              │
│   C5 (52)        C4 (26)        C3 (13)  [Output strides]       │
│     ↓              ↓              ↓                              │
│ Neck: PANet (Feature Pyramid Fusion) ──────────────────────────→│
│     ↓              ↓              ↓                              │
│   N3 (52)        N4 (26)        N5 (13)  [Fused features]       │
│     ↓              ↓              ↓                              │
│ Head: YOLO Detection (3 scales) ────────────────────────────────→│
│     ↓              ↓              ↓                              │
│   Pred3 (52)     Pred4 (26)      Pred5 (13) [Grid predictions]   │
│     └──────────────┴──────────────┘                              │
│                  ↓                                               │
│          Concatenate + NMS                                       │
│                  ↓                                               │
│     Output: (B, N_max, 6)  [x1,y1,x2,y2,conf,cls]                │
└─────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Loss Computation                    │
│ - IoU matching for anchor assignment│
│ - CIoU loss (localization)          │
│ - BCE loss (confidence + class)     │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Backward Pass                       │
│ - Compute gradients                  │
│ - Update weights (Adam/SGD)          │
│ - Save checkpoint (best model)      │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Validation & Logging                │
│ - Compute metrics per epoch          │
│ - Log to TensorBoard                │
│ - Save best model                   │
└──────────────────────────────────────┘
```

### Evaluation Data Flow

```
┌─────────────┐
│ Test Set    │
│ (Holdout or │
│  Fold val)  │
└──────┬──────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Inference (No Gradients)            │
│ - Load best checkpoint               │
│ - Forward pass only                 │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Post-Processing                    │
│ - Confidence thresholding           │
│ - Non-Maximum Suppression (NMS)     │
│   (IoU threshold = 0.45)            │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Metrics Computation                 │
│ - Match predictions to ground truth │
│ - Compute TP, FP, FN per confidence │
│ - Precision = TP/(TP+FP)            │
│ - Recall = TP/(TP+FN)               │
│ - F1 = 2*P*R/(P+R)                  │
│ - mAP@0.5: Area under PR curve      │
│ - AUC: Area under ROC curve         │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│ Visualization Generation            │
│ - Loss curves (train/val)            │
│ - Precision-Recall curve            │
│ - ROC curve                          │
│ - Confusion matrix                   │
│ - Sample detection overlays          │
└──────────────────────────────────────┘
```

## Scaling Considerations

| Scale | Architecture Adjustments |
|-------|--------------------------|
| Small Dataset (100-500 images) | K-Fold cross-validation essential, strong data augmentation, use pretrained weights |
| Medium Dataset (500-10K images) | Simple train/val split sufficient, moderate augmentation, optional pretrained weights |
| Large Dataset (10K-100K images) | Train from scratch possible, minimal augmentation, distributed training |
| Very Large Dataset (100K+ images) | Distributed training, gradient accumulation, mixed precision training |

### Scaling Priorities

1. **First bottleneck:** GPU memory during training with large batch sizes
   - **Fix:** Reduce batch size, use gradient accumulation, mixed precision training (AMP)

2. **Second bottleneck:** Training time on Colab (4-hour limit)
   - **Fix:** Use pretrained COCO weights, reduce epochs with early stopping, smaller input size (320 vs 416)

3. **Third bottleneck:** Small dataset overfitting (Yale Face: 165 images)
   - **Fix:** K-Fold cross-validation (K=5), strong augmentation, transfer learning, regularization

## Build Order with Dependencies

```
Phase 1: Data Infrastructure (Foundation)
├── 1.1 Create directory structure
├── 1.2 Implement dataset loader (utils/dataset.py)
├── 1.3 Generate YOLO-format annotations
├── 1.4 Implement K-Fold splitter
├── 1.5 Create data.yaml configuration
└── Dependencies: None (must be first)
    Reason: All training and validation depend on data pipeline

Phase 2: Model Architecture (Core)
├── 2.1 Implement CSPDarknet53 backbone (models/backbone.py)
├── 2.2 Implement PANet neck (models/neck.py)
├── 2.3 Implement YOLO detection head (models/head.py)
├── 2.4 Assemble YOLOv4 model (models/yolov4.py)
├── 2.5 Implement anchor generation (utils/anchors.py)
└── Dependencies: Phase 1
    Reason: Architecture needs data pipeline for testing but is otherwise independent

Phase 3: Training Infrastructure
├── 3.1 Implement loss function (utils/loss.py)
├── 3.2 Implement training loop (scripts/train.py)
├── 3.3 Implement checkpoint management
├── 3.4 Create hyperparameter config (config/hyp.yaml)
└── Dependencies: Phase 1, Phase 2
    Reason: Training requires both model and data pipeline

Phase 4: Evaluation & Metrics
├── 4.1 Implement mAP computation (utils/metrics.py)
├── 4.2 Implement precision/recall/F1/AUC
├── 4.3 Implement validation script (scripts/val.py)
└── Dependencies: Phase 1, Phase 2
    Reason: Evaluation can be tested with untrained model (random initialization)

Phase 5: Inference & Visualization
├── 5.1 Implement detection script (scripts/detect.py)
├── 5.2 Implement visualization utilities (utils/visualization.py)
├── 5.3 Create loss curve plotting
├── 5.4 Create sample result overlays
└── Dependencies: Phase 2, Phase 4
    Reason: Inference needs trained model; visualization needs metrics results

Phase 6: Colab Notebook Integration
├── 6.1 Create Jupyter notebook structure
├── 6.2 Integrate all phases into cells
├── 6.3 Add explanatory markdown
└── Dependencies: All previous phases
    Reason: Notebook orchestrates entire pipeline

Phase 7: Documentation & Presentation
├── 7.1 Write dataset preparation guide
├── 7.2 Write training guide
├── 7.3 Write evaluation results report
├── 7.4 Create 6-7 slide presentation
└── Dependencies: All previous phases
    Reason: Documentation requires working implementation to describe
```

### Critical Path for MVP

```
Data Pipeline → Model Architecture → Loss Function → Training Loop → Validation → Presentation
     (2 hrs)        (3-4 hrs)         (1 hr)         (1-2 hrs)    (1 hr)      (2 hrs)
                          Total: ~10-13 hours
```

### Parallelizable Components

The following can be developed in parallel by different team members:

```
Stream A: Data & Evaluation
└── Data loader, K-Fold, Loss, Metrics, Validation scripts

Stream B: Model Architecture
└── Backbone, Neck, Head, Anchor generation

Stream C: Utilities & Visualization
└── Visualization, Config management, Helper functions
```

## Anti-Patterns

### Anti-Pattern 1: Monolithic Model Implementation

**What people do:** Put entire YOLOv4 architecture in a single 500+ line Python file with all layers defined inline.

**Why it's wrong:**
- Impossible to test individual components
- Difficult to understand and debug
- Cannot reuse components for other projects
- Makes educational documentation harder

**Do this instead:**
```python
# GOOD: Modular, testable components
# models/backbone.py - 100-200 lines
class CSPDarknet53(nn.Module):
    # Clear, focused implementation
    pass

# models/neck.py - 100-200 lines
class PANet(nn.Module):
    # Clear, focused implementation
    pass

# models/head.py - 100-200 lines
class YOLOHead(nn.Module):
    # Clear, focused implementation
    pass

# models/yolov4.py - Assembly only
class YOLOv4(nn.Module):
    def __init__(self):
        self.backbone = CSPDarknet53()
        self.neck = PANet()
        self.head = YOLOHead()
```

### Anti-Pattern 2: Hard-coded Dataset Paths and Hyperparameters

**What people do:** Scatter file paths, image sizes, and hyperparameters throughout code.

**Why it's wrong:**
- Cannot run on different machines or Colab
- Difficult to experiment with different settings
- Cannot reproduce results easily
- Violates configuration best practices

**Do this instead:**
```python
# GOOD: Centralized configuration
# config/hyp.yaml
data:
  path: ./data
  train: images/train
  val: images/val
  nc: 1
  names: ['face']

model:
  input_size: 416
  pretrained_weights: ./weights/yolov4_coco.pth

train:
  batch_size: 16
  epochs: 100
  lr: 0.001
  momentum: 0.937
  weight_decay: 0.0005

# utils/config.py
def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)

CONFIG = load_config('config/hyp.yaml')
```

### Anti-Pattern 3: Skipping K-Fold on Small Datasets

**What people do:** Use simple 80/20 train/test split on small datasets like Yale (165 images).

**Why it's wrong:**
- Single split gives unreliable performance estimates
- Cannot assess model stability
- High variance in results depending on random split
- Fails to validate on all subjects

**Do this instead:**
```python
# GOOD: K-Fold cross-validation for small datasets
from sklearn.model_selection import KFold

def get_k_fold_splits(data_paths, k=5, seed=42):
    """
    Create K-Fold splits stratified by subject
    Ensures each subject appears in both train and val across folds
    """
    # Group images by subject
    subject_groups = group_by_subject(data_paths)

    # Create stratified K-Fold
    kfold = KFold(n_splits=k, shuffle=True, random_state=seed)

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(subject_groups)):
        train_images = [img for idx in train_idx for img in subject_groups[idx]]
        val_images = [img for idx in val_idx for img in subject_groups[idx]]
        folds.append((fold_idx, train_images, val_images))

    return folds

# Report: Mean ± Std across K folds
metrics_summary = {
    'mAP': [0.72, 0.68, 0.75, 0.70, 0.73],  # Example
    'precision': [0.74, 0.71, 0.76, 0.72, 0.75],
    'recall': [0.70, 0.66, 0.74, 0.69, 0.72],
}

print(f"mAP: {np.mean(metrics_summary['mAP']):.3f} ± {np.std(metrics_summary['mAP']):.3f}")
```

### Anti-Pattern 4: Training from Scratch on Small Dataset

**What people do:** Initialize YOLOv4 with random weights and train on 165 images.

**Why it's wrong:**
- Will not converge within reasonable epochs
- Overfits severely due to 64M+ parameters vs 165 samples
- Training time explodes for no benefit
- Cannot achieve target mAP > 0.60

**Do this instead:**
```python
# GOOD: Transfer learning from COCO pre-trained weights
def load_pretrained_weights(model, weights_path):
    """
    Load COCO pre-trained weights (trained on 118K images)
    Then fine-tune on face detection task
    """
    state_dict = torch.load(weights_path, map_location='cpu')

    # Load compatible layers (CSPDarknet53 backbone)
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in state_dict.items()
                      if k in model_dict and model_dict[k].shape == v.shape}

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    print(f"Loaded {len(pretrained_dict)} pretrained layers")
    print(f"Fine-tuning all layers with learning rate {CONFIG['train']['lr']}")
    return model

# Result: Faster convergence, better performance, fewer epochs needed
```

### Anti-Pattern 5: Missing Data Augmentation on Small Dataset

**What people do:** Train on 165 images without any augmentation.

**Why it's wrong:**
- Model sees each image only once per epoch
- Cannot generalize to variations (lighting, pose, etc.)
- Severe overfitting guaranteed
- Poor test performance

**Do this instead:**
```python
# GOOD: Comprehensive augmentation for small datasets
import albumentations as A

train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=10, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    A.MotionBlur(blur_limit=3, p=0.2),
    # Mosaic augmentation (4 images combined) - YOLO standard
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

val_transform = A.Compose([])  # No augmentation for validation

# Effective dataset size increased by 8-10x per epoch through augmentation
```

### Anti-Pattern 6: Not Saving Checkpoints During Training

**What people do:** Train for 4 hours on Colab, runtime disconnects, lose all progress.

**Why it's wrong:**
- Colab runtime has maximum session limits (free: ~12 hours, Pro: ~24 hours)
- Unexpected crashes lose all work
- Cannot resume from best epoch
- Wastes compute resources

**Do this instead:**
```python
# GOOD: Periodic checkpointing with best model tracking
def train_epoch(model, loader, optimizer, epoch, fold_idx):
    # Training code...

    # Save checkpoint every N epochs
    if epoch % 10 == 0:
        checkpoint = {
            'epoch': epoch,
            'fold': fold_idx,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_map': val_map,
        }
        torch.save(checkpoint, f'weights/checkpoints/epoch_{epoch}.pth')

    # Save best model (based on mAP)
    if val_map > best_map:
        best_map = val_map
        torch.save(model.state_dict(), 'weights/checkpoints/best.pth')
        print(f"New best model: mAP = {best_map:.4f}")

    # Always save last model for resumption
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, 'weights/checkpoints/last.pth')
```

### Anti-Pattern 7: Not Logging Training Metrics

**What people do:** Print loss to console but don't save anywhere.

**Why it's wrong:**
- Cannot analyze training trends after session ends
- Cannot debug issues post-hoc
- Cannot create loss curves for presentation
- No reproducibility record

**Do this instead:**
```python
# GOOD: Comprehensive logging to file + TensorBoard
import logging
from torch.utils.tensorboard import SummaryWriter

# Setup file logging
logging.basicConfig(
    filename='logs/train.log',
    level=logging.INFO,
    format='%(asctime)s - %(message)s'
)

# Setup TensorBoard
writer = SummaryWriter('logs/tensorboard')

def log_metrics(epoch, metrics):
    # Log to file
    logging.info(
        f"Epoch {epoch}: "
        f"train_loss={metrics['train_loss']:.4f}, "
        f"val_loss={metrics['val_loss']:.4f}, "
        f"mAP={metrics['map']:.4f}, "
        f"F1={metrics['f1']:.4f}"
    )

    # Log to TensorBoard (visualization)
    writer.add_scalar('Loss/train', metrics['train_loss'], epoch)
    writer.add_scalar('Loss/val', metrics['val_loss'], epoch)
    writer.add_scalar('Metrics/mAP', metrics['map'], epoch)
    writer.add_scalar('Metrics/F1', metrics['f1'], epoch)
```

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| GitHub Repositories | Clone via git | WongKinYiu/yolov4, ultralytics/yolov5 for reference |
| arXiv | Download PDF for reference | YOLOv4 paper: arXiv:2004.10934 |
| Yale Face Dataset | Manual download | http://vision.ucsd.edu/content/yale-face-database |
| Google Colab | Notebook environment | Free GPU access, 12-hour session limit |
| Hugging Face Hub | Optional for model sharing | Can share fine-tuned model |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| Dataset → Model | DataLoader | PyTorch Dataset interface, batched loading |
| Model → Loss | Tensors | Forward pass outputs matched to targets |
| Loss → Optimizer | Gradients | Autograd computes, optimizer updates |
| Training → Validation | Model checkpoint | Best model saved periodically |
| Evaluation → Visualization | Metrics data | JSON format for reproducible plotting |
| Notebook → Scripts | Function imports | Reuse modular code in notebook cells |

### Colab-Specific Integration

```
Colab Environment
    ├── Runtime
    │   ├── GPU (T4/V100) - 4-hour limit
    │   ├── RAM (~12GB)
    │   └── Disk (~70GB) - cleared on disconnect
    ├── Integration Points
    │   ├── Google Drive - Mount for persistent storage
    │   ├── GitHub - Clone repositories
    │   └── Hugging Face - Optional model sharing
    └── Session Management
        ├── Save checkpoints to Google Drive
        ├── Upload dataset to Drive
        └── Use gdown/wget for downloads
```

**Colab Integration Pattern:**
```python
# Mount Google Drive for persistent storage
from google.colab import drive
drive.mount('/content/drive')

# Define project path on Drive
DRIVE_PATH = '/content/drive/MyDrive/yolov4_yale'

# Save checkpoints to Drive
torch.save(model.state_dict(), f'{DRIVE_PATH}/weights/best.pth')

# Resume training
if os.path.exists(f'{DRIVE_PATH}/weights/checkpoints/last.pth'):
    checkpoint = torch.load(f'{DRIVE_PATH}/weights/checkpoints/last.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

## Sources

- **arXiv Paper:** "YOLOv4: Optimal Speed and Accuracy of Object Detection" (Bochkovskiy et al., 2020) - arXiv:2004.10934 - HIGH confidence
- **AlexeyAB/darknet:** Official YOLOv4 implementation in C - https://github.com/AlexeyAB/darknet - HIGH confidence
- **ultralytics/yolov5:** Modern PyTorch YOLO implementation with architecture patterns - https://github.com/ultralytics/yolov5 - HIGH confidence
- **ultralytics/ultralytics:** Latest YOLO implementation with updated architecture - https://github.com/ultralytics/ultralytics - HIGH confidence

---

*Architecture research for: YOLOv4 Face Detection*
*Researched: 2026-03-16*
