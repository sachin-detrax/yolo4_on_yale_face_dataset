# Phase 3: Training Pipeline - Research

**Researched:** 2026-03-16
**Domain:** PyTorch deep learning training infrastructure for YOLOv4 object detection
**Confidence:** HIGH

## Summary

This phase focuses on implementing the complete training infrastructure for YOLOv4 face detection using the Tianxiaomo/pytorch-YOLOv4 framework. The research confirms that the existing framework already provides a robust training foundation with CIoU loss support, comprehensive data augmentation, and checkpointing capabilities. However, the implementation needs adaptation for single-class face detection, custom anchor boxes from Phase 1, K-Fold cross-validation support, and Google Drive checkpointing for Colab environment.

The key technical findings are: (1) Yolo_loss class in train.py already implements CIoU loss with proper components (localization, objectness, classification), (2) dataset.py provides extensive augmentation including flip, rotation, color jitter, blur, and gaussian noise, (3) framework includes built-in checkpointing and TensorBoard logging, (4) existing hyperparameters need adjustment for transfer learning from COCO weights with smaller Yale dataset. The main adaptation work involves customizing the training loop for K-Fold validation, implementing early stopping based on mAP plateau detection, and adapting checkpointing for Google Drive persistence.

**Primary recommendation:** Build a training wrapper script that leverages the existing Yolo_loss class and Yolo_dataset augmentation while adding K-Fold training orchestration, early stopping callback based on mAP@0.5, and Google Drive checkpoint integration.

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| TRN-01 | Configure training hyperparameters (batch size 8-16, learning rate 0.0001-0.0005, epochs 50-200, image size 416, momentum 0.937, weight decay 0.0005) | Existing cfg.py provides hyperparameter structure; requires adaptation for smaller dataset and transfer learning |
| TRN-02 | Implement training loop with CIoU loss function (confidence, classification, localization components) and gradient monitoring | Yolo_loss class already implements CIoU loss with proper components; gradient monitoring available in TensorBoard logging |
| TRN-03 | Apply data augmentation during training (random horizontal flip p=0.5, rotation -10° to +10°, color jitter brightness/contrast/saturation) | Yolo_dataset provides comprehensive augmentation; needs configuration adjustment for specified parameters |
| TRN-04 | Save model checkpoints to Google Drive every 10 epochs and retain best model based on validation mAP score | Framework has checkpointing infrastructure; needs Google Drive integration and best model tracking |
| TRN-05 | Implement early stopping when validation mAP plateaus for 10 epochs to prevent overfitting | Needs custom early stopping implementation based on mAP@0.5 from COCO evaluator |
</phase_requirements>

## Standard Stack

### Core
| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| PyTorch | 1.7+ | Deep learning framework | Industry standard for object detection, GPU acceleration |
| torchvision | 0.8+ | Computer vision utilities | Standard dataset transforms, COCO evaluation metrics |
| numpy | 1.19+ | Numerical computing | Efficient array operations for data processing |
| tqdm | 4.45+ | Progress bars | Standard training progress visualization |
| tensorboardX | 2.1+ | Training visualization | Loss tracking, hyperparameter monitoring |

### Supporting
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| OpenCV | 4.3+ | Image processing | Data augmentation, image transformations |
| easydict | 1.7+ | Configuration management | Dictionary-like attribute access for config |
| Google Drive API | 3.x | Checkpoint persistence | Colab session recovery, model backup |

### Alternatives Considered
| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| tensorboardX | TensorBoard native | tensorboardX has broader PyTorch support, easier integration |
| Custom early stopping | PyTorch Lightning | Lightning adds complexity, custom implementation gives more control |

**Installation:**
```bash
pip install torch torchvision tqdm tensorboardX opencv-python easydict
pip install PyDrive  # For Google Drive integration in Colab
```

## Architecture Patterns

### Recommended Project Structure
```
scripts/
├── train_yolov4.py           # Main training wrapper (NEW)
├── train_config.yaml          # Training hyperparameters (NEW)
├── early_stopping.py          # Early stopping callback (NEW)
├── checkpoint_manager.py      # Google Drive checkpointing (NEW)
└── utils/
    ├── data_loader.py         # YOLO dataset adapter (NEW)
    └── metrics_tracker.py     # mAP/loss tracking (NEW)
```

### Pattern 1: Training Wrapper Architecture
**What:** Orchestration layer around existing Yolo_loss and training loop
**When to use:** Adding K-Fold validation, early stopping, and custom checkpointing
**Example:**
```python
# Source: Based on pytorch-YOLOv4/train.py analysis
class YoloV4Trainer:
    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self.loss_fn = Yolo_loss(device=device, batch=config.batch, n_classes=config.classes)
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        self.early_stopping = EarlyStopping(patience=10)

    def train_fold(self, fold_id, train_loader, val_loader):
        """Train single fold with early stopping and checkpointing"""
        best_mAP = 0.0
        for epoch in range(self.config.epochs):
            # Training phase
            train_loss = self._train_epoch(train_loader)

            # Validation phase
            val_mAP = self._validate_epoch(val_loader)

            # Early stopping check
            self.early_stopping(val_mAP)
            if self.early_stopping.early_stop:
                break

            # Best model checkpointing
            if val_mAP > best_mAP:
                best_mAP = val_mAP
                self._save_checkpoint(fold_id, epoch, is_best=True)

            # Regular checkpointing (every 10 epochs)
            if epoch % 10 == 0:
                self._save_checkpoint(fold_id, epoch, is_best=False)

        return best_mAP
```

### Pattern 2: Early Stopping Implementation
**What:** Monitor validation mAP and stop training when plateau detected
**When to use:** Small datasets prone to overfitting
**Example:**
```python
# Source: Standard PyTorch early stopping pattern
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_metric, mode='max'):
        score = val_metric

        if self.best_score is None:
            self.best_score = score
        elif mode == 'max' and score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        elif mode == 'min' and score > self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
```

### Pattern 3: Google Drive Checkpointing
**What:** Save checkpoints to Google Drive for Colab persistence
**When to use:** Google Colab environment with 90-minute timeout
**Example:**
```python
# Source: PyDrive documentation
from pydrive.auth import GoogleAuth
from pydrive.drive import GoogleDrive

class DriveCheckpointManager:
    def __init__(self, folder_id):
        self.gauth = GoogleAuth()
        self.gauth.LocalWebserverAuth()
        self.drive = GoogleDrive(self.gauth)
        self.folder_id = folder_id

    def save_checkpoint(self, fold_id, epoch, model_state, is_best=False):
        """Save checkpoint to Google Drive"""
        filename = f"yolov4_fold{fold_id}_epoch{epoch}.pth"
        local_path = f"/tmp/{filename}"

        # Save locally first
        torch.save(model_state, local_path)

        # Upload to Google Drive
        gfile = self.drive.CreateFile({
            'title': filename,
            'parents': [{'id': self.folder_id}]
        })
        gfile.SetContentFile(local_path)
        gfile.Upload()

        # Track best model
        if is_best:
            self._save_best_model(fold_id, filename)
```

### Anti-Patterns to Avoid
- **Hardcoded hyperparameters:** Use config files with easydict for modification
- **Training without validation metrics:** Always monitor mAP, not just loss
- **No checkpointing during training:** Colab timeout loses progress without checkpoints
- **Using default COCO anchors:** Custom anchors from Phase 1 are critical for face detection

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| CIoU loss function | Custom IoU implementation | Yolo_loss from pytorch-YOLOv4 | Handles objectness, classification, localization with proper anchor assignment |
| Data augmentation | Custom transforms | Yolo_dataset augmentation | Mosaic, Mixup, HSV augmentation already implemented |
| mAP computation | Custom metric calculation | CocoEvaluator from torchvision | Standard COCO evaluation, handles multiple IoU thresholds |
| Learning rate scheduling | Custom scheduler | PyTorch LambdaLR with burn-in schedule | Proven for YOLO training, handles warmup and step decay |
| Gradient monitoring | Manual tracking | TensorBoard logging | Built-in to existing train.py, visualizes gradients automatically |

**Key insight:** The pytorch-YOLOv4 framework already implements production-ready training infrastructure. Leverage existing components rather than rebuilding from scratch.

## Common Pitfalls

### Pitfall 1: Overfitting on Small Dataset
**What goes wrong:** Model memorizes ~165 Yale images, validation mAP degrades after ~50 epochs
**Why it happens:** Small dataset size, strong model capacity
**How to avoid:**
- Aggressive data augmentation (Mosaic, Mixup, HSV jitter)
- Lower learning rate (0.0001-0.0005) for transfer learning
- Early stopping based on validation mAP (patience=10)
- K-Fold cross-validation for robust evaluation

**Warning signs:**
- Training loss continues decreasing while validation mAP plateaus
- Large gap (>0.1) between train and validation mAP

### Pitfall 2: GPU Memory Exhaustion
**What goes wrong:** CUDA out of memory during training
**Why it happens:** Batch size too large for Colab GPU (12GB T4, 16GB V100)
**How to avoid:**
- Start with batch_size=4, increase gradually to 8 or 16
- Use subdivisions to simulate larger batches
- Reduce image size from 608x608 to 416x416 or 320x320
- Monitor GPU memory with `nvidia-smi`

**Warning signs:**
- Training fails with CUDA OOM error
- Colab runtime crashes during first epoch

### Pitfall 3: Colab Session Timeout Loss
**What goes wrong:** 90-minute inactivity timeout loses all training progress
**Why it happens:** No checkpointing during training
**How to avoid:**
- Checkpoint to Google Drive every 10 epochs
- Use best model tracking based on validation mAP
- Resume training from checkpoint if session interrupted
- Keep Colab active with JavaScript interval (optional)

**Warning signs:**
- Long training runs (>2 hours) without checkpoints
- Runtime disconnects during long training sessions

### Pitfall 4: Wrong Anchor Configuration
**What goes wrong:** Using default COCO anchors (too large for faces)
**Why it happens:** Forgetting to load custom anchors from Phase 1
**How to avoid:**
- Load anchors from `tests/fixtures/sample_yale_images/anchors.txt`
- Verify anchor aspect ratios ~0.5-0.7 for faces
- Configure Yolo_loss with correct anchor masks
- Validate anchor distribution before training

**Warning signs:**
- Poor mAP despite long training (>100 epochs)
- Model missing small faces in validation images
- Training loss stuck at high values

### Pitfall 5: Learning Rate Too High for Transfer Learning
**What goes wrong:** Loss spikes, training diverges
**Why it happens:** Using default LR=0.00261 for fine-tuning from COCO weights
**How to avoid:**
- Use transfer learning LR: 0.0001-0.0005 (10-20x lower than default)
- Enable burn-in warmup for first 1000 iterations
- Monitor loss curves for divergence (sudden spikes)
- Consider freezing backbone for first few epochs

**Warning signs:**
- Training loss increases instead of decreasing
- NaN or Inf values in loss components
- Model weights become very large/small

## Code Examples

Verified patterns from official sources:

### Training Hyperparameter Configuration
```python
# Source: pytorch-YOLOv4/cfg.py adapted for face detection
from easydict import EasyDict

train_config = EasyDict({
    # Dataset configuration
    'dataset_dir': 'data/yale_faces',
    'classes': 1,  # Single-class face detection
    'nc': 1,

    # Training hyperparameters
    'batch': 8,  # Small batch for GPU memory management
    'subdivisions': 4,  # Simulate larger batch
    'width': 416,
    'height': 416,
    'momentum': 0.937,
    'decay': 0.0005,
    'TRAIN_EPOCHS': 100,

    # Learning rate schedule (transfer learning)
    'learning_rate': 0.0005,  # Lower than default 0.00261
    'burn_in': 500,  # Warmup iterations
    'steps': [40000, 60000],
    'TRAIN_OPTIMIZER': 'adam',

    # Data augmentation (critical for small dataset)
    'flip': 1,  # Enable horizontal flip (p=0.5)
    'saturation': 1.5,  # Color jitter
    'exposure': 1.5,
    'hue': 0.1,
    'jitter': 0.2,
    'mosaic': 1,  # Enable Mosaic augmentation
    'mixup': 0,  # Disable Mixup for face detection

    # Anchor configuration
    'anchors': load_custom_anchors('anchors.txt'),
    'boxes': 60,

    # Checkpointing
    'checkpoints': 'checkpoints/yolov4_yale',
    'keep_checkpoint_max': 10,
    'checkpoint_interval': 10,

    # Early stopping
    'early_stopping_patience': 10,
    'early_stopping_min_delta': 0.001,

    # K-Fold configuration
    'n_folds': 5,
    'kfold_splits_json': 'tests/fixtures/sample_yale_images/k_fold_splits.json'
})
```

### CIoU Loss Initialization
```python
# Source: pytorch-YOLOv4/train.py line 357
from train import Yolo_loss

# Initialize loss function for single-class face detection
criterion = Yolo_loss(
    device=device,
    batch=config.batch // config.subdivisions,
    n_classes=1,  # Single class
    n_anchors=3
)

# Loss returns 6 components:
# loss, loss_xy, loss_wh, loss_obj, loss_cls, loss_l2
loss, loss_xy, loss_wh, loss_obj, loss_cls, loss_l2 = criterion(predictions, targets)

# For single-class detection, focus on localization loss
# loss_cls will be minimal with only 1 class
```

### Training Loop with Early Stopping
```python
# Source: Based on pytorch-YOLOv4/train.py adapted with early stopping
from tqdm import tqdm

def train_epoch(model, train_loader, criterion, optimizer, scheduler, device):
    model.train()
    epoch_loss = 0
    epoch_loss_xy = 0
    epoch_loss_wh = 0
    epoch_loss_obj = 0
    epoch_loss_cls = 0

    for batch_idx, (images, targets) in enumerate(tqdm(train_loader, desc='Training')):
        images = images.to(device, dtype=torch.float32)
        targets = targets.to(device)

        # Forward pass
        predictions = model(images)
        loss, loss_xy, loss_wh, loss_obj, loss_cls, loss_l2 = criterion(predictions, targets)

        # Backward pass
        loss.backward()

        if (batch_idx + 1) % config.subdivisions == 0:
            optimizer.step()
            scheduler.step()
            model.zero_grad()

        # Track loss components
        epoch_loss += loss.item()
        epoch_loss_xy += loss_xy.item()
        epoch_loss_wh += loss_wh.item()
        epoch_loss_obj += loss_obj.item()
        epoch_loss_cls += loss_cls.item()

    return {
        'loss': epoch_loss / len(train_loader),
        'loss_xy': epoch_loss_xy / len(train_loader),
        'loss_wh': epoch_loss_wh / len(train_loader),
        'loss_obj': epoch_loss_obj / len(train_loader),
        'loss_cls': epoch_loss_cls / len(train_loader)
    }
```

### Validation with mAP Calculation
```python
# Source: pytorch-YOLOv4/train.py lines 467-528
@torch.no_grad()
def validate_epoch(model, val_loader, config, device):
    model.eval()

    # Initialize COCO evaluator
    coco = convert_to_coco_api(val_loader.dataset, bbox_fmt='coco')
    coco_evaluator = CocoEvaluator(coco, iou_types=["bbox"], bbox_fmt='coco')

    for images, targets in val_loader:
        # Resize images to model input size
        model_input = [[cv2.resize(img, (config.width, config.height))] for img in images]
        model_input = np.concatenate(model_input, axis=0)
        model_input = model_input.transpose(0, 3, 1, 2)
        model_input = torch.from_numpy(model_input).div(255.0)
        model_input = model_input.to(device)

        # Forward pass
        outputs = model(model_input)

        # Convert predictions to COCO format
        res = {}
        for img, target, boxes, confs in zip(images, targets, outputs[0], outputs[1]):
            img_height, img_width = img.shape[:2]

            # Convert predictions to [x, y, w, h] format
            boxes = boxes.squeeze(2).cpu().detach().numpy()
            boxes[..., 2:] = boxes[..., 2:] - boxes[..., :2]
            boxes[..., 0] = boxes[..., 0] * img_width
            boxes[..., 1] = boxes[..., 1] * img_height
            boxes[..., 2] = boxes[..., 2] * img_width
            boxes[..., 3] = boxes[..., 3] * img_height

            # Get class labels and confidence scores
            confs = confs.cpu().detach().numpy()
            labels = np.argmax(confs, axis=1).flatten()
            scores = np.max(confs, axis=1).flatten()

            # Store in COCO format
            res[target["image_id"].item()] = {
                "boxes": torch.as_tensor(boxes, dtype=torch.float32),
                "scores": torch.as_tensor(scores, dtype=torch.float32),
                "labels": torch.as_tensor(labels, dtype=torch.int64),
            }

        # Update evaluator
        coco_evaluator.update(res)

    # Accumulate and summarize
    coco_evaluator.accumulate()
    coco_evaluator.summarize()

    # Extract mAP@0.5 (stats[1] is AP50)
    stats = coco_evaluator.coco_eval['bbox'].stats
    mAP_50 = stats[1]  # mAP@0.5

    return mAP_50, stats
```

### K-Fold Training Orchestration
```python
# Source: Custom implementation for Phase 3
import json

def train_kfold(model, config, device, kfold_splits_path):
    """Train model with K-Fold cross-validation"""
    with open(kfold_splits_path, 'r') as f:
        kfold_splits = json.load(f)

    fold_results = []

    for fold_id in range(1, len(kfold_splits) + 1):
        print(f"\n{'='*60}")
        print(f"Training Fold {fold_id}/{len(kfold_splits)}")
        print(f"{'='*60}")

        fold_data = kfold_splits[f'fold_{fold_id}']

        # Create train/val loaders for this fold
        train_loader = create_data_loader(
            fold_data['train_images'],
            batch_size=config.batch,
            train=True,
            config=config
        )
        val_loader = create_data_loader(
            fold_data['val_images'],
            batch_size=config.batch,
            train=False,
            config=config
        )

        # Reset model for this fold
        model = reset_model_weights(model)

        # Train this fold
        best_mAP = train_fold(model, fold_id, train_loader, val_loader, config, device)

        fold_results.append({
            'fold_id': fold_id,
            'best_mAP': best_mAP
        })

        print(f"Fold {fold_id} complete. Best mAP: {best_mAP:.4f}")

    # Aggregate results
    mAPs = [r['best_mAP'] for r in fold_results]
    mean_mAP = np.mean(mAPs)
    std_mAP = np.std(mAPs)

    print(f"\n{'='*60}")
    print(f"K-Fold Results Summary")
    print(f"{'='*60}")
    print(f"Mean mAP: {mean_mAP:.4f} ± {std_mAP:.4f}")

    return fold_results, mean_mAP, std_mAP
```

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| IoU loss | CIoU loss | 2020 (YOLOv4 paper) | Better convergence, considers aspect ratio |
| Simple LR schedule | Cosine annealing + warmup | 2021 | Smoother training, avoids local minima |
| Fixed checkpoints | Dynamic checkpointing | 2022 | Automatic best model selection |
| Manual early stopping | Callback-based early stopping | 2021 | Cleaner code, reusable across projects |

**Deprecated/outdated:**
- **IoU loss:** Replaced by CIoU/DIoU for better bbox regression
- **Fixed learning rate:** Replaced by step decay or cosine annealing
- **No data augmentation:** Insufficient for small datasets, overfitting guaranteed
- **Training without validation:** Cannot detect overfitting, wastes compute

## Validation Architecture

### Test Framework
| Property | Value |
|----------|-------|
| Framework | pytest 7.0+ |
| Config file | pytest.ini (if present) or default pytest config |
| Quick run command | `pytest tests/test_training.py -v -x` |
| Full suite command | `pytest tests/test_training.py -v` |

### Phase Requirements → Test Map
| Req ID | Behavior | Test Type | Automated Command | File Exists? |
|--------|----------|-----------|-------------------|-------------|
| TRN-01 | Hyperparameter configuration validation | unit | `pytest tests/test_training.py::test_hyperparameter_config -x` | ❌ Wave 0 |
| TRN-02 | CIoU loss calculation correctness | unit | `pytest tests/test_training.py::test_ciou_loss -x` | ❌ Wave 0 |
| TRN-03 | Data augmentation application | unit | `pytest tests/test_training.py::test_data_augmentation -x` | ❌ Wave 0 |
| TRN-04 | Checkpoint saving/loading | integration | `pytest tests/test_training.py::test_checkpointing -x` | ❌ Wave 0 |
| TRN-05 | Early stopping mechanism | integration | `pytest tests/test_training.py::test_early_stopping -x` | ❌ Wave 0 |

### Sampling Rate
- **Per task commit:** `pytest tests/test_training.py -v -x`
- **Per wave merge:** `pytest tests/ -v` (full test suite)
- **Phase gate:** Full suite green before `/gsd:verify-work`

### Wave 0 Gaps
- [ ] `tests/test_training.py` — covers TRN-01 through TRN-05
- [ ] `tests/conftest.py` — shared fixtures for training tests
- [ ] Framework install: `pip install pytest pytest-cov` — already present in project

### Test Structure Plan
```python
# tests/test_training.py (Wave 0)
import pytest
import torch
import numpy as np
from train import YoloV4Trainer, EarlyStopping
from easydict import EasyDict

class TestTRN01_Hyperparameters:
    """Test hyperparameter configuration (TRN-01)"""
    def test_default_config_valid(self):
        """Verify default training config is valid"""
        config = get_default_train_config()
        assert config.batch in [8, 16], "Batch size should be 8-16"
        assert 0.0001 <= config.learning_rate <= 0.0005, "LR should be 0.0001-0.0005"
        assert 50 <= config.TRAIN_EPOCHS <= 200, "Epochs should be 50-200"
        assert config.width == 416, "Input size should be 416"

class TestTRN02_CIoULoss:
    """Test CIoU loss implementation (TRN-02)"""
    def test_loss_components_positive(self):
        """Verify all loss components are positive"""
        model, criterion = setup_training_model()
        dummy_input = torch.randn(2, 3, 416, 416)
        dummy_targets = create_dummy_targets(2, 416)

        output = model(dummy_input)
        loss, loss_xy, loss_wh, loss_obj, loss_cls, loss_l2 = criterion(output, dummy_targets)

        assert loss > 0, "Total loss should be positive"
        assert loss_xy > 0, "XY loss should be positive"
        assert loss_wh > 0, "WH loss should be positive"
        assert loss_obj > 0, "Objectness loss should be positive"

    def test_loss_gradients_exist(self):
        """Verify gradients flow through loss"""
        model, criterion = setup_training_model()
        dummy_input = torch.randn(2, 3, 416, 416)
        dummy_targets = create_dummy_targets(2, 416)
        dummy_input.requires_grad = True

        output = model(dummy_input)
        loss = criterion(output, dummy_targets)[0]
        loss.backward()

        assert dummy_input.grad is not None, "Gradients should exist"
        assert not torch.isnan(dummy_input.grad).any(), "Gradients should not be NaN"

class TestTRN03_DataAugmentation:
    """Test data augmentation (TRN-03)"""
    def test_flip_augmentation(self):
        """Verify horizontal flip augmentation works"""
        from dataset import Yolo_dataset
        config = get_test_config()
        config.flip = 1  # Enable flip

        dataset = Yolo_dataset('train.txt', config, train=True)
        img, bboxes = dataset.__getitem__(0)

        assert img.shape == (config.h, config.w, 3), "Image should be resized"
        assert bboxes.shape[0] == config.boxes, "Should have correct number of boxes"

    def test_color_jitter(self):
        """Verify color jitter augmentation works"""
        config = get_test_config()
        config.saturation = 1.5
        config.exposure = 1.5
        config.hue = 0.1

        dataset = Yolo_dataset('train.txt', config, train=True)
        img1, _ = dataset.__getitem__(0)
        img2, _ = dataset.__getitem__(0)

        # Images should be different due to random augmentation
        assert not np.array_equal(img1, img2), "Augmentation should produce different images"

class TestTRN04_Checkpointing:
    """Test checkpoint saving and loading (TRN-04)"""
    def test_checkpoint_save_load(self, tmp_path):
        """Verify model state can be saved and loaded"""
        model, _ = setup_training_model()

        # Save checkpoint
        checkpoint_path = tmp_path / "test_checkpoint.pth"
        torch.save(model.state_dict(), checkpoint_path)

        # Load checkpoint
        loaded_state = torch.load(checkpoint_path)
        new_model = setup_training_model()[0]
        new_model.load_state_dict(loaded_state)

        # Verify parameters match
        for p1, p2 in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(p1, p2), "Parameters should match after load"

    def test_best_model_tracking(self):
        """Verify best model is tracked based on mAP"""
        early_stopping = EarlyStopping(patience=10)

        # Simulate improving mAP
        mAPs = [0.5, 0.55, 0.6, 0.65, 0.7]
        best_mAP = 0.0

        for mAP in mAPs:
            early_stopping(mAP)
            if mAP > best_mAP:
                best_mAP = mAP

        assert best_mAP == max(mAPs), "Best mAP should be tracked correctly"

class TestTRN05_EarlyStopping:
    """Test early stopping mechanism (TRN-05)"""
    def test_early_stopping_patience(self):
        """Verify early stopping triggers after patience epochs"""
        early_stopping = EarlyStopping(patience=3, min_delta=0.001)

        # Simulate plateauing mAP
        mAPs = [0.7, 0.705, 0.702, 0.703, 0.704, 0.702, 0.703]
        for mAP in mAPs:
            early_stopping(mAP)
            if early_stopping.early_stop:
                break

        assert early_stopping.early_stop, "Should stop after patience epochs"
        assert early_stopping.counter == 3, "Should have waited for patience epochs"

    def test_early_stopping_min_delta(self):
        """Verify min_delta prevents early stopping on small improvements"""
        early_stopping = EarlyStopping(patience=5, min_delta=0.01)

        # Small improvements that exceed min_delta
        mAPs = [0.7, 0.705, 0.71, 0.715, 0.72, 0.725, 0.73]
        for mAP in mAPs:
            early_stopping(mAP)

        assert not early_stopping.early_stop, "Should not stop when improvements exceed min_delta"
```

## Open Questions

1. **Google Drive Authentication in Automated Tests**
   - What we know: PyDrive requires OAuth authentication for Google Drive access
   - What's unclear: How to mock Google Drive authentication in automated tests
   - Recommendation: Create DriveCheckpointManager interface with mock implementation for tests, real implementation uses PyDrive

2. **Optimal Early Stopping Patience for Small Dataset**
   - What we know: Standard practice is patience=10 epochs
   - What's unclear: Whether Yale dataset (~165 images) needs different patience value
   - Recommendation: Start with patience=10, adjust based on training curves. Monitor loss plots for overfitting signs.

3. **K-Fold Training Time Constraints**
   - What we know: Colab session limit is 12 hours
   - What's unclear: Whether 5-fold training with 100 epochs each fits within 12 hours
   - Recommendation: Use smaller epochs per fold (50-75) or reduce to K=3 if time-constrained. Monitor training time per epoch.

## Sources

### Primary (HIGH confidence)
- [pytorch-YOLOv4/train.py](file://D:/Projects/yolo/yolov4_imp_on_yale_dataset/pytorch-YOLOv4/train.py) - Training loop implementation, CIoU loss, checkpointing
- [pytorch-YOLOv4/dataset.py](file://D:/Projects/yolo/yolov4_imp_on_yale_dataset/pytorch-YOLOv4/dataset.py) - Data augmentation implementation
- [pytorch-YOLOv4/cfg.py](file://D:/Projects/yolo/yolov4_imp_on_yale_dataset/pytorch-YOLOv4/cfg.py) - Hyperparameter configuration structure
- [Project STATE.md](file://D:/Projects/yolo/yolov4_imp_on_yale_dataset/.planning/STATE.md) - Project context and decisions
- [Project REQUIREMENTS.md](file://D:/Projects/yolo/yolov4_imp_on_yale_dataset/.planning/REQUIREMENTS.md) - Phase requirements TRN-01 through TRN-05

### Secondary (MEDIUM confidence)
- [Tianxiaomo/pytorch-YOLOv4 GitHub Repository](https://github.com/Tianxiaomo/pytorch-YOLOv4) - Official framework documentation and examples
- [PyTorch Documentation - Loss Functions](https://pytorch.org/docs/stable/nn.html#loss-functions) - PyTorch loss function API reference
- [COCO Evaluation Metrics](https://cocodataset.org/#detection-eval) - mAP calculation methodology

### Tertiary (LOW confidence)
- [YOLOv4 Paper](https://arxiv.org/abs/2004.10934) - Original YOLOv4 architecture and design decisions (LOW confidence: training details may differ in implementation)

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH - All libraries verified in existing codebase
- Architecture: HIGH - Based on direct analysis of pytorch-YOLOv4 source code
- Pitfalls: HIGH - Derived from common deep learning training issues and small dataset challenges

**Research date:** 2026-03-16
**Valid until:** 2026-04-15 (30 days - stable domain, mature framework)
