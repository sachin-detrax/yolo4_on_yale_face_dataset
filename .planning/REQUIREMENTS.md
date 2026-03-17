# Requirements: YOLOv4 Face Detection for COOP Training

**Defined:** 2026-03-16
**Core Value:** Create a working, well-documented YOLOv4 face detection demonstration that COOP candidates can understand, run, and learn from, with validated performance metrics and clear presentation materials.

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### Dataset Preparation

- [x] **DAT-01**: User can load Yale Face Dataset images (PGM/PNG formats) and convert to YOLO annotation format with normalized bounding box coordinates
- [x] **DAT-02**: User can generate custom anchor boxes using k-means clustering on Yale dataset face bounding boxes (replacing default COCO anchors)
- [x] **DAT-03**: User can split dataset using K-Fold cross-validation (K=5 or 10) with subject-level stratification to prevent data leakage
- [x] **DAT-04**: User can create data.yaml configuration file specifying train/val paths, number of classes (nc=1), and class names (face)

### Model Architecture

- [x] **MOD-01**: User can load Tianxiaomo/pytorch-YOLOv4 framework with CSPDarknet53 backbone, PANet neck, and YOLO detection head
- [x] **MOD-02**: User can configure model for single-class face detection (nc=1) with custom anchor boxes derived from Yale dataset
- [x] **MOD-03**: User can load COCO pre-trained weights for transfer learning and configure fine-tuning for face detection

### Training Pipeline

- [x] **TRN-01**: User can configure training hyperparameters (batch size 8-16, learning rate 0.0001-0.0005, epochs 50-200, image size 416, momentum 0.937, weight decay 0.0005)
- [x] **TRN-02**: User can implement training loop with CIoU loss function (confidence, classification, localization components) and gradient monitoring
- [x] **TRN-03**: User can apply data augmentation during training (random horizontal flip p=0.5, rotation -10° to +10°, color jitter brightness/contrast/saturation)
- [x] **TRN-04**: User can save model checkpoints to Google Drive every 10 epochs and retain best model based on validation mAP score
- [x] **TRN-05**: User can implement early stopping when validation mAP plateaus for 10 epochs to prevent overfitting

### Evaluation & Metrics

- [x] **EVAL-01**: User can compute Precision (TP / (TP + FP)), Recall (TP / (TP + FN)), and F1-Score (2 × Precision × Recall / (Precision + Recall)) for validation set
- [x] **EVAL-02**: User can compute mAP@0.5 (Mean Average Precision at IoU threshold 0.5) across all K-Fold validation sets
- [x] **EVAL-03**: User can compute AUC (Area Under ROC Curve) by treating detection as binary classification (face vs. background)
- [x] **EVAL-04**: User can generate confusion matrix showing TP, FP, FN, TN counts for model error analysis
- [x] **EVAL-05**: User can aggregate K-Fold results (mean ± standard deviation) for all metrics (Precision, Recall, F1, mAP@0.5, AUC)

### Inference & Visualization

- [x] **INF-01**: User can run inference on test images with trained model and obtain bounding box predictions with confidence scores
- [x] **INF-02**: User can apply Non-Maximum Suppression (NMS) with IoU threshold 0.45 to remove duplicate detections
- [x] **INF-03**: User can visualize loss curves (train/validation loss per epoch) using matplotlib/seaborn with clear labels
- [x] **INF-04**: User can visualize Precision-Recall curve showing performance trade-offs at different confidence thresholds
- [x] **INF-05**: User can visualize ROC curve with AUC score showing face vs. background discrimination
- [x] **INF-06**: User can visualize sample predictions by drawing bounding boxes and confidence scores on test images using OpenCV

### Colab Integration & Documentation

- [x] **COL-01**: User can run complete workflow in Google Colab notebook with sequential cell execution (no manual intervention required)
- [x] **COL-02**: User can mount Google Drive to save checkpoints, model weights, and evaluation results for session persistence
- [ ] **COL-03**: User can access well-commented code explaining YOLOv4 architecture choices and training decisions for educational purposes
- [x] **COL-04**: User can verify environment setup (PyTorch version, CUDA availability, GPU type) at notebook start

### Presentation Materials

- [ ] **PRN-01**: User can view 6-7 slide presentation covering problem statement, dataset preparation, model architecture, training process, results & evaluation, and conclusion
- [ ] **PRN-02**: Presentation includes YOLOv4 component explanation (CSPDarknet53 backbone, PANet neck, YOLO detection head)
- [ ] **PRN-03**: Presentation includes training loss curves, sample detection results, and key performance metrics (mAP@0.5, F1-Score, AUC)

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Advanced Evaluation

- **EVAL-06**: User can implement precision-recall curve with confidence threshold analysis to find optimal detection threshold
- **EVAL-07**: User can perform hyperparameter sensitivity analysis (learning rate, batch size, image size) with visualization of impact on metrics

### Enhanced Augmentation

- **AUG-01**: User can enable Mosaic augmentation (combine 4 images) to improve model robustness
- **AUG-02**: User can enable Mixup/CutMix augmentation for advanced regularization

### Model Export

- **EXP-01**: User can export trained model to ONNX format for deployment compatibility
- **EXP-02**: User can optimize ONNX model with TensorRT for 2-3x inference speedup

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| From-scratch YOLOv4 implementation | Framework-based approach (Tianxiaomo/pytorch-YOLOv4) prioritized for working results within time constraints |
| Real-time video inference | Colab runtime disconnections and session limits make video streaming impractical; static image focus sufficient for training demo |
| Multi-class detection | Yale Face Dataset contains only faces; single-class detection simplifies model and training pipeline |
| Mobile/edge deployment | Outside scope of COOP training demonstration; adds hardware compatibility work |
| Model deployment services | Training demo focus; production deployment adds infrastructure complexity |
| Face alignment/landmarks | Beyond detection scope; requires additional models and training |
| Tracking algorithms (SORT/DeepSORT) | Single-image detection focus; tracking requires video sequences |
| Multi-GPU training | Colab single-GPU typical; single GPU sufficient for small dataset |
| Advanced augmentation (Mixup, CutMix, Mosaic) | Basic augmentation sufficient for v1; can be added in v2 if overfitting persists |
| Custom backbone networks | CSPDarknet53 is standard YOLOv4 backbone; custom implementation time-prohibitive |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| DAT-01 | Phase 1 | Complete |
| DAT-02 | Phase 1 | Complete |
| DAT-03 | Phase 1 | Complete |
| DAT-04 | Phase 1 | Complete |
| MOD-01 | Phase 2 | Complete |
| MOD-02 | Phase 2 | Complete |
| MOD-03 | Phase 2 | Complete |
| TRN-01 | Phase 3 | Complete |
| TRN-02 | Phase 3 | Complete |
| TRN-03 | Phase 3 | Complete |
| TRN-04 | Phase 3 | Complete |
| TRN-05 | Phase 3 | Complete |
| EVAL-01 | Phase 4 | Complete |
| EVAL-02 | Phase 4 | Complete |
| EVAL-03 | Phase 4 | Complete |
| EVAL-04 | Phase 4 | Complete |
| EVAL-05 | Phase 4 | Complete |
| INF-01 | Phase 5 | Complete |
| INF-02 | Phase 5 | Complete |
| INF-03 | Phase 5 | Complete |
| INF-04 | Phase 5 | Complete |
| INF-05 | Phase 5 | Complete |
| INF-06 | Phase 5 | Complete |
| COL-01 | Phase 6 | Complete |
| COL-02 | Phase 6 | Complete |
| COL-03 | Phase 6 | Pending |
| COL-04 | Phase 6 | Complete |
| PRN-01 | Phase 7 | Pending |
| PRN-02 | Phase 7 | Pending |
| PRN-03 | Phase 7 | Pending |

**Coverage:**
- v1 requirements: 28 total
- Mapped to phases: 28 ✓
- Unmapped: 0

---
*Requirements defined: 2026-03-16*
*Last updated: 2026-03-16 after roadmap creation*
