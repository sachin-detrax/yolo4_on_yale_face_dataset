# Pitfalls Research

**Domain:** YOLOv4 Face Detection on Small Datasets
**Researched:** 2026-03-16
**Confidence:** MEDIUM

## Critical Pitfalls

### Pitfall 1: Small Dataset Overfitting Without Proper Validation

**What goes wrong:**
Model appears to train well (low training loss) but performs poorly on unseen images. With only ~165 images in the Yale Face Dataset, the model can memorize training samples rather than learning generalizable face detection patterns.

**Why it happens:**
YOLOv4 has ~64M parameters designed for large datasets like MS COCO (118K images). Training such a capacity-heavy model on only 165 images without proper regularization causes rapid memorization. The standard 80/20 train/test split with only ~33 validation images provides insufficient statistical significance for reliable evaluation.

**How to avoid:**
- Use K-Fold Cross-Validation (K=5 or K=10) as specified in PRD
- Implement strong data augmentation: horizontal flip, random rotation (+/-10 degrees), color jitter, brightness/contrast adjustment
- Consider using YOLOv4-tiny or CSPResNet variants with fewer parameters
- Set aggressive dropout or weight decay in configuration
- Monitor train/validation loss gap closely—if gap widens, reduce model complexity

**Warning signs:**
- Training loss decreases steadily while validation loss plateaus or increases
- Near-perfect mAP on training set (< 0.05 loss) but poor test performance
- Model detects faces only in images that closely resemble training examples (same lighting/pose)

**Phase to address:** Phase 2: Dataset Preparation (splitting strategy) and Phase 4: Training (augmentation implementation)

---

### Pitfall 2: YOLO Annotation Format Errors

**What goes wrong:**
Bounding boxes don't align with faces, boxes are at wrong coordinates, or normalization is incorrect. This causes the model to learn from wrong labels, resulting in poor detection or no detection at all.

**Why it happens:**
YOLO uses normalized coordinates (0-1) where `center_x, center_y` are normalized from image center, not top-left corner. Manually converting from pixel coordinates or using annotation tools that don't support YOLO format leads to systematic errors. Common mistakes include using top-left coordinates as center, not normalizing by image dimensions, or swapping width/height with center coordinates.

**How to avoid:**
- Verify annotation format: `class_id center_x center_y width height` (all 0-1 normalized)
- Create a verification script that visualizes bounding boxes on images before training
- Use established annotation tools: LabelImg (YOLO export), CVAT, or Roboflow
- For Yale Face Dataset (centered faces), generate programmatically rather than manual annotation
- Check that each image has a corresponding .txt file (same basename)

**Warning signs:**
- Training loss doesn't decrease or stays very high
- Model predicts many boxes at image corners (0 or 1 normalized coordinates)
- Visualizing predictions shows boxes completely misaligned with faces

**Phase to address:** Phase 2: Dataset Preparation (annotation generation)

---

### Pitfall 3: GPU Out-of-Memory in Google Colab

**What goes wrong:**
Training crashes with `CUDA out of memory` error, typically during first epoch or with larger batch sizes. YOLOv4 requires significant GPU memory, and Colab's free tier has limited resources.

**Why it happens:**
YOLOv4 has 64M parameters and intermediate activations during backpropagation. Default batch size of 16-32 with 416x416 or 608x608 images exceeds Colab's GPU memory (typically 8-16GB). Additionally, not clearing gradients or accumulating loss tensors across training loops increases memory usage.

**How to avoid:**
- Reduce batch size to 4 or 8 for Colab T4 GPU
- Use smaller image size: 320x320 instead of 608x608
- Set `num_workers > 0` in DataLoader for async loading
- Use `torch.no_grad()` during validation to disable gradient tracking
- Clear gradients with `optimizer.zero_grad(set_to_none=True)` instead of `zero_grad()`
- Use gradient checkpointing if needed: trades compute for memory
- Consider YOLOv4-tiny which uses significantly less memory

**Warning signs:**
- Runtime disconnects during training without error (silent OOM)
- nvidia-smi shows near-full GPU memory (>95%)
- Training starts successfully but crashes on epoch 2 or later

**Phase to address:** Phase 1: Environment Setup (configuration tuning) and Phase 3: Architecture Implementation (memory-efficient choices)

---

### Pitfall 4: Data Leakage in K-Fold Cross-Validation

**What goes wrong:**
Validation metrics appear excellent but fail to generalize to real unseen data. The model performs well because some validation images contain the same subjects as training images, essentially cheating.

**Why it happens:**
The Yale Face Dataset has 15 subjects with 11 images each. If K-Fold splits are done randomly at the image level rather than subject level, images of the same person appear in both training and validation sets. The model learns subject-specific features (e.g., unique facial characteristics) rather than general face detection patterns.

**How to avoid:**
- Implement subject-level splitting: all images of a subject go entirely into one fold
- Use GroupKFold from sklearn: ensures all samples from the same group are in the same fold
- Verify by checking subject IDs across splits—no subject should appear in multiple folds
- Document the splitting strategy in data.yaml and training logs

**Warning signs:**
- mAP on validation set suspiciously high (> 0.90) despite small dataset
- Model detects faces poorly on new subjects but works well on training subjects
- Standard deviation across K-Fold results is very low (suspiciously consistent)

**Phase to address:** Phase 2: Dataset Preparation (K-Fold implementation)

---

### Pitfall 5: Incorrect Anchor Box Configuration

**What goes wrong:**
Detection accuracy is low because default anchor boxes don't match face sizes in the Yale dataset. YOLO's anchor boxes determine the scales at which it detects objects, and using COCO-optimized anchors for face detection causes the model to miss faces entirely.

**Why it happens:**
YOLOv4 default anchors are optimized for 80 object classes in COCO dataset with various sizes. Faces in Yale Face Dataset are much larger relative to image size and have different aspect ratios. Using wrong anchors causes the model to predict boxes at wrong scales, and IoU-based positive sample assignment fails to match ground truth boxes.

**How to avoid:**
- Run k-means clustering on dataset bounding boxes to generate custom anchors
- Use the anchor clustering script from Darknet or PyTorch implementation
- Regenerate anchors if changing image input size
- Verify anchors by visualizing anchor boxes on sample images before training
- For centered faces, expect more square-shaped anchors (aspect ratio ~1.0)

**Warning signs:**
- Loss values don't decrease or converge at a high value (> 5.0)
- Many "objectness" predictions are near zero
- Model predicts multiple small boxes or no boxes at all

**Phase to address:** Phase 2: Dataset Preparation (anchor generation)

---

### Pitfall 6: Colab Runtime Disconnection Without Checkpointing

**What goes wrong:**
Training completes but progress is lost when Colab session times out (typically after 90 minutes of inactivity or 12 hours total). Without checkpointing, entire training must restart, wasting GPU time.

**Why it happens:**
Colab's free tier has session timeouts. Training YOLOv4 for 100 epochs takes 2-4 hours. If the script doesn't save checkpoints periodically, all progress is lost when runtime disconnects.

**How to avoid:**
- Save checkpoint every 5-10 epochs to Google Drive or persistent storage
- Mount Google Drive at session start: `from google.colab import drive; drive.mount('/content/drive')`
- Use Colab's `!` command to copy checkpoints to Drive periodically
- Resume from checkpoint if checkpoint file exists before starting training
- Set up monitoring that logs progress to a file (saved to Drive)

**Warning signs:**
- Training starts but shows "Runtime disconnected" after extended period
- No .pt or .weights checkpoint files found in runtime directory after crash
- Loss curves show only partial progress (e.g., only 30 of 100 epochs)

**Phase to address:** Phase 4: Training Loop (checkpointing strategy)

---

### Pitfall 7: Learning Rate Mismatch with Small Dataset

**What goes wrong:**
Training diverges (loss becomes NaN or explodes) or never converges (loss stays high and flat). Default learning rates designed for large datasets are too aggressive for small datasets.

**Why it happens:**
YOLOv4 default learning rate is 0.001 with specific warmup and decay schedules designed for large datasets. With only 165 images, gradient estimates have high variance. Aggressive learning rates cause overshooting of optimal weights, while too-low rates cause the model to get stuck in poor local minima.

**How to avoid:**
- Use lower learning rate: 0.0001 to 0.0005 for small datasets
- Implement learning rate warmup for first 5-10 epochs
- Use cosine annealing or step decay scheduler
- Monitor gradient norms—if exploding, reduce learning rate
- Consider using Adam optimizer with smaller initial LR instead of SGD with momentum

**Warning signs:**
- Loss becomes NaN or inf during training
- Loss oscillates wildly (up and down) without downward trend
- Loss plateaus at a high value and refuses to decrease

**Phase to address:** Phase 4: Training (hyperparameter configuration)

---

### Pitfall 8: Loss Function Component Mismatch

**What goes wrong:**
Training completes but metrics are poor because loss components aren't balanced correctly. YOLO's loss has three components (objectness, classification, localization), and improper weighting causes the model to optimize for the wrong objective.

**Why it happens:**
For single-class face detection, classification loss is minimal (only 1 class), but objectness and localization loss dominate. Default loss weights from COCO (multi-class) prioritize classification. Without adjustment, the model may learn to predict high objectness scores for everything while ignoring localization accuracy.

**How to avoid:**
- Increase localization loss weight relative to classification for single-class tasks
- Use CIoU (Complete IoU) or DIoU instead of standard IoU for better localization
- Monitor individual loss components separately during training
- For face detection, prioritize IoU loss over objectness loss
- Consider using label smoothing for objectness predictions to prevent overconfidence

**Warning signs:**
- Objectness confidence is high (> 0.9) for all predictions but IoU with ground truth is low
- Many duplicate boxes at same location (high confidence, poor localization)
- Precision is high but recall is very low (confident but missing faces)

**Phase to address:** Phase 3: Architecture Implementation (loss function configuration)

---

### Pitfall 9: Non-Maximum Suppression Threshold Issues

**What goes wrong:**
Evaluation shows multiple bounding boxes for the same face or no boxes at all when faces exist. NMS is supposed to eliminate duplicate detections, but incorrect thresholds cause over-suppression or under-suppression.

**Why it happens:**
NMS removes boxes with IoU above a threshold (typically 0.45). For face detection where faces are relatively uniform in size and centered, default thresholds may be too aggressive (removing valid detections) or too lenient (keeping duplicates). Additionally, small faces may have higher IoU overlap even when representing different faces.

**How to avoid:**
- Tune NMS IoU threshold: 0.35-0.50 typically works for face detection
- Adjust confidence threshold based on precision/recall tradeoff
- Use soft-NMS as alternative for dense detection scenarios
- Test NMS parameters on validation set before final evaluation
- Consider different NMS thresholds for each anchor scale

**Warning signs:**
- Multiple overlapping boxes around same face in visualization
- Faces clearly visible in images but have zero detections
- High precision but very low recall (threshold too aggressive)

**Phase to address:** Phase 5: Evaluation (NMS configuration)

---

### Pitfall 10: Image Preprocessing Mismatch Between Training and Inference

**What goes wrong:**
Model performs well during training but fails during inference. Images are resized, normalized, or augmented differently between training and testing phases.

**Why it happens:**
YOLO expects specific preprocessing: letterboxing (maintaining aspect ratio with padding), normalization (pixel values 0-1 or -1 to 1), and consistent channel ordering (RGB vs BGR). If training uses letterboxing but inference uses direct resizing, or if normalization differs, the model receives input in a different distribution than what it was trained on.

**How to avoid:**
- Create a single preprocessing function used by both training and inference
- Document preprocessing steps clearly: resize method, normalization, letterboxing
- Verify preprocessing by comparing raw vs. preprocessed images visually
- Use the same image size for training and inference (e.g., 416x416)
- Test inference pipeline on a few images before full evaluation

**Warning signs:**
- Inference results look reasonable but metrics are very low
- Visualized predictions are shifted or scaled incorrectly
- Model detects nothing when inference uses different image loader

**Phase to address:** Phase 5: Evaluation (pipeline consistency) and Phase 6: Visualization

---

## Technical Debt Patterns

Shortcuts that seem reasonable but create long-term problems.

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Manual annotation for all images | Quick to start, no setup | Time-consuming, error-prone, not reproducible | Never for 165+ images—automate with script or use annotation tool |
| Using default COCO anchors | No extra computation | Poor detection accuracy, wasted training time | Only for initial prototype testing, not final model |
| Training on simple 80/20 split instead of K-Fold | Faster iteration, less code | Unreliable metrics, risk of overfitting | During early development for quick sanity checks, not final results |
| Skipping data augmentation | Faster training epochs | Severe overfitting on small dataset | Never—absolutely critical for small datasets |
| Using pre-trained weights without verification | Faster convergence, better initial performance | Mismatched architecture, transfer learning issues | Acceptable only after verifying weight architecture matches model config |
| Hardcoding paths and parameters | No config files needed | Difficult to reproduce, inflexible for experiments | Never—use configuration files (YAML, JSON) |
| Training to fixed epoch count without early stopping | Simple training loop | Wasted compute, potential overfitting | Only if validation curves are well-understood from prior runs |

---

## Integration Gotchas

Common mistakes when connecting to external services.

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| Google Colab | Not mounting Drive for checkpoints, assuming /content/ persists | Mount Google Drive at session start, save checkpoints to /content/drive/MyDrive/, resume from checkpoint |
| PyTorch DataLoader | Setting num_workers=0 (synchronous loading), causing GPU to wait for CPU | Set num_workers=2-4 for Colab, use pin_memory=True for faster host-to-GPU transfer |
| YOLO format annotations | Using VOC/COCO format (xmin, ymin, xmax, ymax) instead of normalized center coordinates | Convert to YOLO format: center_x=(xmin+xmax)/(2*width), center_y=(ymin+ymax)/(2*height) |
| Darknet weight loading | Trying to load .weights directly into PyTorch without conversion | Use official conversion scripts or convert using utilities from pytorch-YOLOv4 repo |
| Image resizing | Direct resizing without letterboxing, distorting faces | Use letterboxing (resize maintaining aspect ratio, pad to target size) |
| scikit-learn KFold | Standard KFold causes data leakage with multiple images per subject | Use GroupKFold with subject ID as group to prevent same person in train/val |

---

## Performance Traps

Patterns that work at small scale but fail as usage grows.

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Not clearing gradients | GPU memory increases each epoch, eventual OOM | Use optimizer.zero_grad(set_to_none=True) or manually delete loss tensors | Breaks after 10-20 epochs on small GPU |
| Accumulating loss as tensor | Loss tracking consumes memory, hidden references | Convert to Python float: loss.item() or float(loss) | Breaks after thousands of iterations |
| Large batch sizes on Colab | CUDA OOM, training fails to start | Start with batch=4, increase only if memory available | Breaks immediately with batch > 16 on T4 |
| Synchronous data loading | GPU utilization < 50%, waiting for CPU | Set num_workers=2-4, use pin_memory=True | Visible when GPU throughput is CPU-bound |
| Variable image sizes | Memory fragmentation, unpredictable OOM | Pad to fixed size or use dynamic batch sizing with careful memory management | Breaks when image sizes vary significantly in batch |
| No gradient clipping | Loss spikes, training divergence | Clip gradients at 1.0-5.0 norm value | Breaks with aggressive learning rates or complex data |
| Evaluating every epoch | Training slows dramatically | Evaluate every 5-10 epochs or based on epoch milestones | Becomes significant bottleneck for > 50 epochs |

---

## Security Mistakes

Domain-specific security issues beyond general web security.

| Mistake | Risk | Prevention |
|---------|------|------------|
| Hardcoding dataset paths in notebook | Code not portable, may expose local file structure | Use relative paths from notebook location, document expected directory structure |
| Sharing notebook with API keys in cells | Credentials exposed if notebook shared | Store secrets in environment variables or Colab secrets, never in cells |
| Downloading dataset from unverified sources | Malicious data poisoning, corrupted images | Use official dataset sources (UCSD, Kaggle), verify checksums |
| Unvalidated user uploads for inference | Potential adversarial inputs, DoS via malformed images | Validate image formats, dimensions, and file sizes before inference |
| Not versioning model weights | Inability to reproduce results, security from model tampering | Store weights in version control or with integrity hashes, document training parameters |

---

## UX Pitfalls

Common user experience mistakes in this domain.

| Pitfall | User Impact | Better Approach |
|---------|-------------|-----------------|
| Training with no progress indicators | User doesn't know if training is working or stuck | Display epoch progress bar, log loss every epoch, show ETA |
| No visualization of predictions | User can't qualitatively assess model performance | Generate side-by-side comparison images with ground truth and predictions |
| Metrics only, no interpretation | User doesn't know what values are good or bad | Provide baseline ranges (e.g., mAP > 0.70 is good for this task) |
| Hidden configuration parameters | User can't modify important settings | Put all configurable parameters in a visible config cell or YAML file |
| No error recovery guidance | User abandons when training fails | Provide common error messages with suggested fixes (e.g., "OOM: reduce batch size") |
| Complex directory structure required | User can't set up environment correctly | Provide setup script that creates directory structure automatically |

---

## "Looks Done But Isn't" Checklist

Things that appear complete but are missing critical pieces.

- [ ] **K-Fold Cross-Validation:** Often missing subject-level splitting — verify no subject appears in multiple folds
- [ ] **Custom Anchors:** Often using default COCO anchors — verify k-means clustering was run on Yale dataset boxes
- [ ] **Data Augmentation:** Often only horizontal flip — verify rotation, color jitter, brightness/contrast are applied
- [ ] **Checkpointing:** Often saves only final model — verify periodic checkpoints (every 5-10 epochs) exist
- [ ] **Loss Monitoring:** Often only total loss shown — verify objectness, classification, and localization losses logged separately
- [ ] **Visualization:** Often only shows a few sample images — verify comprehensive prediction visualization across all test images
- [ ] **Metrics Computation:** Often only mAP reported — verify Precision, Recall, F1, AUC are all computed and displayed
- [ ] **Reproducibility:** Often missing random seed setting — verify random seeds for Python, NumPy, PyTorch are set
- [ ] **Preprocessing Consistency:** Often training and inference use different transforms — verify single preprocessing function used everywhere
- [ ] **NMS Threshold Tuning:** Often using default 0.45 — verify threshold was tuned on validation set

---

## Recovery Strategies

When pitfalls occur despite prevention, how to recover.

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Overfitting (small dataset) | HIGH | Reduce model complexity (use YOLOv4-tiny), increase augmentation, implement dropout, add L2 regularization, reduce training epochs |
| Wrong annotation format | HIGH | Regenerate annotations with correct YOLO format, verify with visualization script, retrain from scratch with corrected labels |
| GPU OOM during training | MEDIUM | Reduce batch size, reduce image dimensions, enable gradient checkpointing, clear unused tensors, switch to smaller model variant |
| Data leakage in K-Fold | MEDIUM | Reimplement splits with subject-level grouping, re-run K-Fold evaluation, compare new results to catch overestimation |
| Wrong anchor boxes | MEDIUM | Run k-means clustering on dataset boxes, update config with new anchors, resume training or retrain from checkpoint |
| Colab session timeout | MEDIUM | Mount Google Drive for persistence, implement periodic checkpoint saving, resume training from last checkpoint |
| Learning rate issues | LOW | Reduce learning rate by 10x, implement learning rate scheduler with warmup, add gradient clipping, resume from best checkpoint |
| Loss function imbalance | MEDIUM | Adjust loss component weights, prioritize IoU loss, monitor individual loss components, fine-tune from checkpoint |
| NMS threshold problems | LOW | Tune IoU threshold on validation set, try soft-NMS, test different confidence thresholds |
| Preprocessing mismatch | MEDIUM | Create unified preprocessing function, apply to both training and inference, re-run evaluation |

---

## Pitfall-to-Phase Mapping

How roadmap phases should address these pitfalls.

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| Small Dataset Overfitting | Phase 2 (K-Fold), Phase 4 (augmentation) | Compare train/val loss curves, check for large gap |
| YOLO Annotation Format Errors | Phase 2 (annotation generation) | Visual verification script draws boxes on sample images |
| GPU Out-of-Memory | Phase 1 (environment setup), Phase 3 (model selection) | Run training with target batch size before full run |
| Data Leakage in K-Fold | Phase 2 (K-Fold implementation) | Check subject distribution across folds programmatically |
| Incorrect Anchor Box Configuration | Phase 2 (anchor generation) | Visualize anchors on sample images, verify k-means results |
| Colab Runtime Disconnection | Phase 4 (checkpointing) | Simulate disconnect and resume training |
| Learning Rate Mismatch | Phase 4 (hyperparameter config) | Monitor loss curves for divergence or stagnation |
| Loss Function Component Mismatch | Phase 3 (loss config), Phase 4 (monitoring) | Log and plot each loss component separately |
| Non-Maximum Suppression Issues | Phase 5 (evaluation config) | Test NMS on validation set, tune thresholds |
| Image Preprocessing Mismatch | Phase 5 (pipeline), Phase 6 (visualization) | Visualize preprocessed vs. raw images side-by-side |

---

## Sources

- AlexeyAB/darknet Wiki - YOLOv4 training tips and FAQ (HIGH confidence)
  - https://github.com/AlexeyAB/darknet
  - Provides official guidance on YOLOv4 training, anchor configuration, and common issues

- WongKinYiu/pytorch_YOLOv4 Repository (MEDIUM confidence)
  - https://github.com/WongKinYiu/pytorch_YOLOv4
  - PyTorch implementation with training scripts and configuration examples

- PyTorch Documentation - FAQ and Performance Tuning Guide (HIGH confidence)
  - https://pytorch.org/docs/stable/notes/faq.html
  - https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html
  - Official guidance on GPU memory management, OOM prevention, and performance optimization

- PROJECT.md and PRD_YOLOv4_Yale_Dataset.md (HIGH confidence)
  - Project context: Yale Face Dataset (~165 images, 15 subjects), Google Colab platform
  - Performance targets: mAP@0.5 > 0.70, training < 4 hours
  - Requirements: K-Fold cross-validation, comprehensive metrics

- General object detection best practices (LOW confidence - needs validation)
  - YOLO annotation format requirements and common mistakes
  - Data augmentation strategies for small datasets
  - Anchor box clustering methodologies
  - NMS threshold tuning principles

---

*Pitfalls research for: YOLOv4 Face Detection on Small Datasets*
*Researched: 2026-03-16*
