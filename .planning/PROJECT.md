# YOLOv4 Face Detection for COOP Training

## What This Is

A YOLOv4-based face detection system implemented using the Yale Face Dataset, designed as a practical demonstration for training COOP candidates on deep learning concepts. The project implements object detection using the YOLOv4 architecture adapted for face detection, with comprehensive evaluation metrics and educational documentation.

## Core Value

Create a working, well-documented YOLOv4 face detection demonstration that COOP candidates can understand, run, and learn from, with validated performance metrics and clear presentation materials.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Framework-based YOLOv4 implementation for face detection on Yale Face Dataset
- [ ] Dataset preparation with K-Fold cross-validation (K=5 or 10)
- [ ] Training configuration with proper hyperparameters
- [ ] Comprehensive evaluation metrics (Precision, Recall, F1, AUC, mAP@0.5)
- [ ] Google Colab notebook with complete workflow
- [ ] Educational documentation for COOP candidates
- [ ] 6-7 slide presentation explaining the implementation

### Out of Scope

- From-scratch YOLOv4 architecture implementation — pragmatic framework-based approach prioritized for working results
- Mobile deployment — Colab-first environment
- Real-time video inference — static image focus for training demo
- Multi-class detection — single-class face detection only
- Complex data augmentation beyond basics — focus on core training pipeline

## Context

This project serves as COOP candidate training material, balancing educational value with practical working results. The Yale Face Dataset (~165 images, 15 subjects) is small, making K-Fold cross-validation essential for robust evaluation. Google Colab provides accessible GPU resources for training, with focus on achieving working results that candidates can understand and reproduce.

The PRD specifies performance targets: mAP@0.5 > 0.70 (target), F1-Score > 0.70, training time < 4 hours on Colab GPU. Educational value comes from code comments, documentation, and presentation materials, not from implementing YOLOv4 from scratch.

## Constraints

- **Platform**: Google Colab — accessible GPU environment, shareable notebooks
- **Implementation**: Framework-based — use existing YOLOv4 implementation (WongKinYiu/yolov4 or similar)
- **Dataset**: Yale Face Dataset — small dataset requires careful validation strategy
- **Validation**: K-Fold Cross-Validation (K=5 or 10) — ensures robust performance evaluation on small dataset
- **Time**: Training should complete within 4 hours on Colab GPU
- **Performance**: Target mAP@0.5 > 0.70, minimum > 0.60
- **Deliverables**: Working notebook, documentation, 6-7 slide presentation

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Framework-based implementation | Prioritize working results over educational architecture deep-dive; pragmatic approach given COOP training context | — Pending |
| Google Colab platform | Free GPU access, shareable notebooks, fits COOP training workflow | — Pending |
| K-Fold cross-validation | Small dataset (~165 images) requires robust validation to avoid overfitting; K=5 or 10 provides reliable performance estimates | — Pending |
| Primary priority: Working results | Educational goal met through documentation and presentation, not from architecture implementation | — Pending |

---
*Last updated: 2026-03-16 after project initialization*
