# YOLOv4 Face Detection on Yale Dataset

A comprehensive implementation of YOLOv4 object detection for face recognition tasks, specifically designed for COOP training and educational purposes. This project demonstrates the complete machine learning pipeline from dataset preparation through model training, evaluation, and visualization.

## 🎯 Project Overview

This project implements YOLOv4 (You Only Look Once version 4) architecture for detecting faces in the Yale Face Dataset. It's designed as an educational resource for training COOP candidates on deep learning concepts, particularly:

- Object detection with YOLOv4
- Transfer learning from COCO pre-trained weights
- K-Fold cross-validation for robust evaluation
- Comprehensive metric analysis (Precision, Recall, F1, AUC, mAP)
- Google Colab integration for accessible GPU training

## 📊 Key Features

### Dataset Preparation
- **Yale Face Dataset Conversion**: Automatic conversion from PGM/PNG to YOLO annotation format
- **Custom Anchor Generation**: K-means clustering for dataset-specific anchor boxes
- **K-Fold Cross-Validation**: Subject-level stratification (K=5 or K=10) to prevent data leakage
- **Data Configuration**: Automated `data.yaml` generation for YOLO training

### Model Architecture
- **CSPDarknet53 Backbone**: Cross Stage Partial network with Mish activation
- **PANet Neck**: Path Aggregation Network for multi-scale feature fusion
- **YOLO Detection Head**: Multi-scale detection at 13×13, 26×26, 52×52 resolutions
- **Transfer Learning**: COCO pre-trained weights for faster convergence

### Training Pipeline
- **Optimized Hyperparameters**: Batch size 8-16, learning rate 0.0001-0.0005
- **CIoU Loss Function**: Complete IoU for better bounding box localization
- **Data Augmentation**: Horizontal flip, rotation, color jitter for robustness
- **Checkpointing**: Automatic saves every 10 epochs
- **Early Stopping**: Prevents overfitting on small dataset

### Evaluation Metrics
- **Precision & Recall**: Standard detection metrics
- **F1-Score**: Harmonic mean of precision and recall
- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
- **AUC-ROC**: Area Under ROC Curve for binary classification
- **Confusion Matrix**: TP, FP, FN, TN analysis

### Visualization
- **Loss Curves**: Training and validation loss over epochs
- **Precision-Recall Curves**: Performance trade-off analysis
- **ROC Curves**: True positive rate vs false positive rate
- **Detection Overlays**: Visual sample predictions with confidence scores

## 🏗️ Project Structure

```
yolov4_imp_on_yale_dataset_completed/
├── .planning/                    # Project planning documentation
│   ├── PROJECT.md               # Project overview and requirements
│   ├── ROADMAP.md               # Phase-by-phase implementation plan
│   ├── REQUIREMENTS.md           # Detailed requirements with traceability
│   ├── STATE.md                 # Current project state and progress
│   └── phases/                 # Individual phase documentation
│       ├── 01-dataset-preparation/
│       ├── 02-model-architecture/
│       ├── 03-training-pipeline/
│       ├── 04-evaluation-metrics/
│       ├── 05-inference-visualization/
│       ├── 06-colab-integration-documentation/
│       └── 07-presentation-materials/
├── scripts/                     # Implementation scripts
│   ├── convert_yale_to_yolo.py     # Dataset format conversion
│   ├── generate_anchors.py          # Custom anchor generation
│   ├── create_kfold_splits.py      # K-Fold cross-validation
│   ├── create_data_yaml.py          # Data configuration
│   ├── configure_model.py           # Model setup
│   ├── load_model.py               # Model loading
│   ├── download_weights.py          # COCO weights download
│   ├── configure_training.py        # Training configuration
│   ├── train_model.py              # Training loop
│   ├── compute_metrics.py          # Metric computation
│   ├── evaluate_kfold.py           # K-Fold evaluation
│   ├── aggregate_metrics.py        # Results aggregation
│   ├── run_inference.py            # Inference pipeline
│   ├── visualize_training.py       # Training visualization
│   ├── visualize_metrics.py        # Metrics visualization
│   └── visualize_detections.py    # Detection overlay
├── tests/                       # Unit tests
│   ├── test_training.py
│   ├── test_training_loop.py
│   ├── test_checkpointing.py
│   ├── test_evaluation.py
│   ├── test_inference.py
│   └── test_visualization.py
├── pytorch-YOLOv4/             # YOLOv4 framework
│   ├── cfg.py                   # Configuration
│   ├── dataset.py               # Dataset handling
│   ├── models.py                # Model architectures
│   ├── train.py                # Training script
│   ├── demo.py                 # Inference demo
│   └── tool/                  # Utility functions
├── notebooks/                   # Jupyter notebooks
│   └── YOLOv4_Face_Detection_Yale.ipynb  # Complete workflow
├── requirements.txt             # Python dependencies
├── .gitignore                 # Git ignore patterns
└── README.md                  # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Google Colab (recommended) or local GPU
- 8+ GB RAM
- CUDA-capable GPU (NVIDIA)

### Installation

```bash
# Clone the repository
git clone https://github.com/sachin-detrax/yolo4_on_yale_face_dataset.git
cd yolo4_on_yale_face_dataset

# Install dependencies
pip install -r requirements.txt

# For Google Colab
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Dataset Preparation

```bash
# Convert Yale Face Dataset to YOLO format
python scripts/convert_yale_to_yolo.py \
    --input_dir /path/to/yale_dataset \
    --output_dir /path/to/output

# Generate custom anchor boxes
python scripts/generate_anchors.py \
    --data_dir /path/to/output \
    --num_anchors 9

# Create K-Fold splits
python scripts/create_kfold_splits.py \
    --data_dir /path/to/output \
    --k_folds 5

# Generate data.yaml
python scripts/create_data_yaml.py \
    --data_dir /path/to/output \
    --k_fold 0
```

### Model Training

```bash
# Configure and load model
python scripts/configure_model.py \
    --anchors_path output/anchors.txt \
    --nc 1

# Download COCO pre-trained weights
python scripts/download_weights.py \
    --output_dir output/model_weights/

# Train model
python scripts/train_model.py \
    --data_dir output/data.yaml \
    --weights_path output/model_weights/yolov4.pth \
    --output_dir output/training
```

### Evaluation

```bash
# Compute evaluation metrics
python scripts/compute_metrics.py \
    --model_path output/training/best.pth \
    --data_dir output/data.yaml

# Run K-Fold evaluation
python scripts/evaluate_kfold.py \
    --data_dir output/data.yaml \
    --k_folds 5

# Aggregate results
python scripts/aggregate_metrics.py \
    --results_dir output/evaluation
```

### Visualization

```bash
# Visualize training curves
python scripts/visualize_training.py \
    --log_dir output/training

# Visualize detection metrics
python scripts/visualize_metrics.py \
    --results_dir output/evaluation

# Run inference and visualize detections
python scripts/run_inference.py \
    --model_path output/training/best.pth \
    --image_dir output/test_images \
    --output_dir output/detections
```

## 📓 Google Colab Notebook

The complete workflow is available as a Jupyter notebook in `notebooks/YOLOv4_Face_Detection_Yale.ipynb`.

**Notebook features:**
- Complete environment setup and verification
- Step-by-step pipeline execution
- Google Drive integration for checkpointing
- Educational markdown sections explaining each phase
- Visualizations and result summaries

**To run in Colab:**
1. Open `notebooks/YOLOv4_Face_Detection_Yale.ipynb`
2. Select "Runtime" → "Change runtime type" → "GPU"
3. Run cells sequentially from top to bottom
4. Follow prompts for Google Drive mounting

## 🎓 Educational Value

This project serves as a comprehensive learning resource for:

### Deep Learning Concepts
- **CNN Architectures**: Understanding backbone, neck, and head components
- **Object Detection**: YOLOv4 architecture and anchor mechanisms
- **Transfer Learning**: Leveraging pre-trained weights for new tasks
- **Loss Functions**: CIoU loss for localization and BCE for classification

### Machine Learning Best Practices
- **Cross-Validation**: K-Fold validation for robust evaluation
- **Data Augmentation**: Improving model generalization
- **Early Stopping**: Preventing overfitting
- **Hyperparameter Tuning**: Learning rate, batch size, and augmentation strategies

### Computer Vision Techniques
- **Bounding Box Detection**: Normalized coordinate systems
- **Non-Maximum Suppression**: Removing duplicate detections
- **Multi-Scale Detection**: Processing at different resolutions
- **Anchor Box Clustering**: K-means for dataset-specific priors

## 📈 Performance Metrics

### Target Performance
- **mAP@0.5**: > 0.70 (target), > 0.60 (minimum)
- **F1-Score**: > 0.70
- **Precision**: > 0.70
- **Recall**: > 0.70
- **Training Time**: < 4 hours on Colab GPU

### Dataset Statistics
- **Total Images**: ~165 images
- **Subjects**: 15 individuals
- **Images per Subject**: ~11
- **Classes**: 1 (face)
- **Annotation Format**: YOLO (normalized bounding boxes)

## 🔬 Technical Details

### YOLOv4 Architecture

**Backbone: CSPDarknet53**
- Cross Stage Partial connections for gradient flow
- Mish activation function for better performance
- Spatial Pyramid Pooling (SPP) for multi-scale features

**Neck: PANet**
- Path Aggregation Network
- Bottom-up and top-down feature fusion
- Enhanced multi-scale feature representation

**Head: YOLO Detection**
- 3 output scales: 13×13, 26×26, 52×52
- Anchor-based bounding box prediction
- Confidence and classification scores

### Training Configuration

```yaml
Model Configuration:
  - Backbone: CSPDarknet53
  - Neck: PANet
  - Output Scales: [13, 26, 52]
  - Number of Classes: 1 (face)
  - Input Size: 416×416

Training Hyperparameters:
  - Batch Size: 8-16
  - Learning Rate: 0.0001-0.0005
  - Epochs: 50-200
  - Optimizer: Adam
  - Momentum: 0.937
  - Weight Decay: 0.0005

Loss Function:
  - CIoU Loss (localization)
  - Binary Cross-Entropy (objectness)
  - Binary Cross-Entropy (classification)

Data Augmentation:
  - Horizontal Flip: p=0.5
  - Rotation: -10° to +10°
  - Color Jitter: brightness, contrast, saturation
```

## 🛠️ Development & Testing

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test suite
pytest tests/test_training.py
pytest tests/test_evaluation.py
pytest tests/test_inference.py

# Run with coverage
pytest tests/ --cov=scripts --cov-report=html
```

### Project Phases

The project is organized into 7 development phases:

1. **Phase 1**: Dataset Preparation ✅
   - YOLO format conversion
   - Custom anchor generation
   - K-Fold cross-validation

2. **Phase 2**: Model Architecture ✅
   - CSPDarknet53 backbone
   - PANet neck
   - COCO weights loading

3. **Phase 3**: Training Pipeline ✅
   - Training loop implementation
   - CIoU loss function
   - Checkpointing and early stopping

4. **Phase 4**: Evaluation & Metrics ✅
   - Precision, Recall, F1 computation
   - mAP@0.5 calculation
   - AUC-ROC analysis

5. **Phase 5**: Inference & Visualization 🚧
   - Inference pipeline
   - NMS implementation
   - Result visualization

6. **Phase 6**: Colab Integration 🚧
   - Notebook workflow
   - Google Drive integration
   - Educational documentation

7. **Phase 7**: Presentation Materials 📋
   - 6-7 slide presentation
   - Architecture explanation
   - Results and conclusions

## 🤝 Contributing

This project is primarily designed for educational purposes. For improvements or bug fixes:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project uses the Tianxiaomo/pytorch-YOLOv4 framework under the Apache-2.0 license.

## 📚 References

### YOLOv4 Paper
Bochkovskiy, A., Wang, C. Y., & Liao, H. Y. M. (2020). "YOLOv4: Optimal Speed and Accuracy of Object Detection." arXiv preprint arXiv:2004.10934.

### YOLOv4 Framework
Tianxiaomo. (2020). "Pytorch implementation of YOLOv4." GitHub: https://github.com/Tianxiaomo/pytorch-YOLOv4

### Yale Face Dataset
Georghiades, A. S., Belhumeur, P. N., & Kriegman, D. J. (2001). "From Few to Many: Illumination Cone Models for Face Recognition under Variable Lighting and Pose." IEEE Transactions on Pattern Analysis and Machine Intelligence.

## 🙏 Acknowledgments

- **Tianxiaomo/pytorch-YOLOv4**: For the excellent PyTorch implementation of YOLOv4
- **Yale University**: For providing the Yale Face Dataset
- **COOP Program**: For the training opportunity and project guidance

## 📞 Contact

For questions or issues related to this project, please open an issue in the GitHub repository.

---

**Project Status**: 🚧 In Progress (5/7 phases complete)

**Last Updated**: 2026-03-17

**Target Completion**: 2026-03-18
