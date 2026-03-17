
"""
Shared pytest fixtures for training tests.

This module provides reusable test utilities including dummy data, mock models,
test configurations, and temporary directories. Fixtures are auto-discovered
by pytest and can be imported by name in test functions.
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import tempfile
from dataclasses import dataclass


# ===== Configuration Dataclass =====
@dataclass
class TrainingConfig:
    """Mock TrainingConfig dataclass with default values."""
    batch_size: int = 8
    learning_rate: float = 0.0001
    epochs: int = 100
    image_size: int = 416
    momentum: float = 0.937
    weight_decay: float = 0.0005
    optimizer: str = "adam"
    pretrained_weights: str = ""
    custom_anchors: str = ""
    num_classes: int = 1
    data_yaml: str = ""
    k_fold_splits: str = ""
    current_fold: int = 0
    checkpoint_dir: str = "/tmp/checkpoints"
    log_dir: str = "/tmp/logs"
    checkpoint_frequency: int = 10
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.001


# ===== Model and Optimizer Fixtures =====


# ===== Model and Optimizer Fixtures =====

@pytest.fixture
def dummy_model():
    """Create a simple PyTorch model for testing."""
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10)
    )
    model.eval()
    return model


@pytest.fixture
def dummy_optimizer(dummy_model):
    """Create an optimizer for dummy_model."""
    return optim.Adam(dummy_model.parameters(), lr=0.001)


# ===== Configuration Fixtures =====

@pytest.fixture
def dummy_training_config():
    """Create a mock TrainingConfig with default values."""
    return TrainingConfig()


# ===== Training History Fixtures =====

@pytest.fixture
def dummy_training_history():
    """Create a mock training history dict."""
    return {
        "train_loss": [1.0, 0.8, 0.6],
        "val_map": [0.5, 0.6, 0.7],
        "gradient_norms": [
            {"min": 1e-4, "max": 1e-2, "mean": 1e-3},
            {"min": 1e-4, "max": 1e-2, "mean": 1e-3},
            {"min": 1e-4, "max": 1e-2, "mean": 1e-3}
        ]
    }


@pytest.fixture
def dummy_training_history_long():
    """Create a longer training history for checkpoint/early stopping tests."""
    return {
        "train_loss": [1.0 - i*0.03 for i in range(25)],
        "val_map": [0.4 + i*0.015 for i in range(25)],
        "gradient_norms": [
            {"min": 1e-4, "max": 1e-2, "mean": 1e-3}
            for _ in range(25)
        ]
    }


# ===== Dataset and DataLoader Fixtures =====

@pytest.fixture
def dummy_dataset():
    """Create a mock dataset returning dummy images and targets."""
    class DummyDataset(Dataset):
        def __init__(self, num_samples=10):
            self.num_samples = num_samples

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            image = torch.randn(3, 416, 416)
            target = torch.tensor([[0, 0.5, 0.5, 0.3, 0.4, 1.0]])
            return image, target

    return DummyDataset(num_samples=10)


@pytest.fixture
def dummy_dataloader(dummy_dataset):
    """Create a mock DataLoader from dummy_dataset."""
    return DataLoader(dummy_dataset, batch_size=4, shuffle=False)


# ===== Directory Fixtures =====

@pytest.fixture
def tmp_checkpoint_dir():
    """Create a temporary directory for checkpoint files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def tmp_log_dir():
    """Create a temporary directory for log files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# ===== K-Fold Splits Fixtures =====

@pytest.fixture
def sample_kfold_splits():
    """Create mock K-Fold splits JSON (5 folds)."""
    splits = {}
    num_samples = 100
    k = 5

    for fold in range(k):
        train_indices = [i for i in range(num_samples) if i % k != fold]
        val_indices = [i for i in range(num_samples) if i % k == fold]

        splits[f"fold_{fold}"] = {
            "train": train_indices,
            "val": val_indices,
            "num_train": len(train_indices),
            "num_val": len(val_indices)
        }

    return splits


# ===== Anchor and Data Configuration Fixtures =====

@pytest.fixture
def sample_anchors():
    """Create mock anchors.txt content (Yale dataset anchors)."""
    anchors = "12,16, 19,36, 40,28, 36,75, 76,55, 72,146, 142,110, 192,243, 459,401"
    return anchors


@pytest.fixture
def sample_data_yaml():
    """Create mock data.yaml content (Yale dataset config)."""
    return {
        "train": "data/train.txt",
        "val": "data/val.txt",
        "nc": 1,
        "names": ["face"]
    }


# ===== Loss Function Fixtures =====

@pytest.fixture
def mock_loss_function():
    """Create a mock loss function returning scalar loss."""
    def loss_fn(predictions, targets):
        return torch.tensor(0.5, requires_grad=True)
    return loss_fn


@pytest.fixture
def mock_ciou_loss_function():
    """Create a mock CIoU loss function for testing."""
    def loss_fn(predictions, targets):
        localization_loss = torch.tensor(0.3, requires_grad=True)
        objectness_loss = torch.tensor(0.15, requires_grad=True)
        classification_loss = torch.tensor(0.05, requires_grad=True)

        total_loss = localization_loss + objectness_loss + classification_loss

        return {
            "total": total_loss,
            "localization": localization_loss,
            "objectness": objectness_loss,
            "classification": classification_loss
        }
    return loss_fn


# ===== Augmentation Fixtures =====

@pytest.fixture
def sample_augmentation_config():
    """Create mock data augmentation configuration."""
    return {
        "horizontal_flip": {
            "p": 0.5
        },
        "random_rotation": {
            "degrees": 10
        },
        "color_jitter": {
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2,
            "hue": 0.0
        }
    }


# ===== Mock Model State Fixtures =====

@pytest.fixture
def mock_model_state():
    """Create mock model state dict for checkpoint testing."""
    return {
        "conv1.weight": torch.randn(16, 3, 3, 3),
        "conv1.bias": torch.randn(16),
        "fc1.weight": torch.randn(10, 16),
        "fc1.bias": torch.randn(10)
    }


@pytest.fixture
def mock_optimizer_state():
    """Create mock optimizer state dict for checkpoint testing."""
    return {
        "state": {
            0: {
                "step": 10,
                "exp_avg": torch.randn(16, 3, 3, 3),
                "exp_avg_sq": torch.randn(16, 3, 3, 3)
            }
        },
        "param_groups": [
            {
                "lr": 0.001,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0.0
            }
        ]
    }


# ===== Evaluation Metrics Fixtures =====

@pytest.fixture
def sample_predictions():
    """Create mock detection predictions for evaluation testing.

    Returns list of dicts with bbox, confidence, and class_id.
    10 predictions with varying confidences (0.3 to 0.95).
    All for single class (face, class_id=0).

    Example:
        [
            {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
            {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},
            ...
        ]
    """
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},
        {"bbox": [150, 300, 250, 400], "confidence": 0.90, "class_id": 0},
        {"bbox": [350, 350, 450, 450], "confidence": 0.75, "class_id": 0},
        {"bbox": [50, 50, 150, 150], "confidence": 0.80, "class_id": 0},
        {"bbox": [400, 50, 500, 150], "confidence": 0.70, "class_id": 0},
        {"bbox": [100, 400, 200, 500], "confidence": 0.65, "class_id": 0},
        {"bbox": [300, 450, 400, 550], "confidence": 0.55, "class_id": 0},
        {"bbox": [200, 200, 300, 300], "confidence": 0.45, "class_id": 0},
        {"bbox": [400, 400, 500, 500], "confidence": 0.35, "class_id": 0}
    ]
    return predictions


@pytest.fixture
def sample_ground_truth():
    """Create mock ground truth annotations for evaluation testing.

    Returns list of dicts with bbox and class_id.
    8 ground truth boxes.
    All for single class (face, class_id=0).

    Example:
        [
            {"bbox": [100, 100, 200, 200], "class_id": 0},
            {"bbox": [300, 150, 400, 250], "class_id": 0},
            ...
        ]
    """
    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
        {"bbox": [350, 350, 450, 450], "class_id": 0},
        {"bbox": [50, 50, 150, 150], "class_id": 0},
        {"bbox": [400, 50, 500, 150], "class_id": 0},
        {"bbox": [100, 400, 200, 500], "class_id": 0},
        {"bbox": [300, 450, 400, 550], "class_id": 0}
    ]
    return ground_truth


@pytest.fixture
def sample_detections_coco():
    """Create mock COCO-format detections for integration testing.

    Returns dict with "images", "annotations", "predictions" in COCO format.
    Compatible with pycocotools.COCOeval.

    Structure:
        {
            "images": [{"id": 1, "width": 416, "height": 416, "file_name": "img1.jpg"}, ...],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [x, y, w, h], "area": w*h}, ...],
            "predictions": [{"image_id": 1, "category_id": 1, "bbox": [x, y, w, h], "score": 0.95}, ...]
        }
    """
    coco_format = {
        "images": [
            {"id": 1, "width": 416, "height": 416, "file_name": "img1.jpg"},
            {"id": 2, "width": 416, "height": 416, "file_name": "img2.jpg"},
            {"id": 3, "width": 416, "height": 416, "file_name": "img3.jpg"}
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 100, 100], "area": 10000, "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 1, "bbox": [300, 150, 100, 100], "area": 10000, "iscrowd": 0},
            {"id": 3, "image_id": 3, "category_id": 1, "bbox": [150, 300, 100, 100], "area": 10000, "iscrowd": 0}
        ],
        "predictions": [
            {"image_id": 1, "category_id": 1, "bbox": [100, 100, 100, 100], "score": 0.95},
            {"image_id": 2, "category_id": 1, "bbox": [300, 150, 100, 100], "score": 0.85},
            {"image_id": 3, "category_id": 1, "bbox": [150, 300, 100, 100], "score": 0.90}
        ],
        "categories": [{"id": 1, "name": "face"}]
    }
    return coco_format


@pytest.fixture
def sample_kfold_metrics():
    """Create mock K-Fold metric results for aggregation testing.

    Returns dict with 5 folds, each containing precision, recall, f1, map_50, auc.

    Structure:
        {
            "fold_0": {"precision": 0.85, "recall": 0.82, "f1": 0.83, "map_50": 0.78, "auc": 0.92},
            "fold_1": {"precision": 0.87, "recall": 0.80, "f1": 0.83, "map_50": 0.80, "auc": 0.93},
            ...
        }
    """
    kfold_results = {
        "fold_0": {"precision": 0.85, "recall": 0.82, "f1": 0.83, "map_50": 0.78, "auc": 0.92},
        "fold_1": {"precision": 0.87, "recall": 0.80, "f1": 0.83, "map_50": 0.80, "auc": 0.93},
        "fold_2": {"precision": 0.83, "recall": 0.85, "f1": 0.84, "map_50": 0.76, "auc": 0.91},
        "fold_3": {"precision": 0.86, "recall": 0.83, "f1": 0.84, "map_50": 0.79, "auc": 0.92},
        "fold_4": {"precision": 0.84, "recall": 0.84, "f1": 0.84, "map_50": 0.77, "auc": 0.90}
    }
    return kfold_results


@pytest.fixture
def sample_confidence_scores():
    """Create mock confidence scores for ROC/AUC testing.

    Returns list of floats representing detection confidence scores.
    Corresponds to binary labels: [1, 1, 1, 1, 0, 0, 0, 0]

    High scores (0.9-0.6) -> positive class (face detected)
    Low scores (0.4-0.1) -> negative class (no face detected)

    Structure:
        [0.9, 0.85, 0.75, 0.6, 0.4, 0.25, 0.15, 0.1]
    """
    confidence_scores = [0.9, 0.85, 0.75, 0.6, 0.4, 0.25, 0.15, 0.1]
    binary_labels = [1, 1, 1, 1, 0, 0, 0, 0]
    return confidence_scores, binary_labels


@pytest.fixture
def sample_bounding_boxes():
    """Create mock bounding boxes for IoU testing.

    Returns dict with "box_a" and "box_b" and expected IoU values.

    Box format: [x1, y1, x2, y2] (top-left, bottom-right)

    Structure:
        {
            "box_a": [100, 100, 200, 200],
            "box_b": [150, 150, 250, 250],
            "expected_iou": 0.142857  # 1/7 overlap
        }
    """
    # Box A: 100,100 to 200,200 (100x100 square)
    # Box B: 150,150 to 250,250 (100x100 square)
    # Intersection: 150,150 to 200,200 (50x50 square) -> 2500 pixels
    # Union: 10000 + 10000 - 2500 = 17500 pixels
    # IoU: 2500 / 17500 = 0.142857 (1/7)
    boxes = {
        "box_a": [100, 100, 200, 200],
        "box_b": [150, 150, 250, 250],
        "expected_iou": 0.142857
    }
    return boxes


# ===== Phase 5: Inference & Visualization Fixtures =====

import numpy as np
import cv2
import os


@pytest.fixture
def sample_training_history():
    """Create synthetic training history matching train_model() output format.

    Returns dict with 20 epochs of data:
    - train_loss: Decreasing from ~2.5 to ~0.3 (simulates convergence)
    - val_map: Increasing from ~0.1 to ~0.75 (simulates improving mAP)
    - gradient_norms: List of 20 dicts with min, max, mean gradient stats
    """
    num_epochs = 20
    train_loss = [2.5 * (0.88 ** epoch) + 0.05 * np.random.rand()
                  for epoch in range(num_epochs)]
    val_map = [0.1 + 0.65 * (1 - np.exp(-0.15 * epoch)) + 0.02 * np.random.rand()
               for epoch in range(num_epochs)]
    gradient_norms = [
        {
            "min": float(1e-5 + 1e-5 * np.random.rand()),
            "max": float(5.0 + 2.0 * np.random.rand()),
            "mean": float(0.5 + 0.3 * np.random.rand()),
        }
        for _ in range(num_epochs)
    ]
    return {
        "train_loss": train_loss,
        "val_map": val_map,
        "gradient_norms": gradient_norms,
    }


@pytest.fixture
def sample_detections():
    """Create sample detection dicts for inference/NMS testing.

    Returns list of 5 detections with a mix of high-confidence (0.9+)
    and low-confidence (0.3-0.5) detections, including overlapping boxes
    to test NMS behavior.

    Format: [{"bbox": [x1, y1, x2, y2], "confidence": float, "class_id": 0}, ...]
    """
    return [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [110, 105, 210, 205], "confidence": 0.40, "class_id": 0},
        {"bbox": [300, 300, 400, 400], "confidence": 0.92, "class_id": 0},
        {"bbox": [50, 50, 120, 120], "confidence": 0.35, "class_id": 0},
        {"bbox": [250, 100, 350, 200], "confidence": 0.88, "class_id": 0},
    ]


@pytest.fixture
def sample_ground_truth_phase5():
    """Create sample ground truth dicts for Phase 5 inference testing.

    Returns list of 3 ground truth boxes: some match detections (TP),
    some unmatched (FN) to test false positive / false negative scenarios.

    Format: [{"bbox": [x1, y1, x2, y2], "class_id": 0}, ...]
    """
    return [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 300, 400, 400], "class_id": 0},
        {"bbox": [200, 250, 300, 350], "class_id": 0},
    ]


@pytest.fixture
def sample_image_path():
    """Create a temporary 416x416 3-channel image saved as PNG.

    Yields the file path and cleans up after test completion.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        image = np.random.randint(0, 256, (416, 416, 3), dtype=np.uint8)
        image_path = os.path.join(tmpdir, "test_image.png")
        cv2.imwrite(image_path, image)
        yield image_path


@pytest.fixture
def output_dir():
    """Create a temporary directory for visualization output files.

    Yields the directory path and cleans up after test completion.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir
