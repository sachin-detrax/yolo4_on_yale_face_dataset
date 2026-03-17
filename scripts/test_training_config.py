#!/usr/bin/env python3
"""
Unit tests for training configuration module.

Tests cover:
- Default configuration validation
- Parameter range validation (batch size, learning rate, epochs, image size, etc.)
- Tianxiaomo cfg.py format conversion
- K-Fold integration
- CLI interface and overrides
- Error handling for missing files
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, mock_open

import pytest

from configure_training import (
    TrainingConfig,
    load_training_config,
    validate_config,
    to_cfg_dict,
    parse_args,
)


# Fixtures
@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_anchors(temp_dir):
    """Create sample anchors.txt file."""
    anchors_path = Path(temp_dir) / "anchors.txt"
    anchors_path.write_text("0.05,0.10,0.08,0.12,0.10,0.20,0.12,0.18,0.15,0.25\n")
    return str(anchors_path)


@pytest.fixture
def sample_data_yaml(temp_dir):
    """Create sample data.yaml file."""
    data_yaml_path = Path(temp_dir) / "data.yaml"
    data_yaml_path.write_text("path: /data\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n- face\n")
    return str(data_yaml_path)


@pytest.fixture
def sample_kfold_splits(temp_dir):
    """Create sample K-Fold splits JSON file."""
    splits_path = Path(temp_dir) / "k_fold_splits.json"
    splits = {
        "fold_1": {
            "train": [0, 1, 2, 3],
            "val": [4, 5, 6, 7, 8, 9],
            "train_images": ["img01.png", "img02.png", "img03.png", "img04.png"],
            "val_images": ["img05.png", "img06.png", "img07.png", "img08.png", "img09.png", "img10.png"]
        },
        "fold_2": {
            "train": [4, 5, 6, 7, 8, 9],
            "val": [0, 1, 2, 3],
            "train_images": ["img05.png", "img06.png", "img07.png", "img08.png", "img09.png", "img10.png"],
            "val_images": ["img01.png", "img02.png", "img03.png", "img04.png"]
        }
    }
    splits_path.write_text(json.dumps(splits, indent=2))
    return str(splits_path)


@pytest.fixture
def sample_coco_weights(temp_dir):
    """Create sample COCO weights file."""
    weights_path = Path(temp_dir) / "yolov4.pth"
    weights_path.write_text("fake weights data")
    return str(weights_path)


@pytest.fixture
def default_config(sample_anchors, sample_data_yaml, sample_kfold_splits, sample_coco_weights):
    """Create default TrainingConfig with all required files."""
    return TrainingConfig(
        batch_size=8,
        learning_rate=0.0001,
        epochs=100,
        image_size=416,
        momentum=0.937,
        weight_decay=0.0005,
        optimizer="adam",
        pretrained_weights=sample_coco_weights,
        custom_anchors=sample_anchors,
        num_classes=1,
        data_yaml=sample_data_yaml,
        k_fold_splits=sample_kfold_splits,
        current_fold=0,
        checkpoint_dir="/content/drive/MyDrive/yolov4_training/checkpoints",
        log_dir="/content/drive/MyDrive/yolov4_training/logs"
    )


# Test 1: Default configuration
def test_default_config(sample_anchors, sample_data_yaml, sample_kfold_splits, sample_coco_weights):
    """Verify default parameters match transfer learning requirements."""
    config = TrainingConfig(
        pretrained_weights=sample_coco_weights,
        custom_anchors=sample_anchors,
        data_yaml=sample_data_yaml,
        k_fold_splits=sample_kfold_splits
    )

    assert config.batch_size == 8, "Default batch size should be 8"
    assert config.learning_rate == 0.0001, "Default learning rate should be 0.0001"
    assert config.epochs == 100, "Default epochs should be 100"
    assert config.image_size == 416, "Default image size should be 416"
    assert config.momentum == 0.937, "Default momentum should be 0.937"
    assert config.weight_decay == 0.0005, "Default weight decay should be 0.0005"
    assert config.optimizer == "adam", "Default optimizer should be 'adam'"
    assert config.num_classes == 1, "Number of classes should be 1 for face detection"


# Test 2-3: Batch size validation
def test_validate_batch_size_valid(default_config):
    """Test batch sizes 8, 12, 16 pass validation."""
    for batch_size in [8, 12, 16]:
        config = default_config
        config.batch_size = batch_size
        # Should not raise any error
        validate_config(config)


def test_validate_batch_size_invalid(default_config):
    """Test batch sizes 7, 17 raise ValueError."""
    for batch_size in [7, 17]:
        config = default_config
        config.batch_size = batch_size
        with pytest.raises(ValueError, match="batch_size must be between 8 and 16"):
            validate_config(config)


# Test 4-5: Learning rate validation
def test_validate_learning_rate_valid(default_config):
    """Test LR 0.0001, 0.0003, 0.0005 pass."""
    for lr in [0.0001, 0.0003, 0.0005]:
        config = default_config
        config.learning_rate = lr
        # Should not raise any error
        validate_config(config)


def test_validate_learning_rate_invalid(default_config):
    """Test LR 0.00005, 0.001 raise ValueError."""
    for lr in [0.00005, 0.001]:
        config = default_config
        config.learning_rate = lr
        with pytest.raises(ValueError, match="learning_rate must be between 0.0001 and 0.0005"):
            validate_config(config)


# Test 6-7: Epochs validation
def test_validate_epochs_valid(default_config):
    """Test epochs 50, 100, 200 pass."""
    for epochs in [50, 100, 200]:
        config = default_config
        config.epochs = epochs
        # Should not raise any error
        validate_config(config)


def test_validate_epochs_invalid(default_config):
    """Test epochs 49, 201 raise ValueError."""
    for epochs in [49, 201]:
        config = default_config
        config.epochs = epochs
        with pytest.raises(ValueError, match="epochs must be between 50 and 200"):
            validate_config(config)


# Test 8-9: Image size validation
def test_validate_image_size_valid(default_config):
    """Test sizes 320, 416, 608 pass."""
    for size in [320, 416, 608]:
        config = default_config
        config.image_size = size
        # Should not raise any error
        validate_config(config)


def test_validate_image_size_invalid(default_config):
    """Test sizes 319, 609 raise ValueError."""
    for size in [319, 609]:
        config = default_config
        config.image_size = size
        with pytest.raises(ValueError, match="image_size must be between 320 and 608"):
            validate_config(config)


# Test 10-11: Momentum validation
def test_validate_momentum_valid(default_config):
    """Test momentum 0.9, 0.937, 0.999 pass."""
    for momentum in [0.9, 0.937, 0.999]:
        config = default_config
        config.momentum = momentum
        # Should not raise any error
        validate_config(config)


def test_validate_momentum_invalid(default_config):
    """Test momentum 0.8, 1.0 raise ValueError."""
    for momentum in [0.8, 1.0]:
        config = default_config
        config.momentum = momentum
        with pytest.raises(ValueError, match="momentum must be between 0.9 and 0.999"):
            validate_config(config)


# Test 12-13: Weight decay validation
def test_validate_weight_decay_valid(default_config):
    """Test decay 0.0, 0.0005, 0.001 pass."""
    for decay in [0.0, 0.0005, 0.001]:
        config = default_config
        config.weight_decay = decay
        # Should not raise any error
        validate_config(config)


def test_validate_weight_decay_invalid(default_config):
    """Test decay -0.001, 0.002 raise ValueError."""
    for decay in [-0.001, 0.002]:
        config = default_config
        config.weight_decay = decay
        with pytest.raises(ValueError, match="weight_decay must be between 0.0 and 0.001"):
            validate_config(config)


# Test 14-15: Optimizer validation
def test_validate_optimizer_valid(default_config):
    """Test 'adam', 'sgd', 'rmsprop' pass."""
    for optimizer in ['adam', 'sgd', 'rmsprop']:
        config = default_config
        config.optimizer = optimizer
        # Should not raise any error
        validate_config(config)


def test_validate_optimizer_invalid(default_config):
    """Test 'nesterov', 'adamw' raise ValueError."""
    for optimizer in ['nesterov', 'adamw']:
        config = default_config
        config.optimizer = optimizer
        with pytest.raises(ValueError, match="optimizer must be one of"):
            validate_config(config)


# Test 16: to_cfg_dict conversion
def test_to_cfg_dict(default_config):
    """Verify conversion sets Cfg.batch, Cfg.learning_rate, Cfg.TRAIN_EPOCHS, etc."""
    cfg_dict = to_cfg_dict(default_config)

    assert cfg_dict['batch'] == 8, "Cfg.batch should be 8"
    assert cfg_dict['learning_rate'] == 0.0001, "Cfg.learning_rate should be 0.0001"
    assert cfg_dict['TRAIN_EPOCHS'] == 100, "Cfg.TRAIN_EPOCHS should be 100"
    assert cfg_dict['width'] == 416, "Cfg.width should be 416"
    assert cfg_dict['height'] == 416, "Cfg.height should be 416"
    assert cfg_dict['momentum'] == 0.937, "Cfg.momentum should be 0.937"
    assert cfg_dict['decay'] == 0.0005, "Cfg.decay should be 0.0005"
    assert cfg_dict['optimizer'] == 'adam', "Cfg.optimizer should be 'adam'"
    assert cfg_dict['classes'] == 1, "Cfg.classes should be 1"
    assert cfg_dict['iou_type'] == 'ciou', "Cfg.iou_type should be 'ciou'"
    assert 'checkpoints' in cfg_dict, "Cfg.checkpoints should be set"
    assert 'TRAIN_TENSORBOARD_DIR' in cfg_dict, "Cfg.TRAIN_TENSORBOARD_DIR should be set"


# Test 17: K-Fold integration
def test_kfold_integration(default_config, sample_kfold_splits):
    """Test loading splits from JSON, validating current_fold exists."""
    config = default_config
    config.current_fold = 0

    # Should not raise any error for valid fold
    validate_config(config)

    # Test invalid fold
    config.current_fold = 10
    with pytest.raises(ValueError, match="current_fold 10 is out of range"):
        validate_config(config)


# Test 18-19: CLI overrides
def test_cli_override():
    """Test --batch-size 16 overrides default 8, --learning-rate 0.0003 overrides default 0.0001."""
    with patch('sys.argv', ['configure_training.py', '--batch-size', '16', '--learning-rate', '0.0003']):
        args = parse_args()
        assert args.batch_size == 16, "CLI should override batch_size to 16"
        assert args.learning_rate == 0.0003, "CLI should override learning_rate to 0.0003"


def test_cli_validate_only():
    """Test --validate-only flag."""
    with patch('sys.argv', ['configure_training.py', '--validate-only']):
        args = parse_args()
        assert args.validate_only is True, "CLI should set validate_only to True"


# Test 20-23: Missing file handling
def test_missing_pretrained_weights(sample_anchors, sample_data_yaml, sample_kfold_splits):
    """Test warning (not error) when weights file missing."""
    with pytest.warns(UserWarning, match="Pretrained weights file not found"):
        config = TrainingConfig(
            pretrained_weights="/nonexistent/weights.pth",
            custom_anchors=sample_anchors,
            data_yaml=sample_data_yaml,
            k_fold_splits=sample_kfold_splits
        )


def test_missing_anchors(sample_data_yaml, sample_kfold_splits, sample_coco_weights):
    """Test ValueError when anchors file missing."""
    with pytest.raises(ValueError, match="Custom anchors file not found"):
        TrainingConfig(
            pretrained_weights=sample_coco_weights,
            custom_anchors="/nonexistent/anchors.txt",
            data_yaml=sample_data_yaml,
            k_fold_splits=sample_kfold_splits
        )


def test_missing_data_yaml(sample_anchors, sample_kfold_splits, sample_coco_weights):
    """Test ValueError when data.yaml missing."""
    with pytest.raises(ValueError, match="Data YAML file not found"):
        TrainingConfig(
            pretrained_weights=sample_coco_weights,
            custom_anchors=sample_anchors,
            data_yaml="/nonexistent/data.yaml",
            k_fold_splits=sample_kfold_splits
        )


def test_missing_kfold_splits(sample_anchors, sample_data_yaml, sample_coco_weights):
    """Test ValueError when k_fold_splits.json missing."""
    with pytest.raises(ValueError, match="K-Fold splits file not found"):
        TrainingConfig(
            pretrained_weights=sample_coco_weights,
            custom_anchors=sample_anchors,
            data_yaml=sample_data_yaml,
            k_fold_splits="/nonexistent/k_fold_splits.json"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
