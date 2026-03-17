#!/usr/bin/env python3
"""
Training configuration script for YOLOv4 face detection on Yale dataset.

This module provides:
- TrainingConfig dataclass with transfer learning optimized hyperparameters
- Parameter validation for small dataset training
- Conversion to Tianxiaomo/pytorch-YOLOv4 cfg.py EasyDict format
- K-Fold cross-validation integration
- CLI interface for parameter overrides

Key hyperparameters for transfer learning from COCO weights:
- batch_size: 8-16 (small for Colab GPU memory)
- learning_rate: 0.0001-0.0005 (10x lower than COCO's 0.00261)
- epochs: 50-200 (prevent overfitting on 165 images)
- image_size: 320-608 (balance accuracy with speed)
- optimizer: 'adam' (better convergence for transfer learning)
- iou_type: 'ciou' (Complete IoU for better localization)
"""

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, Optional

from easydict import EasyDict


@dataclass
class TrainingConfig:
    """
    Training configuration for YOLOv4 face detection on Yale dataset.

    Hyperparameters optimized for transfer learning from COCO pre-trained weights
    on small dataset (~165 images). All parameters have validated ranges.

    Attributes:
        batch_size: Batch size for training (8-16 for Colab GPU memory)
        learning_rate: Learning rate for transfer learning (0.0001-0.0005)
        epochs: Number of training epochs (50-200 to prevent overfitting)
        image_size: Input image resolution (320-608 pixels)
        momentum: SGD momentum for transfer learning (0.9-0.999)
        weight_decay: L2 regularization strength (0.0-0.001)
        optimizer: Optimizer choice ('adam', 'sgd', 'rmsprop')
        pretrained_weights: Path to COCO pre-trained weights file
        custom_anchors: Path to custom anchor boxes file
        num_classes: Number of classes (1 for single-class face detection)
        data_yaml: Path to data.yaml configuration
        k_fold_splits: Path to K-Fold splits JSON file
        current_fold: Current fold number for K-Fold cross-validation
        checkpoint_dir: Google Drive checkpoint directory path
        log_dir: Google Drive log directory path
        save_interval: Save checkpoint every N epochs (default: 10)
        early_stopping_patience: Patience for early stopping (default: 10)
        early_stopping_min_delta: Minimum improvement for early stopping (default: 0.001)
    """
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
    checkpoint_dir: str = "/content/drive/MyDrive/yolov4_training/checkpoints"
    log_dir: str = "/content/drive/MyDrive/yolov4_training/logs"
    save_interval: int = 10
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.001

    def __post_init__(self):
        """Validate configuration after initialization."""
        validate_config(self)


def validate_config(config: TrainingConfig) -> None:
    """
    Validate all training configuration parameters.

    Ensures all hyperparameters are within acceptable ranges for transfer
    learning on small Yale dataset. Raises ValueError for invalid parameters.

    Args:
        config: TrainingConfig instance to validate

    Raises:
        ValueError: If any parameter is outside valid range
        UserWarning: If optional file (pretrained_weights) not found
    """
    # Validate batch_size
    if not 8 <= config.batch_size <= 16:
        raise ValueError(
            f"batch_size must be between 8 and 16, got {config.batch_size}"
        )

    # Validate learning_rate
    if not 0.0001 <= config.learning_rate <= 0.0005:
        raise ValueError(
            f"learning_rate must be between 0.0001 and 0.0005, got {config.learning_rate}"
        )

    # Validate epochs
    if not 50 <= config.epochs <= 200:
        raise ValueError(
            f"epochs must be between 50 and 200, got {config.epochs}"
        )

    # Validate image_size
    if not 320 <= config.image_size <= 608:
        raise ValueError(
            f"image_size must be between 320 and 608, got {config.image_size}"
        )

    # Validate momentum
    if not 0.9 <= config.momentum <= 0.999:
        raise ValueError(
            f"momentum must be between 0.9 and 0.999, got {config.momentum}"
        )

    # Validate weight_decay
    if not 0.0 <= config.weight_decay <= 0.001:
        raise ValueError(
            f"weight_decay must be between 0.0 and 0.001, got {config.weight_decay}"
        )

    # Validate optimizer
    valid_optimizers = ['adam', 'sgd', 'rmsprop']
    if config.optimizer not in valid_optimizers:
        raise ValueError(
            f"optimizer must be one of {valid_optimizers}, got '{config.optimizer}'"
        )

    # Validate file paths
    _validate_file_path(config.pretrained_weights, "Pretrained weights", required=False)
    _validate_file_path(config.custom_anchors, "Custom anchors", required=True)
    _validate_file_path(config.data_yaml, "Data YAML", required=True)
    _validate_file_path(config.k_fold_splits, "K-Fold splits", required=True)

    # Validate directory paths
    _validate_dir_path(config.checkpoint_dir, "Checkpoint directory")
    _validate_dir_path(config.log_dir, "Log directory")

    # Validate current_fold against K-Fold splits
    _validate_current_fold(config)


def _validate_file_path(file_path: str, name: str, required: bool = True) -> None:
    """
    Validate file path exists.

    Args:
        file_path: Path to validate
        name: Descriptive name for error messages
        required: If True, raise ValueError on missing file; otherwise warn

    Raises:
        ValueError: If required file not found
        UserWarning: If optional file not found
    """
    if file_path and not Path(file_path).exists():
        if required:
            raise ValueError(f"{name} file not found: {file_path}")
        else:
            warnings.warn(
                f"{name} file not found: {file_path}. Training from scratch.",
                UserWarning
            )


def _validate_dir_path(dir_path: str, name: str) -> None:
    """
    Validate directory path exists or can be created.

    Args:
        dir_path: Directory path to validate
        name: Descriptive name for error messages

    Raises:
        ValueError: If directory path is invalid
    """
    if not dir_path:
        raise ValueError(f"{name} path cannot be empty")

    # Try to create directory if it doesn't exist
    Path(dir_path).mkdir(parents=True, exist_ok=True)


def _validate_current_fold(config: TrainingConfig) -> None:
    """
    Validate current_fold is within range of loaded K-Fold splits.

    Args:
        config: TrainingConfig instance

    Raises:
        ValueError: If current_fold is invalid or out of range
    """
    if not config.k_fold_splits:
        # Skip validation if no K-Fold splits loaded
        return

    try:
        with open(config.k_fold_splits, 'r') as f:
            splits = json.load(f)

        fold_names = [k for k in splits.keys() if k.startswith('fold_')]
        if not fold_names:
            raise ValueError(f"No 'fold_*' keys found in K-Fold splits file")

        num_folds = len(fold_names)
        if config.current_fold < 0 or config.current_fold >= num_folds:
            raise ValueError(
                f"current_fold {config.current_fold} is out of range. "
                f"Must be 0-{num_folds-1} for {num_folds} folds."
            )
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in K-Fold splits file: {e}")


def to_cfg_dict(config: TrainingConfig) -> EasyDict:
    """
    Convert TrainingConfig to Tianxiaomo/pytorch-YOLOv4 cfg.py EasyDict format.

    Maps training parameters to Cfg fields compatible with the framework.
    Sets loss type, checkpoint paths, and optimizer configuration.

    Args:
        config: TrainingConfig instance

    Returns:
        EasyDict with Tianxiaomo cfg.py compatible structure
    """
    cfg = EasyDict()

    # Basic training parameters
    cfg.batch = config.batch_size
    cfg.subdivisions = 16  # Default subdivision for gradient accumulation
    cfg.width = config.image_size
    cfg.height = config.image_size
    cfg.channels = 3

    # Optimizer parameters
    cfg.momentum = config.momentum
    cfg.decay = config.weight_decay
    cfg.learning_rate = config.learning_rate

    # Learning rate schedule
    cfg.burn_in = 1000
    cfg.max_batches = config.epochs * 100  # Approximate iterations per epoch
    cfg.steps = [int(config.epochs * 0.7 * 100), int(config.epochs * 0.9 * 100)]
    cfg.policy = cfg.steps
    cfg.scales = [0.1, 0.1]

    # Training configuration
    cfg.TRAIN_EPOCHS = config.epochs
    cfg.optimizer = config.optimizer.lower()
    cfg.TRAIN_OPTIMIZER = config.optimizer.lower()
    cfg.classes = config.num_classes

    # Augmentation parameters (conservative for small dataset)
    cfg.angle = 0  # No rotation for face detection
    cfg.saturation = 1.5
    cfg.exposure = 1.5
    cfg.hue = 0.1
    cfg.mosaic = 1  # Enable mosaic augmentation

    # Loss function
    cfg.iou_type = 'ciou'  # Complete IoU for better localization

    # Paths
    cfg.checkpoints = config.checkpoint_dir
    cfg.TRAIN_TENSORBOARD_DIR = config.log_dir
    cfg.keep_checkpoint_max = 10  # Keep last 10 checkpoints

    # Optional: Pretrained weights
    if config.pretrained_weights:
        cfg.pretrained_weights = config.pretrained_weights

    # Optional: Custom anchors
    if config.custom_anchors:
        cfg.anchors = config.custom_anchors

    # Data configuration
    if config.data_yaml:
        cfg.data = config.data_yaml

    return cfg


def load_training_config(config_path: Optional[str] = None) -> TrainingConfig:
    """
    Load training configuration from file or return default.

    Supports JSON and YAML config files. If config_path is None,
    returns default TrainingConfig instance.

    Args:
        config_path: Path to configuration file (JSON/YAML)

    Returns:
        TrainingConfig instance

    Raises:
        ValueError: If config file is invalid
    """
    if config_path is None:
        return TrainingConfig()

    config_file = Path(config_path)

    if not config_file.exists():
        raise ValueError(f"Configuration file not found: {config_path}")

    if config_file.suffix == '.json':
        with open(config_file, 'r') as f:
            config_dict = json.load(f)
    elif config_file.suffix in ['.yaml', '.yml']:
        try:
            import yaml
            with open(config_file, 'r') as f:
                config_dict = yaml.safe_load(f)
        except ImportError:
            raise ValueError("PyYAML is required for YAML config files. Install with: pip install pyyaml")
    else:
        raise ValueError(f"Unsupported config file format: {config_file.suffix}")

    # Create TrainingConfig from dict
    try:
        return TrainingConfig(**config_dict)
    except TypeError as e:
        raise ValueError(f"Invalid configuration parameters: {e}")


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for training configuration.

    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="Configure YOLOv4 training hyperparameters for face detection on Yale dataset."
    )

    parser.add_argument(
        '--config',
        type=str,
        help='Path to configuration file (JSON/YAML)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        help=f'Batch size for training (8-16, default: 8)'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        help=f'Learning rate for transfer learning (0.0001-0.0005, default: 0.0001)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        help=f'Number of training epochs (50-200, default: 100)'
    )
    parser.add_argument(
        '--image-size',
        type=int,
        help=f'Input image resolution (320-608, default: 416)'
    )
    parser.add_argument(
        '--optimizer',
        type=str,
        choices=['adam', 'sgd', 'rmsprop'],
        help=f'Optimizer choice (default: adam)'
    )
    parser.add_argument(
        '--fold',
        type=int,
        help=f'K-Fold split number (0-4 for K=5, 0-9 for K=10, default: 0)'
    )
    parser.add_argument(
        '--pretrained-weights',
        type=str,
        help='Path to COCO pre-trained weights file'
    )
    parser.add_argument(
        '--custom-anchors',
        type=str,
        help='Path to custom anchor boxes file'
    )
    parser.add_argument(
        '--data-yaml',
        type=str,
        help='Path to data.yaml configuration'
    )
    parser.add_argument(
        '--kfold-splits',
        type=str,
        help='Path to K-Fold splits JSON file'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        help=f'Google Drive checkpoint directory (default: /content/drive/MyDrive/yolov4_training/checkpoints)'
    )
    parser.add_argument(
        '--log-dir',
        type=str,
        help=f'Google Drive log directory (default: /content/drive/MyDrive/yolov4_training/logs)'
    )
    parser.add_argument(
        '--save-interval',
        type=int,
        help=f'Save checkpoint every N epochs (default: 10)'
    )
    parser.add_argument(
        '--early-stopping-patience',
        type=int,
        help=f'Early stopping patience in epochs (default: 10)'
    )
    parser.add_argument(
        '--early-stopping-min-delta',
        type=float,
        help=f'Early stopping minimum improvement (default: 0.001)'
    )
    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='Validate configuration without returning cfg dict'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Path to save converted cfg dict (JSON)'
    )

    return parser.parse_args()


def main():
    """
    Main entry point for training configuration CLI.

    Loads configuration from file or defaults, applies CLI overrides,
    validates configuration, and optionally exports to Tianxiaomo format.
    """
    args = parse_args()

    # Load configuration
    try:
        config = load_training_config(args.config)
    except ValueError as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        sys.exit(1)

    # Apply CLI overrides
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.image_size is not None:
        config.image_size = args.image_size
    if args.optimizer is not None:
        config.optimizer = args.optimizer
    if args.fold is not None:
        config.current_fold = args.fold
    if args.pretrained_weights is not None:
        config.pretrained_weights = args.pretrained_weights
    if args.custom_anchors is not None:
        config.custom_anchors = args.custom_anchors
    if args.data_yaml is not None:
        config.data_yaml = args.data_yaml
    if args.kfold_splits is not None:
        config.k_fold_splits = args.kfold_splits
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir
    if args.log_dir is not None:
        config.log_dir = args.log_dir
    if args.save_interval is not None:
        config.save_interval = args.save_interval
    if args.early_stopping_patience is not None:
        config.early_stopping_patience = args.early_stopping_patience
    if args.early_stopping_min_delta is not None:
        config.early_stopping_min_delta = args.early_stopping_min_delta

    # Validate configuration
    try:
        validate_config(config)
    except ValueError as e:
        print(f"Configuration validation failed: {e}", file=sys.stderr)
        sys.exit(1)

    print("Configuration validated successfully")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Epochs: {config.epochs}")
    print(f"  Image size: {config.image_size}")
    print(f"  Optimizer: {config.optimizer}")
    print(f"  Current fold: {config.current_fold}")

    # Export to Tianxiaomo format if requested
    if args.output:
        cfg_dict = to_cfg_dict(config)
        with open(args.output, 'w') as f:
            json.dump(dict(cfg_dict), f, indent=2)
        print(f"\nConfiguration exported to: {args.output}")
    elif not args.validate_only:
        cfg_dict = to_cfg_dict(config)
        print("\nTianxiaomo cfg.py format:")
        print(json.dumps(dict(cfg_dict), indent=2))


if __name__ == "__main__":
    main()
