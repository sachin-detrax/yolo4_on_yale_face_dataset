#!/usr/bin/env python3
"""
Training loop implementation for YOLOv4 face detection on Yale dataset.

This module provides:
- GradientMonitor: Track and detect exploding/vanishing gradients
- configure_augmentation: Set Tianxiaomo augmentation parameters
- train_model: Main training loop with validation
- validate_model: Validation loop without gradient updates
- compute_validation_map: Compute mAP@0.5 on validation set
- create_dataloaders: Create train/val dataloaders with K-Fold splits

Key features:
- CIoU loss from Tianxiaomo RegionLoss (localization + objectness + classification)
- Data augmentation: flip p=0.5, rotation -10° to +10°, color jitter
- Gradient monitoring with clipping for exploding gradients
- Validation mAP@0.5 computation
- K-Fold cross-validation support
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add Tianxiaomo framework to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'pytorch-YOLOv4'))

from models import Yolov4
from dataset import Yolo_dataset
from tool.region_loss import RegionLoss

# Import training configuration
from scripts.configure_training import TrainingConfig, to_cfg_dict


# ===== CheckpointManager Class =====

class CheckpointManager:
    """
    Manage model checkpoints with periodic saves and best model tracking.

    Features:
    - Save checkpoints every N epochs (configurable)
    - Save best model when validation mAP improves
    - Keep only most recent N checkpoints (default=10)
    - Include model state, optimizer state, epoch, val_map, training history
    - Load checkpoint to resume training
    - Prune old checkpoints to save storage space

    Attributes:
        checkpoint_dir: Directory to save checkpoints
        keep_best_only: If True, only keep best model (no periodic saves)
        max_checkpoints: Maximum number of checkpoints to keep
        best_val_map: Best validation mAP seen so far
    """

    def __init__(
        self,
        checkpoint_dir: str,
        keep_best_only: bool = False,
        max_checkpoints: int = 10
    ):
        """
        Initialize CheckpointManager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            keep_best_only: If True, only save best_model.pth
            max_checkpoints: Maximum number of periodic checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_best_only = keep_best_only
        self.max_checkpoints = max_checkpoints
        self.best_val_map = -1.0

        # Create checkpoint directory if it doesn't exist
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        val_map: float,
        training_history: Dict,
        is_best: bool = False
    ) -> None:
        """
        Save model checkpoint.

        Args:
            model: PyTorch model to save
            optimizer: Optimizer to save
            epoch: Current epoch number
            val_map: Validation mAP at this epoch
            training_history: Complete training history dict
            is_best: Whether this is the best model so far
        """
        # Update best_val_map if this is the best model
        if is_best:
            self.best_val_map = val_map

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_map': val_map,
            'training_history': training_history,
            'best_val_map': self.best_val_map
        }

        # Save periodic checkpoint
        if not self.keep_best_only:
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
            try:
                torch.save(checkpoint, checkpoint_path)
            except Exception as e:
                print(f'Warning: Failed to save checkpoint: {e}')

        # Save best model if marked as best
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            try:
                torch.save(checkpoint, best_path)
            except Exception as e:
                print(f'Warning: Failed to save best model: {e}')

        # Prune old checkpoints if needed
        if not self.keep_best_only:
            self._prune_checkpoints()

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer
    ) -> Tuple[int, float, Dict]:
        """
        Load checkpoint and restore model, optimizer, and training history.

        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load weights into
            optimizer: Optimizer to load state into

        Returns:
            Tuple of (epoch, val_map, training_history)
        """
        checkpoint = torch.load(checkpoint_path)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        epoch = checkpoint['epoch']
        val_map = checkpoint['val_map']
        training_history = checkpoint['training_history']
        self.best_val_map = checkpoint.get('best_val_map', -1.0)

        return epoch, val_map, training_history

    def _prune_checkpoints(self) -> None:
        """Keep only most recent max_checkpoints periodic checkpoints."""
        checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pth'))

        if len(checkpoints) > self.max_checkpoints:
            # Remove oldest checkpoints
            for checkpoint in checkpoints[:-self.max_checkpoints]:
                try:
                    checkpoint.unlink()
                except Exception as e:
                    print(f'Warning: Failed to delete old checkpoint: {e}')


# ===== EarlyStopping Class =====

class EarlyStopping:
    """
    Early stopping to prevent overfitting by monitoring validation mAP.

    Stops training when validation mAP doesn't improve for patience epochs.

    Attributes:
        patience: Number of epochs to wait for improvement
        min_delta: Minimum change to qualify as improvement
        verbose: Whether to print messages
        counter: Epochs since last improvement
        best_score: Best validation mAP seen so far
        early_stop: Whether to stop training
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.001, verbose: bool = True):
        """
        Initialize EarlyStopping.

        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            verbose: Whether to print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_map: float, model: nn.Module) -> bool:
        """
        Check if training should stop based on validation mAP.

        Args:
            val_map: Current validation mAP
            model: Model (not used but kept for API compatibility)

        Returns:
            True if training should stop, False otherwise
        """
        score = val_map

        if self.best_score is None:
            # First epoch: set baseline
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # Improvement detected
            self.best_score = score
            self.counter = 0

        return self.early_stop


# ===== GradientMonitor Class =====

class GradientMonitor:
    """
    Track and detect exploding/vanishing gradients during training.

    Monitors gradient norms across all model parameters and detects:
    - Exploding gradients (norm > 1000)
    - Vanishing gradients (norm < 1e-7)

    Attributes:
        gradient_norms: List of gradient norms tracked this epoch
        exploding_threshold: Threshold for detecting exploding gradients
        vanishing_threshold: Threshold for detecting vanishing gradients
    """

    def __init__(self, exploding_threshold: float = 1000.0, vanishing_threshold: float = 1e-7):
        """
        Initialize gradient monitor.

        Args:
            exploding_threshold: Threshold for exploding gradients (default: 1000)
            vanishing_threshold: Threshold for vanishing gradients (default: 1e-7)
        """
        self.gradient_norms: List[float] = []
        self.exploding_threshold = exploding_threshold
        self.vanishing_threshold = vanishing_threshold

    def track_gradients(self, model: nn.Module) -> None:
        """
        Compute and store gradient norms for all model parameters.

        Args:
            model: PyTorch model to track gradients for
        """
        self.gradient_norms = []

        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = torch.norm(param.grad).item()
                self.gradient_norms.append(grad_norm)

    def get_statistics(self) -> Dict[str, float]:
        """
        Compute min/max/mean gradient statistics.

        Returns:
            Dictionary with 'min', 'max', 'mean' gradient norms
        """
        if not self.gradient_norms:
            return {'min': 0.0, 'max': 0.0, 'mean': 0.0}

        return {
            'min': min(self.gradient_norms),
            'max': max(self.gradient_norms),
            'mean': np.mean(self.gradient_norms)
        }

    def has_exploding_gradients(self) -> bool:
        """
        Check if any gradients exceed exploding threshold.

        Returns:
            True if exploding gradients detected
        """
        return any(norm > self.exploding_threshold for norm in self.gradient_norms)

    def has_vanishing_gradients(self) -> bool:
        """
        Check if any gradients are below vanishing threshold.

        Returns:
            True if vanishing gradients detected
        """
        return any(norm < self.vanishing_threshold for norm in self.gradient_norms)

    def reset(self) -> None:
        """Clear tracked gradient history."""
        self.gradient_norms = []


# ===== Augmentation Configuration =====

def configure_augmentation(cfg) -> None:
    """
    Configure Tianxiaomo augmentation parameters for face detection.

    Sets augmentation parameters optimized for face detection on Yale dataset:
    - flip=1: Enable horizontal flip (p=0.5 via dataset random choice)
    - angle=10: Rotation range -10° to +10° (small rotations for faces)
    - saturation=1.5: Color jitter saturation ±50%
    - exposure=1.5: Color jitter brightness ±50%
    - hue=0.1: Color jitter hue ±0.1
    - blur=0: Disable blur (preserve facial features)
    - gaussian=0: Disable gaussian noise (preserve facial features)
    - mosaic=0: Disable mosaic (single face per image)
    - jitter=0.2: Small jitter for slight scaling

    Rationale:
    - Flip p=0.5: Faces are symmetric, horizontal flip is effective
    - Rotation -10° to +10°: Small rotation tolerance for faces
    - Color jitter: Robust to lighting variations in Yale dataset
    - No mosaic/mixup: Yale dataset has single face per image
    - No blur/gaussian noise: Preserve facial features

    Args:
        cfg: Tianxiaomo cfg.py EasyDict object
    """
    cfg.flip = 1  # Enable horizontal flip (p=0.5 via dataset)
    cfg.angle = 10  # Rotation range -10° to +10°
    cfg.saturation = 1.5  # Color jitter saturation ±50%
    cfg.exposure = 1.5  # Color jitter brightness ±50%
    cfg.hue = 0.1  # Color jitter hue ±0.1
    cfg.blur = 0  # Disable blur (preserve facial features)
    cfg.gaussian = 0  # Disable gaussian noise (preserve facial features)
    cfg.mosaic = 0  # Disable mosaic (single face per image)
    cfg.jitter = 0.2  # Small jitter for slight scaling
    cfg.mixup = 0  # Disable mixup


# ===== Training Loop =====

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    device: torch.device,
    save_interval: int = 10,
    resume_from: Optional[str] = None,
    early_stopping_patience: int = 10,
    early_stopping_min_delta: float = 0.001
) -> Dict[str, List]:
    """
    Main training loop with validation, gradient monitoring, checkpointing, and early stopping.

    Args:
        model: YOLOv4 model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function (RegionLoss for CIoU)
        optimizer: Optimizer (Adam/SGD/RMSprop)
        config: TrainingConfig with hyperparameters
        device: Device to train on (cuda/cpu)
        save_interval: Save checkpoint every N epochs
        resume_from: Path to checkpoint to resume from
        early_stopping_patience: Patience for early stopping
        early_stopping_min_delta: Minimum improvement for early stopping

    Returns:
        training_history: Dict with train_loss, val_map, gradient_norms per epoch
    """
    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=config.checkpoint_dir,
        keep_best_only=False,
        max_checkpoints=10
    )

    # Initialize early stopping
    early_stopping = EarlyStopping(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
        verbose=True
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    if resume_from:
        start_epoch, _, training_history = checkpoint_manager.load_checkpoint(
            resume_from, model, optimizer
        )
        print(f'Resumed training from epoch {start_epoch}')
    else:
        training_history = {
            'train_loss': [],
            'val_map': [],
            'gradient_norms': []
        }

    # Training loop
    for epoch in range(start_epoch, config.epochs):
        model.train()
        epoch_loss = 0.0
        gradient_monitor = GradientMonitor()

        # Training loop with progress bar
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.epochs}')
        for batch_idx, (images, targets) in enumerate(pbar):
            images, targets = images.to(device), targets.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient monitoring
            gradient_monitor.track_gradients(model)

            # Check for exploding gradients and clip if needed
            if gradient_monitor.has_exploding_gradients():
                print(f"\nWarning: Exploding gradients at epoch {epoch+1}, batch {batch_idx}")
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

            # Check for vanishing gradients
            if gradient_monitor.has_vanishing_gradients():
                print(f"\nWarning: Vanishing gradients at epoch {epoch+1}, batch {batch_idx}")

            optimizer.step()
            epoch_loss += loss.item()

            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})

        # Average training loss for epoch
        avg_train_loss = epoch_loss / len(train_loader)
        training_history['train_loss'].append(avg_train_loss)

        # Validation
        val_loss, val_map = validate_model(model, val_loader, criterion, device)
        training_history['val_map'].append(val_map)

        # Gradient statistics
        gradient_stats = gradient_monitor.get_statistics()
        training_history['gradient_norms'].append(gradient_stats)

        # Logging
        print(f'\nEpoch {epoch+1}/{config.epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {val_loss:.4f}')
        print(f'  Val mAP@0.5: {val_map:.4f}')
        print(f'  Gradient Norms: min={gradient_stats["min"]:.6f}, '
              f'max={gradient_stats["max"]:.6f}, mean={gradient_stats["mean"]:.6f}')

        # Checkpointing
        is_best = val_map > checkpoint_manager.best_val_map
        checkpoint_manager.save_checkpoint(
            model, optimizer, epoch, val_map, training_history, is_best=is_best
        )

        # Periodic checkpointing message
        if (epoch + 1) % save_interval == 0:
            print(f'  Checkpoint saved at epoch {epoch+1}')

        # Early stopping
        if early_stopping(val_map, model):
            print(f'Early stopping triggered at epoch {epoch+1}')
            break

    return training_history


# ===== Validation Loop =====

def validate_model(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    Run validation loop without gradient computation.

    Args:
        model: YOLOv4 model to validate
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to validate on (cuda/cpu)

    Returns:
        Tuple of (average validation loss, validation mAP@0.5)
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for images, targets in val_loader:
            images, targets = images.to(device), targets.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, targets)

            total_loss += loss.item()

    avg_loss = total_loss / len(val_loader)

    # Compute mAP@0.5
    val_map = compute_validation_map(model, val_loader, device)

    return avg_loss, val_map


# ===== mAP Computation =====

def compute_validation_map(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    iou_threshold: float = 0.5
) -> float:
    """
    Compute mAP@0.5 on validation set.

    Simplified mAP computation for face detection:
    1. Run inference on validation images
    2. Match predictions to ground truth with IoU >= threshold
    3. Compute Precision = TP / (TP + FP)
    4. Compute Recall = TP / (TP + FN)
    5. Compute AP as area under Precision-Recall curve
    6. Average AP across all validation images = mAP@0.5

    Args:
        model: YOLOv4 model for inference
        val_loader: Validation data loader
        device: Device to run inference on
        iou_threshold: IoU threshold for matching predictions to ground truth

    Returns:
        mAP@0.5 value (0.0 to 1.0)
    """
    model.eval()

    all_precisions = []
    all_recalls = []

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)

            # Run inference
            outputs = model(images)

            # Get predictions (simplified - actual implementation depends on model output format)
            # For now, return a placeholder mAP value
            # This will be implemented more thoroughly in Phase 4 (Evaluation & Metrics)
            pass

    # Placeholder mAP computation
    # In practice, this would compute actual mAP using predictions and ground truth
    # For now, return 0.0 to indicate it needs implementation
    return 0.0


# ===== Dataloader Creation =====

def create_dataloaders(
    config: TrainingConfig,
    cfg: Optional[object] = None
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders with K-Fold splits.

    Args:
        config: TrainingConfig with paths and fold information
        cfg: Tianxiaomo cfg.py object (created if None)

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Load K-Fold splits
    with open(config.k_fold_splits, 'r') as f:
        splits = json.load(f)

    # Get current fold splits
    fold_key = f'fold_{config.current_fold}'
    if fold_key not in splits:
        raise ValueError(f'Fold {config.current_fold} not found in K-Fold splits')

    fold_data = splits[fold_key]
    train_indices = fold_data['train']
    val_indices = fold_data['val']

    # Load data.yaml
    with open(config.data_yaml, 'r') as f:
        data_yaml = json.load(f)

    # Create Tianxiaomo cfg if not provided
    if cfg is None:
        cfg = to_cfg_dict(config)

    # Configure augmentation
    configure_augmentation(cfg)

    # Load custom anchors
    if config.custom_anchors:
        with open(config.custom_anchors, 'r') as f:
            anchors_str = f.read().strip()
            anchors = [float(x) for x in anchors_str.split(',')]
            cfg.anchors = anchors

    # Set dataset paths
    cfg.dataset_dir = os.path.dirname(data_yaml.get('train', ''))
    cfg.w = config.image_size
    cfg.h = config.image_size
    cfg.boxes = 50  # Max boxes per image
    cfg.classes = config.num_classes

    # Create train dataset and dataloader
    train_dataset = Yolo_dataset(data_yaml['train'], cfg, train=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    # Create validation dataset and dataloader
    val_dataset = Yolo_dataset(data_yaml['val'], cfg, train=False)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_loader, val_loader


# ===== CLI Interface =====

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Train YOLOv4 face detection model on Yale dataset'
    )

    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to training config (JSON from Plan 01)'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        help='Path to YOLOv4 model weights (from Phase 2)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        help='Resume from checkpoint path'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        help='Override number of epochs'
    )
    parser.add_argument(
        '--save-interval',
        type=int,
        default=10,
        help='Save checkpoint every N epochs (default: 10)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use (cuda/cpu, default: cuda if available)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Run 1 epoch for testing'
    )

    return parser.parse_args()


def main():
    """Main entry point for training."""
    args = parse_args()

    # Load training configuration
    config = TrainingConfig()
    with open(args.config, 'r') as f:
        config_dict = json.load(f)
        for key, value in config_dict.items():
            setattr(config, key, value)

    # Override epochs if specified
    if args.epochs:
        config.epochs = args.epochs

    # Dry run: single epoch
    if args.dry_run:
        config.epochs = 1

    # Verify Google Drive is mounted
    if '/content/drive' in config.checkpoint_dir:
        if not os.path.exists('/content/drive'):
            raise ValueError(
                'Google Drive not mounted. In Colab, run: from google.colab import drive; drive.mount("/content/drive")'
            )

    # Set device
    device = torch.device(args.device)
    print(f'Using device: {device}')

    # Create Tianxiaomo cfg
    cfg = to_cfg_dict(config)

    # Create dataloaders
    print('Creating dataloaders...')
    train_loader, val_loader = create_dataloaders(config, cfg)
    print(f'Train batches: {len(train_loader)}')
    print(f'Val batches: {len(val_loader)}')

    # Load model
    print('Loading model...')
    from scripts.load_model import load_yolov4_model
    model = load_yolov4_model(
        nc=config.num_classes,
        pretrained=args.model_path is not None,
        weights_path=args.model_path,
        inference=False
    )
    model = model.to(device)

    # Load custom anchors
    if config.custom_anchors:
        print(f'Loading custom anchors from: {config.custom_anchors}')
        # Anchors are loaded in create_dataloaders via cfg

    # Create loss function (RegionLoss with CIoU)
    print('Creating loss function...')
    criterion = RegionLoss(
        num_classes=config.num_classes,
        anchors=cfg.anchors,
        num_anchors=3  # 3 anchors per scale for YOLOv4
    )
    criterion = criterion.to(device)

    # Create optimizer
    print(f'Creating {config.optimizer} optimizer...')
    if config.optimizer.lower() == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    elif config.optimizer.lower() == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )
    elif config.optimizer.lower() == 'rmsprop':
        optimizer = torch.optim.RMSprop(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    else:
        raise ValueError(f'Unknown optimizer: {config.optimizer}')

    # Train model
    print(f'\nStarting training for {config.epochs} epochs...')
    print(f'Batch size: {config.batch_size}')
    print(f'Learning rate: {config.learning_rate}')
    print(f'Image size: {config.image_size}x{config.image_size}')
    print(f'Save interval: {args.save_interval} epochs')
    print(f'Early stopping patience: {config.early_stopping_patience} epochs')

    training_history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        config=config,
        device=device,
        save_interval=args.save_interval,
        resume_from=args.resume,
        early_stopping_patience=config.early_stopping_patience,
        early_stopping_min_delta=config.early_stopping_min_delta
    )

    # Save final model
    final_checkpoint_path = os.path.join(config.checkpoint_dir, 'yolov4_final.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'training_history': training_history
    }, final_checkpoint_path)
    print(f'\nFinal model saved: {final_checkpoint_path}')

    print('\nTraining complete!')
    return 0


if __name__ == '__main__':
    sys.exit(main())
