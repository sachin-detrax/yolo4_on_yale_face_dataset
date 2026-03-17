#!/usr/bin/env python3
"""
Unit tests for checkpointing and early stopping components.

Tests cover:
- CheckpointManager: save, load, prune, best model tracking
- EarlyStopping: improvement detection, plateau detection, min_delta
- Training resumption from checkpoint
- Checkpoint format and structure
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import tempfile
import os
import json

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import shared fixtures
from conftest import (
    dummy_model, dummy_optimizer, dummy_training_config,
    dummy_training_history, dummy_training_history_long,
    tmp_checkpoint_dir
)


# ===== Test: CheckpointManager =====

def test_checkpoint_manager_init(tmp_checkpoint_dir):
    """Test that CheckpointManager initializes with correct parameters."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(
        checkpoint_dir=str(tmp_checkpoint_dir),
        keep_best_only=False,
        max_checkpoints=10
    )

    assert cm.checkpoint_dir == tmp_checkpoint_dir
    assert cm.keep_best_only is False
    assert cm.max_checkpoints == 10
    assert cm.best_val_map == -1.0

    # Verify directory was created
    assert tmp_checkpoint_dir.exists()


def test_checkpoint_manager_init_defaults(tmp_checkpoint_dir):
    """Test that CheckpointManager uses sensible defaults."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    assert cm.keep_best_only is False
    assert cm.max_checkpoints == 10
    assert cm.best_val_map == -1.0


def test_checkpoint_manager_save(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that checkpoint is saved with correct format."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=0,
        val_map=0.75,
        training_history=training_history,
        is_best=False
    )

    # Verify checkpoint file was created
    checkpoint_files = list(tmp_checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    assert len(checkpoint_files) == 1
    assert checkpoint_files[0].name == 'checkpoint_epoch_0.pth'

    # Load and verify checkpoint format
    checkpoint = torch.load(checkpoint_files[0])
    required_keys = ['epoch', 'model_state_dict', 'optimizer_state_dict', 'val_map', 'training_history', 'best_val_map']
    for key in required_keys:
        assert key in checkpoint, f"Missing key: {key}"

    assert checkpoint['epoch'] == 0
    assert checkpoint['val_map'] == 0.75
    assert checkpoint['best_val_map'] == -1.0


def test_checkpoint_manager_save_best_improvement(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that best model is saved when val_map improves."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=0,
        val_map=0.75,
        training_history=training_history,
        is_best=True
    )

    # Verify best_model.pth was created
    best_path = tmp_checkpoint_dir / 'best_model.pth'
    assert best_path.exists()

    # Load and verify best checkpoint
    checkpoint = torch.load(best_path)
    assert checkpoint['val_map'] == 0.75
    assert cm.best_val_map == 0.75


def test_checkpoint_manager_save_best_no_improvement(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that best model is not saved when val_map doesn't improve."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}

    # Save first checkpoint with is_best=True
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=0,
        val_map=0.75,
        training_history=training_history,
        is_best=True
    )

    # Save second checkpoint with lower val_map (no improvement)
    training_history['train_loss'].append(0.8)
    training_history['val_map'].append(0.73)
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=1,
        val_map=0.73,
        training_history=training_history,
        is_best=False
    )

    # Verify best_val_map remains at 0.75
    assert cm.best_val_map == 0.75


def test_checkpoint_manager_load(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that checkpoint loads model and optimizer state correctly."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=5,
        val_map=0.75,
        training_history=training_history,
        is_best=False
    )

    # Create new model and optimizer
    new_model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10)
    )
    new_optimizer = optim.Adam(new_model.parameters(), lr=0.001)

    # Load checkpoint
    epoch, val_map, loaded_history = cm.load_checkpoint(
        checkpoint_path=tmp_checkpoint_dir / 'checkpoint_epoch_5.pth',
        model=new_model,
        optimizer=new_optimizer
    )

    # Verify loaded values
    assert epoch == 5
    assert val_map == 0.75
    assert loaded_history == training_history
    assert cm.best_val_map == -1.0


def test_checkpoint_manager_load_epoch(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that training resumes from correct epoch."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=10,
        val_map=0.75,
        training_history=training_history,
        is_best=False
    )

    # Create new model and optimizer
    new_model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10)
    )
    new_optimizer = optim.Adam(new_model.parameters(), lr=0.001)

    # Load checkpoint
    epoch, _, _ = cm.load_checkpoint(
        checkpoint_path=tmp_checkpoint_dir / 'checkpoint_epoch_10.pth',
        model=new_model,
        optimizer=new_optimizer
    )

    # Verify correct epoch is loaded
    assert epoch == 10


def test_checkpoint_manager_load_history(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that training history is restored correctly."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {
        'train_loss': [1.0, 0.8, 0.6],
        'val_map': [0.5, 0.6, 0.7],
        'gradient_norms': [
            {'min': 1e-4, 'max': 1e-2, 'mean': 1e-3},
            {'min': 1e-4, 'max': 1e-2, 'mean': 1e-3},
            {'min': 1e-4, 'max': 1e-2, 'mean': 1e-3}
        ]
    }
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=2,
        val_map=0.7,
        training_history=training_history,
        is_best=False
    )

    # Create new model and optimizer
    new_model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10)
    )
    new_optimizer = optim.Adam(new_model.parameters(), lr=0.001)

    # Load checkpoint
    _, _, loaded_history = cm.load_checkpoint(
        checkpoint_path=tmp_checkpoint_dir / 'checkpoint_epoch_2.pth',
        model=new_model,
        optimizer=new_optimizer
    )

    # Verify history is restored
    assert loaded_history == training_history


def test_checkpoint_manager_prune(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that old checkpoints are deleted when limit exceeded."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir), max_checkpoints=3)

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}

    # Save 5 checkpoints
    for epoch in range(5):
        cm.save_checkpoint(
            model=dummy_model,
            optimizer=dummy_optimizer,
            epoch=epoch,
            val_map=0.5,
            training_history=training_history,
            is_best=False
        )

    # Verify only 3 most recent checkpoints remain
    checkpoint_files = sorted(tmp_checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    assert len(checkpoint_files) == 3

    # Verify they are the most recent (epochs 2, 3, 4)
    expected_epochs = ['checkpoint_epoch_2.pth', 'checkpoint_epoch_3.pth', 'checkpoint_epoch_4.pth']
    actual_epochs = [f.name for f in checkpoint_files]
    assert actual_epochs == expected_epochs


def test_checkpoint_path(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that checkpoints are saved to correct directory with correct filename."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=7,
        val_map=0.75,
        training_history=training_history,
        is_best=False
    )

    # Verify checkpoint path
    expected_path = tmp_checkpoint_dir / 'checkpoint_epoch_7.pth'
    assert expected_path.exists()


def test_best_model_path(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that best model is saved to best_model.pth."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {'train_loss': [1.0], 'val_map': [0.75]}
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=0,
        val_map=0.75,
        training_history=training_history,
        is_best=True
    )

    # Verify best_model.pth path
    best_path = tmp_checkpoint_dir / 'best_model.pth'
    assert best_path.exists()


# ===== Test: EarlyStopping =====

def test_early_stopping_init():
    """Test that EarlyStopping initializes with correct parameters."""
    from scripts.train_model import EarlyStopping

    es = EarlyStopping(patience=10, min_delta=0.001, verbose=True)

    assert es.patience == 10
    assert es.min_delta == 0.001
    assert es.verbose is True
    assert es.counter == 0
    assert es.best_score is None
    assert es.early_stop is False


def test_early_stopping_first_epoch():
    """Test that best_score is set on first epoch."""
    from scripts.train_model import EarlyStopping

    es = EarlyStopping(patience=10, min_delta=0.001, verbose=True)
    should_stop = es(0.75, model=None)

    assert should_stop is False
    assert es.best_score == 0.75
    assert es.counter == 0
    assert es.early_stop is False


def test_early_stopping_improvement():
    """Test that counter resets when mAP improves."""
    from scripts.train_model import EarlyStopping

    es = EarlyStopping(patience=3, min_delta=0.01, verbose=True)

    # First epoch: set baseline
    es(0.75, model=None)
    assert es.counter == 0

    # Second epoch: improvement
    should_stop = es(0.77, model=None)
    assert should_stop is False
    assert es.counter == 0
    assert es.best_score == 0.77


def test_early_stopping_plateau():
    """Test that counter increments when mAP doesn't improve."""
    from scripts.train_model import EarlyStopping

    es = EarlyStopping(patience=3, min_delta=0.01, verbose=True)

    # First epoch: set baseline
    es(0.75, model=None)
    assert es.counter == 0

    # Second epoch: no improvement
    should_stop = es(0.74, model=None)
    assert should_stop is False
    assert es.counter == 1

    # Third epoch: no improvement
    should_stop = es(0.74, model=None)
    assert should_stop is False
    assert es.counter == 2


def test_early_stopping_trigger():
    """Test that early stopping triggers after patience epochs."""
    from scripts.train_model import EarlyStopping

    es = EarlyStopping(patience=3, min_delta=0.01, verbose=True)

    # Simulate no improvement for 4 epochs (patience=3)
    for i, val_map in enumerate([0.75, 0.74, 0.74, 0.74]):
        should_stop = es(val_map, model=None)
        if i == 3:
            assert should_stop is True
            assert es.counter == 3
            assert es.early_stop is True
        else:
            assert should_stop is False


def test_early_stopping_min_delta():
    """Test that min_delta threshold is respected."""
    from scripts.train_model import EarlyStopping

    es = EarlyStopping(patience=3, min_delta=0.01, verbose=True)

    # First epoch: set baseline
    es(0.75, model=None)

    # Second epoch: small improvement (< min_delta)
    should_stop = es(0.755, model=None)  # Only 0.005 improvement, less than 0.01
    assert should_stop is False
    assert es.counter == 1  # Counter should increment
    assert es.best_score == 0.75  # Best score unchanged


# ===== Test: Resume Training =====

def test_resume_training(tmp_checkpoint_dir, dummy_model, dummy_optimizer):
    """Test that training resumes from checkpoint (epoch, optimizer, history)."""
    from scripts.train_model import CheckpointManager

    cm = CheckpointManager(checkpoint_dir=str(tmp_checkpoint_dir))

    training_history = {
        'train_loss': [1.0, 0.8, 0.6],
        'val_map': [0.5, 0.6, 0.7],
        'gradient_norms': [
            {'min': 1e-4, 'max': 1e-2, 'mean': 1e-3},
            {'min': 1e-4, 'max': 1e-2, 'mean': 1e-3},
            {'min': 1e-4, 'max': 1e-2, 'mean': 1e-3}
        ]
    }
    cm.save_checkpoint(
        model=dummy_model,
        optimizer=dummy_optimizer,
        epoch=5,
        val_map=0.7,
        training_history=training_history,
        is_best=True
    )

    # Create new model and optimizer to simulate fresh start
    new_model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10)
    )
    new_optimizer = optim.Adam(new_model.parameters(), lr=0.001)

    # Load checkpoint
    start_epoch, start_val_map, loaded_history = cm.load_checkpoint(
        checkpoint_path=tmp_checkpoint_dir / 'checkpoint_epoch_5.pth',
        model=new_model,
        optimizer=new_optimizer
    )

    # Verify all components restored
    assert start_epoch == 5
    assert start_val_map == 0.7
    assert loaded_history == training_history
    assert cm.best_val_map == 0.7
