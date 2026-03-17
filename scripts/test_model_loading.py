#!/usr/bin/env python3
"""
Unit Tests for Model Loading and Configuration

Tests for YOLOv4 model loading, architecture verification,
anchor loading, and fine-tuning configuration.

Usage:
    pytest scripts/test_model_loading.py -v
"""

import sys
import os
import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pytorch-YOLOv4'))
sys.path.insert(0, os.path.dirname(__file__))

from models import Yolov4
import load_model
import configure_model
import download_weights


class TestModelLoad:
    """Tests for model loading functionality."""

    def test_model_load_single_class(self):
        """Test that load_yolov4_model() creates model with nc=1."""
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # Verify model is PyTorch Module
        assert isinstance(model, torch.nn.Module), "Model should be a PyTorch Module"

        # Verify model has expected attributes
        assert hasattr(model, 'down1'), "Model should have down1 layer"
        assert hasattr(model, 'down2'), "Model should have down2 layer"
        assert hasattr(model, 'neck'), "Model should have neck layer"
        assert hasattr(model, 'head'), "Model should have head layer"

    def test_model_load_multi_class(self):
        """Test that load_yolov4_model() creates model with nc=80."""
        model = load_model.load_yolov4_model(nc=80, pretrained=False, inference=False)

        assert isinstance(model, torch.nn.Module), "Model should be a PyTorch Module"
        assert hasattr(model, 'head'), "Model should have head layer"

    def test_model_parameters_count(self):
        """Test that model has approximately 64M parameters."""
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        total_params = sum(p.numel() for p in model.parameters())

        # YOLOv4 has approximately 64M parameters
        assert 63e6 <= total_params <= 65e6, f"Model should have ~64M params, got {total_params/1e6:.2f}M"

    def test_model_summary(self):
        """Test that print_model_summary() works correctly."""
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # This should not raise any errors
        try:
            load_model.print_model_summary(model, detailed=False)
        except Exception as e:
            pytest.fail(f"print_model_summary() raised an exception: {e}")

    def test_architecture_verification(self):
        """Test that verify_backbone_neck_head() verifies components."""
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        result = load_model.verify_backbone_neck_head(model)

        # All components should be present
        assert result is True, "All architecture components should be present"

    def test_model_evaluation_mode(self):
        """Test that model is set to evaluation mode by default."""
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=True)

        # In eval mode, some layers like dropout behave differently
        # We can check by looking at training mode
        assert not model.training, "Model should be in evaluation mode"

    def test_model_training_mode(self):
        """Test that model can be set to training mode."""
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        assert model.training, "Model should be in training mode"


class TestArchitectureComponents:
    """Tests for architecture component verification."""

    def test_backbone_detection(self):
        """Test CSPDarknet53 backbone detection."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        backbone_components = ['down1', 'down2', 'down3', 'down4', 'down5']
        for comp in backbone_components:
            assert hasattr(model, comp), f"Model should have {comp} component"

    def test_neck_detection(self):
        """Test PANet neck detection."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        assert hasattr(model, 'neck'), "Model should have neck component"

    def test_head_detection(self):
        """Test YOLO detection head detection."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        assert hasattr(model, 'head'), "Model should have head component"


class TestAnchorLoading:
    """Tests for anchor loading functionality."""

    def test_anchor_loading_valid(self):
        """Test load_custom_anchors() with valid anchors.txt."""
        anchors_list, anchors_flat = configure_model.load_custom_anchors(
            "tests/fixtures/sample_yale_images/anchors.txt"
        )

        # Verify 9 anchors
        assert len(anchors_list) == 9, "Should load 9 anchors"

        # Verify flat array has 18 values
        assert len(anchors_flat) == 18, "Flat array should have 18 values"

        # Verify all values are positive
        assert all(v > 0 for v in anchors_flat), "All anchor values should be positive"

        # Verify sorted by area
        areas = [w * h for w, h in anchors_list]
        assert areas == sorted(areas), "Anchors should be sorted by area"

    def test_anchor_loading_missing_file(self):
        """Test load_custom_anchors() with missing file."""
        with pytest.raises(FileNotFoundError):
            configure_model.load_custom_anchors("nonexistent_file.txt")

    def test_anchor_loading_invalid_format(self):
        """Test load_custom_anchors() with invalid format."""
        # Create temporary file with wrong number of values
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("0.1,0.2,0.3")  # Only 3 values instead of 18
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Expected 18 anchor values"):
                configure_model.load_custom_anchors(temp_path)
        finally:
            os.unlink(temp_path)

    def test_anchor_loading_negative_values(self):
        """Test load_custom_anchors() with negative values."""
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("-0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8")
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="All anchor values must be positive"):
                configure_model.load_custom_anchors(temp_path)
        finally:
            os.unlink(temp_path)


class TestSingleClassConfiguration:
    """Tests for single-class configuration."""

    def test_single_class_configuration(self):
        """Test configure_single_class() for nc=1."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)
        anchors_list, anchors_flat = configure_model.load_custom_anchors(
            "tests/fixtures/sample_yale_images/anchors.txt"
        )

        configured_model = configure_model.configure_single_class(model, anchors=anchors_list, nc=1)

        # Model should still be a valid PyTorch module
        assert isinstance(configured_model, torch.nn.Module), "Model should remain a PyTorch Module"

    def test_model_output_shape(self):
        """Test model output shape for single class."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        # Create dummy input
        dummy_input = torch.randn(1, 3, 416, 416)

        # Forward pass
        with torch.no_grad():
            output = model(dummy_input)

        # Output should be a list of 3 tensors (3 scales)
        assert isinstance(output, (list, tuple)), "Output should be a list of tensors"
        assert len(output) == 3, "Output should have 3 scales (13x13, 26x26, 52x52)"


class TestFineTuningSetup:
    """Tests for fine-tuning configuration."""

    def test_fine_tuning_all_trainable(self):
        """Test setup_fine_tuning() with all layers trainable."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        configured_model = configure_model.setup_fine_tuning(
            model, freeze_backbone=False, freeze_neck=False
        )

        # All parameters should be trainable
        trainable_params = sum(p.numel() for p in configured_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in configured_model.parameters())

        assert trainable_params == total_params, "All parameters should be trainable"

    def test_fine_tuning_freeze_backbone(self):
        """Test setup_fine_tuning() with frozen backbone."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        configured_model = configure_model.setup_fine_tuning(
            model, freeze_backbone=True, freeze_neck=False
        )

        # Check that backbone is frozen
        backbone_frozen = all(
            not p.requires_grad
            for name, p in configured_model.named_parameters()
            if any(down in name for down in ['down1', 'down2', 'down3', 'down4', 'down5'])
        )

        assert backbone_frozen, "Backbone should be frozen"

    def test_fine_tuning_freeze_neck(self):
        """Test setup_fine_tuning() with frozen neck."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        configured_model = configure_model.setup_fine_tuning(
            model, freeze_backbone=False, freeze_neck=True
        )

        # Check that neck is frozen
        neck_frozen = all(
            not p.requires_grad
            for name, p in configured_model.named_parameters()
            if 'neck' in name
        )

        assert neck_frozen, "Neck should be frozen"

    def test_fine_tuning_head_trainable(self):
        """Test that detection head remains trainable in all cases."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        # Test with both backbone and neck frozen
        configured_model = configure_model.setup_fine_tuning(
            model, freeze_backbone=True, freeze_neck=True
        )

        # Check that head is still trainable
        head_trainable = any(
            p.requires_grad
            for name, p in configured_model.named_parameters()
            if 'head' in name
        )

        assert head_trainable, "Detection head should remain trainable"


class TestWeightLoading:
    """Tests for weight loading functionality."""

    def test_load_weights_to_model_compatible(self):
        """Test load_weights_to_model() with compatible weights."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        # Create mock state_dict
        model_state_dict = model.state_dict()
        mock_weights = {k: v.clone() for k, v in model_state_dict.items()}

        # Mock torch.load to return our weights
        with patch('torch.load', return_value=mock_weights):
            compatible_count, incompatible_count = download_weights.load_weights_to_model(
                model, "dummy_weights.pth"
            )

        # All layers should be compatible
        assert compatible_count == len(model_state_dict), "All layers should be compatible"
        assert incompatible_count == 0, "No layers should be incompatible"

    def test_load_weights_to_model_incompatible(self):
        """Test load_weights_to_model() with incompatible weights."""
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)

        # Create mock state_dict with different shapes
        model_state_dict = model.state_dict()
        mock_weights = {}
        for k, v in model_state_dict.items():
            if 'weight' in k:
                # Create tensor with wrong shape (handle different dimensional tensors)
                if len(v.shape) >= 2:
                    mock_weights[k] = torch.randn(v.shape[0], v.shape[1] + 1, *v.shape[2:])
                else:
                    mock_weights[k] = torch.randn(v.shape[0] + 1)
            else:
                mock_weights[k] = v.clone()

        # Mock torch.load to return our weights
        with patch('torch.load', return_value=mock_weights):
            compatible_count, incompatible_count = download_weights.load_weights_to_model(
                model, "dummy_weights.pth"
            )

        # Some layers should be incompatible
        assert incompatible_count > 0, "Some layers should be incompatible with wrong shapes"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
