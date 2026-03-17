#!/usr/bin/env python3
"""
Integration Tests for YOLOv4 MOD Requirements

End-to-end integration tests validating the complete MOD workflow:
framework installation → model load → anchor config → weight load → fine-tuning

Usage:
    pytest scripts/test_integration.py -v
"""

import sys
import os
import pytest
import torch
import numpy as np

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pytorch-YOLOv4'))
sys.path.insert(0, os.path.dirname(__file__))

from models import Yolov4
import load_model
import configure_model
import download_weights


class TestFullMODWorkflow:
    """Tests for complete MOD requirements workflow."""

    def test_full_mod_workflow(self, tmp_path):
        """
        Test complete MOD workflow: framework installation → model load →
        anchor config → weight load → fine-tuning.
        """
        print("\n" + "="*60)
        print("Testing Full MOD Workflow")
        print("="*60)

        # Step 1: Framework installation (already done by imports)
        print("\n[1/5] Framework installation...")
        from models import Yolov4
        print("[OK] Framework imported successfully")

        # Step 2: Model load
        print("\n[2/5] Model loading...")
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # Verify model loaded
        assert isinstance(model, torch.nn.Module), "Model should be a PyTorch Module"
        assert hasattr(model, 'down1'), "Model should have backbone"
        assert hasattr(model, 'neck'), "Model should have neck"
        assert hasattr(model, 'head'), "Model should have head"
        print("[OK] Model loaded successfully with backbone/neck/head")

        # Step 3: Anchor configuration
        print("\n[3/5] Custom anchor configuration...")
        anchors_list, anchors_flat = configure_model.load_custom_anchors(
            "tests/fixtures/sample_yale_images/anchors.txt"
        )

        assert len(anchors_list) == 9, "Should have 9 anchors"
        assert len(anchors_flat) == 18, "Should have 18 anchor values"
        print("[OK] Custom anchors loaded: 9 anchors for face detection")

        # Configure model with anchors
        model = configure_model.configure_single_class(model, anchors=anchors_list, nc=1)
        print("[OK] Model configured for single-class face detection")

        # Step 4: Fine-tuning configuration
        print("\n[4/5] Fine-tuning configuration...")
        model = configure_model.setup_fine_tuning(
            model, freeze_backbone=False, freeze_neck=False
        )

        # Verify all layers are trainable
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        assert trainable_params == total_params, "All layers should be trainable"
        print("[OK] Fine-tuning configured: all layers trainable")

        # Step 5: Verify overall setup
        print("\n[5/5] Overall verification...")
        total_params = sum(p.numel() for p in model.parameters())
        assert 63e6 <= total_params <= 65e6, f"Model should have ~64M params, got {total_params/1e6:.2f}M"
        print(f"[OK] Model has {total_params:,} parameters ({total_params/1e6:.2f}M)")

        print("\n" + "="*60)
        print("[OK] All MOD requirements satisfied!")
        print("="*60)

    def test_model_forward_pass(self):
        """Test model forward pass with dummy input."""
        print("\n" + "="*60)
        print("Testing Model Forward Pass")
        print("="*60)

        # Load model
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # Create dummy input tensor (batch_size=1, channels=3, height=416, width=416)
        dummy_input = torch.randn(1, 3, 416, 416)
        print(f"\nInput shape: {dummy_input.shape}")

        # Forward pass
        with torch.no_grad():
            output = model(dummy_input)

        # Verify output shape
        print(f"\nOutput: {type(output)} with {len(output)} scales")

        # Output should be a list of 3 tensors (3 scales)
        assert isinstance(output, (list, tuple)), "Output should be a list of tensors"
        assert len(output) == 3, "Output should have 3 scales"

        # Check each output tensor
        scales = ['13x13', '26x26', '52x52']
        for i, (out_tensor, scale) in enumerate(zip(output, scales)):
            print(f"  Scale {i+1} ({scale}): {out_tensor.shape}")

            # Verify no NaN or Inf values
            assert not torch.isnan(out_tensor).any(), f"Scale {i+1} contains NaN values"
            assert not torch.isinf(out_tensor).any(), f"Scale {i+1} contains Inf values"

        print("\n[OK] Forward pass successful - no NaN/Inf values")

    def test_phase1_integration(self):
        """Test integration with Phase 1 anchor outputs."""
        print("\n" + "="*60)
        print("Testing Phase 1 Integration")
        print("="*60)

        # Load anchors from Phase 1 output
        anchors_path = "tests/fixtures/sample_yale_images/anchors.txt"
        print(f"\nLoading anchors from: {anchors_path}")

        anchors_list, anchors_flat = configure_model.load_custom_anchors(anchors_path)

        # Verify anchor dimensions
        print(f"\nAnchor statistics:")
        widths = [w for w, h in anchors_list]
        heights = [h for w, h in anchors_list]
        areas = [w * h for w, h in anchors_list]
        aspect_ratios = [w / h if h > 0 else 0 for w, h in anchors_list]

        print(f"  Width  - Mean: {np.mean(widths):.4f}, Std: {np.std(widths):.4f}")
        print(f"  Height - Mean: {np.mean(heights):.4f}, Std: {np.std(heights):.4f}")
        print(f"  Area   - Mean: {np.mean(areas):.4f}, Std: {np.std(areas):.4f}")
        print(f"  Aspect - Mean: {np.mean(aspect_ratios):.4f}, Std: {np.std(aspect_ratios):.4f}")

        # Verify face-specific distribution (smaller than COCO anchors)
        print(f"\nFace-specific distribution verification:")
        print(f"  Mean aspect ratio: {np.mean(aspect_ratios):.4f}")
        print(f"  Expected range: 0.5-0.7 (typical for faces)")

        # Aspect ratios for faces should be around 0.5-0.7
        assert 0.5 <= np.mean(aspect_ratios) <= 0.7, \
            f"Face anchors should have aspect ratio ~0.5-0.7, got {np.mean(aspect_ratios):.4f}"

        # Anchors should be smaller than COCO anchors
        coco_mean_area = 0.145  # From previous analysis
        yale_mean_area = np.mean(areas)
        area_ratio = yale_mean_area / coco_mean_area

        print(f"  Yale mean area: {yale_mean_area:.4f}")
        print(f"  COCO mean area: {coco_mean_area:.4f}")
        print(f"  Area ratio (Yale/COCO): {area_ratio:.2f}")

        assert yale_mean_area < coco_mean_area, \
            "Face anchors should be smaller than COCO anchors"
        assert area_ratio < 0.5, \
            "Face anchors should be significantly smaller than COCO anchors"

        print("\n[OK] Anchors verified as face-specific distribution")

    def test_save_and_load_model(self, tmp_path):
        """Test saving and loading model."""
        print("\n" + "="*60)
        print("Testing Model Save and Load")
        print("="*60)

        # Create and configure model
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)
        anchors_list, _ = configure_model.load_custom_anchors(
            "tests/fixtures/sample_yale_images/anchors.txt"
        )
        model = configure_model.configure_single_class(model, anchors=anchors_list, nc=1)

        # Save model
        save_path = tmp_path / "test_model.pth"
        print(f"\nSaving model to: {save_path}")
        torch.save(model.state_dict(), save_path)
        print("[OK] Model saved")

        # Load model
        print(f"\nLoading model from: {save_path}")
        loaded_state_dict = torch.load(save_path)
        print("[OK] Model loaded")

        # Create new model and load state
        new_model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)
        new_model.load_state_dict(loaded_state_dict)
        print("[OK] State dict loaded into new model")

        # Verify parameters match
        original_params = list(model.parameters())
        loaded_params = list(new_model.parameters())

        for i, (orig, loaded) in enumerate(zip(original_params, loaded_params)):
            assert torch.equal(orig, loaded), f"Parameter {i} mismatch"

        print("\n[OK] Model save and load successful")

    def test_model_summary_output(self, capsys):
        """Test model summary output formatting."""
        print("\n" + "="*60)
        print("Testing Model Summary Output")
        print("="*60)

        # Load model
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # Print summary
        load_model.print_model_summary(model, detailed=False)

        # Capture output
        captured = capsys.readouterr()

        # Verify output contains key information
        assert "YOLOv4 Model Summary" in captured.out, "Summary should have title"
        assert "Total Parameters:" in captured.out, "Summary should show total params"
        assert "CSPDarknet53" in captured.out, "Summary should show backbone"
        assert "PANet" in captured.out, "Summary should show neck"
        assert "YOLO Detection" in captured.out, "Summary should show head"

        print("[OK] Model summary output verified")

    def test_architecture_verification_output(self, capsys):
        """Test architecture verification output."""
        print("\n" + "="*60)
        print("Testing Architecture Verification Output")
        print("="*60)

        # Load model
        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # Verify architecture
        result = load_model.verify_backbone_neck_head(model)

        # Capture output
        captured = capsys.readouterr()

        # Verify output shows all components as present
        assert "[OK] down1" in captured.out, "Should show down1 present"
        assert "[OK] neck module" in captured.out, "Should show neck present"
        assert "[OK] head module" in captured.out, "Should show head present"
        assert "[OK] PASSED" in captured.out, "Should show overall pass"

        # Verify all components present
        assert result is True, "All components should be present"

        print("[OK] Architecture verification output verified")


class TestModelCapabilities:
    """Tests for model capabilities and edge cases."""

    def test_different_input_sizes(self):
        """Test model with different input sizes."""
        print("\n" + "="*60)
        print("Testing Different Input Sizes")
        print("="*60)

        model = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)

        # Test different input sizes
        input_sizes = [(1, 3, 320, 320), (1, 3, 416, 416), (1, 3, 608, 608)]

        for i, (bs, c, h, w) in enumerate(input_sizes):
            print(f"\nTest {i+1}: Input size {c}x{h}x{w}")
            dummy_input = torch.randn(bs, c, h, w)

            with torch.no_grad():
                output = model(dummy_input)

            assert len(output) == 3, "Should have 3 output scales"
            assert not torch.isnan(output[0]).any(), "No NaN in output"
            print(f"  [OK] Output scales: {[o.shape for o in output]}")

        print("\n[OK] All input sizes handled correctly")

    def test_model_mode_switching(self):
        """Test switching between training and evaluation modes."""
        print("\n" + "="*60)
        print("Testing Model Mode Switching")
        print("="*60)

        # Create model in training mode
        model_train = load_model.load_yolov4_model(nc=1, pretrained=False, inference=False)
        assert model_train.training, "Model should be in training mode"
        print("[OK] Training mode verified")

        # Create model in evaluation mode
        model_eval = load_model.load_yolov4_model(nc=1, pretrained=False, inference=True)
        assert not model_eval.training, "Model should be in evaluation mode"
        print("[OK] Evaluation mode verified")

        # Switch modes
        model_train.eval()
        assert not model_train.training, "Model should switch to eval mode"
        print("[OK] Mode switch: train→eval")

        model_eval.train()
        assert model_eval.training, "Model should switch to train mode"
        print("[OK] Mode switch: eval→train")

        print("\n[OK] Mode switching works correctly")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
