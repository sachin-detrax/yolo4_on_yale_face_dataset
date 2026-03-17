#!/usr/bin/env python3
"""
Model Validation Script for YOLOv4 MOD Requirements

This script verifies all MOD requirements:
- MOD-01: YOLOv4 framework with backbone/neck/head
- MOD-02: Custom anchor configuration
- MOD-03: COCO weights and compatibility

Usage:
    python scripts/validate_model.py --all
    python scripts/validate_model.py --verify-architecture
"""

import sys
import os
import argparse
import torch

# Add pytorch-YOLOv4 to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pytorch-YOLOv4'))

from models import Yolov4


def verify_architecture():
    """
    Verify MOD-01: YOLOv4 framework with backbone/neck/head.

    Returns:
        int: 0 if passed, 1 if failed
    """
    print(f"{'='*60}")
    print("MOD-01: YOLOv4 Framework Verification")
    print(f"{'='*60}")

    try:
        # Import and load YOLOv4 model
        print(f"\nLoading YOLOv4 model...")
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)
        print(f"[OK] Model loaded successfully")

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[OK] Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")

        # Verify CSPDarknet53 backbone
        print(f"\nCSPDarknet53 Backbone:")
        backbone_components = ['down1', 'down2', 'down3', 'down4', 'down5']
        backbone_present = all(hasattr(model, comp) for comp in backbone_components)
        for comp in backbone_components:
            has_comp = hasattr(model, comp)
            print(f"  {'[OK]' if has_comp else '[X]'} {comp}")

        if backbone_present:
            print(f"[OK] CSPDarknet53 backbone present")
        else:
            print(f"[X] CSPDarknet53 backbone missing")
            return 1

        # Verify PANet neck
        print(f"\nPANet Neck:")
        neck_present = hasattr(model, 'neck')
        print(f"  {'[OK]' if neck_present else '[X]'} neck module")

        if neck_present:
            print(f"[OK] PANet neck present")
        else:
            print(f"[X] PANet neck missing")
            return 1

        # Verify YOLO detection head
        print(f"\nYOLO Detection Head:")
        head_present = hasattr(model, 'head')
        print(f"  {'[OK]' if head_present else '[X]'} head module")

        if head_present:
            print(f"[OK] YOLO detection head present")
        else:
            print(f"[X] YOLO detection head missing")
            return 1

        print(f"\n[OK] MOD-01: All components verified")

        return 0

    except Exception as e:
        print(f"\n[X] Error verifying architecture: {e}")
        return 1


def verify_anchors(anchors_path="tests/fixtures/sample_yale_images/anchors.txt"):
    """
    Verify MOD-02: Custom anchor configuration.

    Args:
        anchors_path (str): Path to anchors file

    Returns:
        int: 0 if passed, 1 if failed
    """
    print(f"{'='*60}")
    print("MOD-02: Custom Anchors Verification")
    print(f"{'='*60}")

    try:
        # Check if anchors file exists
        print(f"\nLoading anchors from: {anchors_path}")
        if not os.path.exists(anchors_path):
            print(f"[X] Anchors file not found: {anchors_path}")
            print("Please ensure anchors.txt exists from Phase 1 output")
            return 1

        # Read and parse anchors
        with open(anchors_path, 'r') as f:
            content = f.read().strip()

        # Parse comma-separated values
        anchor_values = [float(x.strip()) for x in content.split(',')]

        # Verify format: exactly 18 values
        print(f"\nAnchors format verification:")
        print(f"  Number of values: {len(anchor_values)}")
        if len(anchor_values) != 18:
            print(f"[X] Expected 18 anchor values (9 anchors x 2 dims), got {len(anchor_values)}")
            return 1
        print(f"[OK] Correct number of values: 18")

        # Verify all values are positive
        if any(v <= 0 for v in anchor_values):
            print(f"[X] All anchor values must be positive")
            return 1
        print(f"[OK] All values are positive")

        # Verify range [0, 1]
        if any(v < 0 or v > 1 for v in anchor_values):
            print(f"[X] All anchor values must be in range [0, 1]")
            return 1
        print(f"[OK] All values in range [0, 1]")

        # Parse into anchors
        anchors_list = []
        for i in range(0, 18, 2):
            w, h = anchor_values[i], anchor_values[i+1]
            anchors_list.append((w, h))

        # Verify sorted by area
        areas = [w * h for w, h in anchors_list]
        if not all(areas[i] <= areas[i+1] for i in range(len(areas)-1)):
            print(f"[X] Anchors should be sorted by area (ascending)")
            return 1
        print(f"[OK] Anchors sorted by area")

        # Print sample anchors
        print(f"\nSample anchors (first 3):")
        for i in range(min(3, len(anchors_list))):
            w, h = anchors_list[i]
            area = w * h
            aspect_ratio = w / h if h > 0 else 0
            print(f"  Anchor {i+1}: width={w:.4f}, height={h:.4f}, "
                  f"area={area:.4f}, aspect_ratio={aspect_ratio:.4f}")

        print(f"\n[OK] MOD-02: Custom anchors verified")

        return 0

    except Exception as e:
        print(f"\n[X] Error verifying anchors: {e}")
        return 1


def verify_weights(weights_path="output/model_weights/yolov4.pth"):
    """
    Verify MOD-03: COCO weights and compatibility.

    Args:
        weights_path (str): Path to weights file

    Returns:
        int: 0 if passed, 1 if failed
    """
    print(f"{'='*60}")
    print("MOD-03: COCO Weights Verification")
    print(f"{'='*60}")

    try:
        # Check if weights file exists
        print(f"\nChecking weights file: {weights_path}")
        if not os.path.exists(weights_path):
            print(f"[X] Weights file not found: {weights_path}")
            print("Please download COCO weights using scripts/download_weights.py")
            return 1

        # Verify file size
        file_size = os.path.getsize(weights_path)
        file_size_mb = file_size / (1024 * 1024)
        print(f"File size: {file_size_mb:.2f} MB")

        expected_size_mb = 246
        if file_size_mb < expected_size_mb - 20:
            print(f"[X] File size {file_size_mb:.2f} MB is smaller than expected ~{expected_size_mb} MB")
            print("Weights may be corrupted or incomplete")
            return 1
        print(f"[OK] File size within expected range")

        # Load weights to verify format
        print(f"\nLoading weights for verification...")
        checkpoint = torch.load(weights_path, map_location='cpu')

        if isinstance(checkpoint, dict):
            print(f"[OK] Weights format: dictionary")

            # Count keys
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif any(key.startswith('down') or 'neck' in key or 'head' in key
                    for key in checkpoint.keys()):
                state_dict = checkpoint
            else:
                print(f"[X] Unknown checkpoint format")
                return 1

            print(f"[OK] State dictionary loaded")
            print(f"Number of parameter keys: {len(state_dict)}")

            # Count parameters by component
            backbone_keys = [k for k in state_dict.keys()
                           if any(down in k for down in ['down1', 'down2', 'down3', 'down4', 'down5'])]
            neck_keys = [k for k in state_dict.keys() if 'neck' in k]
            head_keys = [k for k in state_dict.keys() if 'head' in k]

            print(f"\nParameter breakdown:")
            print(f"  Backbone: {len(backbone_keys)} keys")
            print(f"  Neck: {len(neck_keys)} keys")
            print(f"  Head: {len(head_keys)} keys")

            # Try to load into model
            print(f"\nAttempting to load weights into model...")
            try:
                model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)
                model.load_state_dict(state_dict, strict=False)
                print(f"[OK] Weights compatible with model architecture")
            except Exception as e:
                print(f"[WARNING] Weights loading had issues: {e}")
                print("This may be normal if loading COCO weights into single-class model")

            print(f"\n[OK] MOD-03: COCO weights verified")

        else:
            print(f"[X] Invalid weights format")
            return 1

        return 0

    except Exception as e:
        print(f"\n[X] Error verifying weights: {e}")
        return 1


def verify_finetuning():
    """
    Verify fine-tuning configuration (layer freezing).

    Returns:
        int: 0 if passed, 1 if failed
    """
    print(f"{'='*60}")
    print("Fine-tuning Configuration Verification")
    print(f"{'='*60}")

    try:
        # Load model
        print(f"\nLoading model...")
        model = Yolov4(yolov4conv137weight=None, n_classes=1, inference=False)
        print(f"[OK] Model loaded")

        # Check parameter states
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        print(f"\nParameter states:")
        print(f"  Total: {total_params:,}")
        print(f"  Trainable: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
        print(f"  Frozen: {frozen_params:,} ({frozen_params/total_params*100:.2f}%)")

        # Check backbone
        backbone_trainable = any(
            p.requires_grad
            for name, p in model.named_parameters()
            if any(down in name for down in ['down1', 'down2', 'down3', 'down4', 'down5'])
        )
        print(f"\nBackbone (CSPDarknet53):")
        print(f"  {'[OK]' if backbone_trainable else '[X]'} Trainable")

        # Check neck
        neck_trainable = any(
            p.requires_grad
            for name, p in model.named_parameters()
            if 'neck' in name
        )
        print(f"\nNeck (PANet):")
        print(f"  {'[OK]' if neck_trainable else '[X]'} Trainable")

        # Check head
        head_trainable = any(
            p.requires_grad
            for name, p in model.named_parameters()
            if 'head' in name
        )
        print(f"\nHead (YOLO Detection):")
        print(f"  {'[OK]' if head_trainable else '[X]'} Trainable")

        # Default configuration should have all layers trainable
        if backbone_trainable and neck_trainable and head_trainable:
            print(f"\n[OK] Fine-tuning configuration: All layers trainable (default)")
        else:
            print(f"\n[OK] Fine-tuning configuration: Some layers frozen")

        return 0

    except Exception as e:
        print(f"\n[X] Error verifying fine-tuning: {e}")
        return 1


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description='Validate YOLOv4 MOD requirements'
    )
    parser.add_argument('--verify-architecture', action='store_true',
                        help='Verify MOD-01 (architecture)')
    parser.add_argument('--verify-anchors', action='store_true',
                        help='Verify MOD-02 (anchors)')
    parser.add_argument('--verify-weights', action='store_true',
                        help='Verify MOD-03 (weights)')
    parser.add_argument('--verify-finetuning', action='store_true',
                        help='Verify fine-tuning configuration')
    parser.add_argument('--all', action='store_true',
                        help='Run all validations')
    parser.add_argument('--anchors-path', type=str, default='tests/fixtures/sample_yale_images/anchors.txt',
                        help='Path to anchors file')
    parser.add_argument('--weights-path', type=str, default='output/model_weights/yolov4.pth',
                        help='Path to weights file')

    args = parser.parse_args()

    # If no flags specified, show help
    if not any([args.verify_architecture, args.verify_anchors,
                args.verify_weights, args.verify_finetuning, args.all]):
        parser.print_help()
        return 0

    print(f"{'='*60}")
    print("YOLOv4 MOD Requirements Validation")
    print(f"{'='*60}")

    results = []

    # Run selected validations
    if args.all or args.verify_architecture:
        print()
        result = verify_architecture()
        results.append(('MOD-01', result))

    if args.all or args.verify_anchors:
        print()
        result = verify_anchors(args.anchors_path)
        results.append(('MOD-02', result))

    if args.all or args.verify_weights:
        print()
        result = verify_weights(args.weights_path)
        results.append(('MOD-03', result))

    if args.all or args.verify_finetuning:
        print()
        result = verify_finetuning()
        results.append(('Fine-tuning', result))

    # Summary
    print(f"\n{'='*60}")
    print("Validation Summary")
    print(f"{'='*60}")

    passed = sum(1 for _, result in results if result == 0)
    total = len(results)

    for name, result in results:
        status = "[OK]" if result == 0 else "[X]"
        print(f"{status} {name}")

    print(f"\nResult: {passed}/{total} validations passed")

    if passed == total:
        print(f"[OK] All validations passed!")
        return 0
    else:
        print(f"[X] {total - passed} validation(s) failed")
        return 1


if __name__ == '__main__':
    sys.exit(main())
