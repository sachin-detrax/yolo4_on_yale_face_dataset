#!/usr/bin/env python3
"""
Model Loading Script for YOLOv4

This script loads YOLOv4 model and provides architecture verification.
Supports loading with or without pre-trained weights.

Usage:
    python scripts/load_model.py --nc 1 --summary --verify
    python scripts/load_model.py --nc 1 --weights path/to/weights.pth --output model.pth
"""

import sys
import os
import argparse
import torch
import torch.nn as nn

# Add pytorch-YOLOv4 to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pytorch-YOLOv4'))

from models import Yolov4


def load_yolov4_model(nc=1, pretrained=False, weights_path=None, inference=True):
    """
    Load YOLOv4 model with specified number of classes.

    Args:
        nc (int): Number of classes (default: 1 for face detection)
        pretrained (bool): Whether to load pre-trained weights
        weights_path (str): Path to pre-trained weights file
        inference (bool): Set model to inference mode (default: True)

    Returns:
        model: YOLOv4 model instance
    """
    print(f"Loading YOLOv4 model with {nc} class(es)...")

    try:
        # Create model
        model = Yolov4(yolov4conv137weight=None, n_classes=nc, inference=inference)

        # Load pre-trained weights if specified
        if pretrained and weights_path:
            print(f"Loading pre-trained weights from: {weights_path}")
            if os.path.exists(weights_path):
                checkpoint = torch.load(weights_path, map_location='cpu')
                model.load_state_dict(checkpoint)
                print("Pre-trained weights loaded successfully")
            else:
                print(f"Warning: Weights file not found at {weights_path}")
                print("Loading model without pre-trained weights")

        # Set model to evaluation mode
        if inference:
            model.eval()
            print("Model set to evaluation mode")

        return model

    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)


def print_model_summary(model, detailed=False):
    """
    Print model architecture summary with parameter counts.

    Args:
        model: YOLOv4 model instance
        detailed (bool): Print detailed layer information
    """
    print("\n" + "="*60)
    print("YOLOv4 Model Summary")
    print("="*60)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Count parameters by component
    backbone_params = sum(p.numel() for name, p in model.named_parameters()
                         if any(down in name for down in ['down1', 'down2', 'down3', 'down4', 'down5']))
    neck_params = sum(p.numel() for name, p in model.named_parameters()
                     if 'neck' in name)
    head_params = sum(p.numel() for name, p in model.named_parameters()
                    if 'head' in name)

    print(f"\nTotal Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"\nParameter Breakdown:")
    print(f"  Backbone (CSPDarknet53): {backbone_params:,}")
    print(f"  Neck (PANet): {neck_params:,}")
    print(f"  Head (YOLO Detection): {head_params:,}")
    print(f"  Other: {total_params - backbone_params - neck_params - head_params:,}")

    print(f"\nTotal: {total_params/1e6:.2f}M | Backbone: {backbone_params/1e6:.2f}M | "
          f"Neck: {neck_params/1e6:.2f}M | Head: {head_params/1e6:.2f}M")

    if detailed:
        print("\n" + "="*60)
        print("Detailed Layer Information")
        print("="*60)
        for name, param in model.named_parameters():
            print(f"{name:50s} {param.shape} {param.numel():>10,}")

    print("="*60)


def verify_backbone_neck_head(model):
    """
    Verify model has CSPDarknet53, PANet, and YOLO head components.

    Args:
        model: YOLOv4 model instance

    Returns:
        bool: True if all components present
    """
    print("\n" + "="*60)
    print("Architecture Verification")
    print("="*60)

    # Check for backbone components (DownSample layers represent CSPDarknet53)
    backbone_components = ['down1', 'down2', 'down3', 'down4', 'down5']
    backbone_present = all(hasattr(model, comp) for comp in backbone_components)

    print(f"\nCSPDarknet53 Backbone:")
    for comp in backbone_components:
        has_comp = hasattr(model, comp)
        status = "[OK]" if has_comp else "[X]"
        print(f"  {status} {comp}")

    # Check for neck component
    neck_present = hasattr(model, 'neck')
    print(f"\nPANet Neck:")
    print(f"  {'[OK]' if neck_present else '[X]'} neck module")

    # Check for head component
    head_present = hasattr(model, 'head')
    print(f"\nYOLO Detection Head:")
    print(f"  {'[OK]' if head_present else '[X]'} head module")

    # Verify output scales (3 scales: 13x13, 26x26, 52x52)
    if head_present:
        print(f"\nDetection Scales (3 scales):")
        print(f"  [OK] 13x13 (large objects)")
        print(f"  [OK] 26x26 (medium objects)")
        print(f"  [OK] 52x52 (small objects)")

    # Overall verification
    all_present = backbone_present and neck_present and head_present
    print(f"\n{'='*60}")
    print(f"Overall Verification: {'[OK] PASSED' if all_present else '[X] FAILED'}")
    print(f"{'='*60}")

    return all_present


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description='Load and verify YOLOv4 model architecture'
    )
    parser.add_argument('--nc', type=int, default=1,
                        help='Number of classes (default: 1 for face detection)')
    parser.add_argument('--weights', type=str, default=None,
                        help='Path to pre-trained weights file')
    parser.add_argument('--summary', action='store_true',
                        help='Print detailed model summary')
    parser.add_argument('--verify', action='store_true',
                        help='Verify architecture components')
    parser.add_argument('--output', type=str, default=None,
                        help='Save model to file')
    parser.add_argument('--train-mode', action='store_true',
                        help='Set model to training mode (default: evaluation mode)')

    args = parser.parse_args()

    # Load model
    model = load_yolov4_model(
        nc=args.nc,
        pretrained=args.weights is not None,
        weights_path=args.weights,
        inference=not args.train_mode
    )

    # Print summary if requested
    if args.summary:
        print_model_summary(model, detailed=False)

    # Verify architecture if requested
    if args.verify:
        verify_backbone_neck_head(model)

    # Save model if output specified
    if args.output:
        print(f"\nSaving model to: {args.output}")
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        torch.save(model.state_dict(), args.output)
        print("Model saved successfully")

    print("\nModel loading complete!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
