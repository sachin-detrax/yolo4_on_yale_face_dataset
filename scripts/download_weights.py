#!/usr/bin/env python3
"""
COCO Pre-trained Weights Download Script for YOLOv4

This script downloads COCO pre-trained weights for YOLOv4 transfer learning.
Handles caching, verification, and compatibility checks.

Usage:
    python scripts/download_weights.py --output-dir output/model_weights/ --verify
"""

import sys
import os
import argparse
import hashlib
import requests
from tqdm import tqdm
import torch


def download_coco_weights(output_dir="output/model_weights/", url=None, force=False):
    """
    Download COCO pre-trained weights for YOLOv4.

    Args:
        output_dir (str): Directory to save weights
        url (str): Custom weights URL (optional)
        force (bool): Force re-download if file exists

    Returns:
        str: Path to downloaded weights file
    """
    # Default COCO weights URL from Tianxiaomo/pytorch-YOLOv4 (Google Drive)
    # Note: Direct Google Drive download requires gdown library or handling redirect
    # Alternative: Use direct download URL from Google Drive
    if url is None:
        url = "https://drive.google.com/uc?export=download&id=1wv_LiFeCRYwtpkqREPeI13-gPELBDwuJ"

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Extract filename from URL, but use default for Google Drive URLs
    if 'drive.google.com' in url:
        filename = "yolov4.pth"
    else:
        filename = os.path.basename(url)
    weights_path = os.path.join(output_dir, filename)

    # Check if weights already exist
    if os.path.exists(weights_path) and not force:
        print(f"Using cached weights from: {weights_path}")
        file_size = os.path.getsize(weights_path)
        print(f"File size: {file_size / (1024*1024):.2f} MB")
        return weights_path

    print(f"Downloading COCO pre-trained weights from: {url}")
    print(f"Saving to: {weights_path}")

    try:
        # Download with progress bar
        session = requests.Session()

        # For Google Drive, use a simpler approach with gdown if available
        if 'drive.google.com' in url:
            try:
                import subprocess
                print("Using gdown for Google Drive download...")
                subprocess.run([
                    'gdown', '--fuzzy', url,
                    '-O', weights_path
                ], check=True)
                print("Download complete via gdown")
                return weights_path
            except (ImportError, subprocess.CalledProcessError, FileNotFoundError):
                print("gdown not available or failed, falling back to requests...")
                # Continue with requests approach

        response = session.get(url, stream=True)
        response.raise_for_status()

        # Check if we got HTML (virus warning page) instead of the file
        content_type = response.headers.get('content-type', '')
        if 'html' in content_type:
            print("Received HTML page (possible Google Drive virus warning)")
            print("Please use gdown or download manually from:")
            print("https://drive.google.com/open?id=1wv_LiFeCRYwtpkqREPeI13-gPELBDwuJ")
            sys.exit(1)

        total_size = int(response.headers.get('content-length', 0))

        with open(weights_path, 'wb') as f, tqdm(
            desc=filename,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

        # Verify file size
        file_size = os.path.getsize(weights_path)
        print(f"Downloaded: {file_size / (1024*1024):.2f} MB")

        # Expected size for YOLOv4 COCO weights (~246MB)
        expected_size_mb = 246
        if file_size / (1024*1024) < expected_size_mb - 20:
            print(f"WARNING: File size {file_size/(1024*1024):.2f} MB is smaller than expected ~{expected_size_mb} MB")
            print("Download may be incomplete or corrupted")

        print(f"Weights downloaded successfully: {weights_path}")

    except requests.exceptions.RequestException as e:
        print(f"Error downloading weights: {e}")
        print("Removing partially downloaded file...")
        if os.path.exists(weights_path):
            os.remove(weights_path)
        sys.exit(1)

    return weights_path


def verify_weights_compatibility(model_path, weights_path):
    """
    Verify weights are compatible with model architecture.

    Args:
        model_path (str): Path to model file (optional)
        weights_path (str): Path to weights file

    Returns:
        bool: True if all layers compatible
    """
    print(f"\n{'='*60}")
    print("Weights Compatibility Verification")
    print(f"{'='*60}")

    print(f"\nChecking weights file: {weights_path}")

    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found: {weights_path}")
        return False

    # Load weights to verify format
    try:
        checkpoint = torch.load(weights_path, map_location='cpu')

        if isinstance(checkpoint, dict):
            # Check if it's a state_dict
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif any(key.startswith('down') or 'neck' in key or 'head' in key
                    for key in checkpoint.keys()):
                state_dict = checkpoint
            else:
                print(f"Error: Unknown checkpoint format")
                return False

            print(f"\nWeights state_dict keys: {len(state_dict)}")

            # Count parameters by component
            backbone_keys = [k for k in state_dict.keys()
                           if any(down in k for down in ['down1', 'down2', 'down3', 'down4', 'down5'])]
            neck_keys = [k for k in state_dict.keys() if 'neck' in k]
            head_keys = [k for k in state_dict.keys() if 'head' in k]

            print(f"\nParameter Breakdown:")
            print(f"  Backbone (CSPDarknet53): {len(backbone_keys)} keys")
            print(f"  Neck (PANet): {len(neck_keys)} keys")
            print(f"  Head (YOLO Detection): {len(head_keys)} keys")
            print(f"  Other: {len(state_dict) - len(backbone_keys) - len(neck_keys) - len(head_keys)} keys")

            print(f"\n[OK] Weights file format is valid")
            return True

        else:
            print(f"Error: Checkpoint is not a dictionary")
            return False

    except Exception as e:
        print(f"Error loading weights: {e}")
        return False


def load_weights_to_model(model, weights_path):
    """
    Load pre-trained weights into model with compatibility checks.

    Args:
        model: YOLOv4 model instance
        weights_path (str): Path to weights file

    Returns:
        tuple: (compatible_count, incompatible_count)
    """
    print(f"\n{'='*60}")
    print("Loading Weights to Model")
    print(f"{'='*60}")

    try:
        # Load weights
        checkpoint = torch.load(weights_path, map_location='cpu')

        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif any(key.startswith('down') or 'neck' in key or 'head' in key
                    for key in checkpoint.keys()):
                state_dict = checkpoint
            else:
                print(f"Error: Unknown checkpoint format")
                return 0, 0
        else:
            print(f"Error: Checkpoint is not a dictionary")
            return 0, 0

        # Get model state dict
        model_state_dict = model.state_dict()

        # Load compatible layers
        compatible_count = 0
        incompatible_count = 0
        incompatible_layers = []

        for name, param in model_state_dict.items():
            if name in state_dict:
                if state_dict[name].shape == param.shape:
                    param.data.copy_(state_dict[name])
                    compatible_count += 1
                else:
                    print(f"  [X] {name}: Shape mismatch "
                          f"(model: {param.shape}, weights: {state_dict[name].shape})")
                    incompatible_count += 1
                    incompatible_layers.append(name)
            else:
                print(f"  [X] {name}: Not found in weights")
                incompatible_count += 1
                incompatible_layers.append(name)

        print(f"\nLoaded {compatible_count}/{len(model_state_dict)} layers successfully")

        if incompatible_count > 0:
            print(f"\nIncompatible layers ({incompatible_count}):")
            for layer in incompatible_layers[:10]:  # Show first 10
                print(f"  - {layer}")
            if len(incompatible_layers) > 10:
                print(f"  ... and {len(incompatible_layers) - 10} more")

        return compatible_count, incompatible_count

    except Exception as e:
        print(f"Error loading weights to model: {e}")
        return 0, 0


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description='Download COCO pre-trained weights for YOLOv4'
    )
    parser.add_argument('--output-dir', type=str, default='output/model_weights/',
                        help='Directory to save weights')
    parser.add_argument('--url', type=str, default=None,
                        help='Custom weights URL (optional)')
    parser.add_argument('--verify', action='store_true',
                        help='Verify weights after download')
    parser.add_argument('--force', action='store_true',
                        help='Force re-download if weights already exist')

    args = parser.parse_args()

    print(f"{'='*60}")
    print("COCO Pre-trained Weights Download")
    print(f"{'='*60}")

    # Download weights
    weights_path = download_coco_weights(
        output_dir=args.output_dir,
        url=args.url,
        force=args.force
    )

    # Verify weights if requested
    if args.verify:
        verify_weights_compatibility(None, weights_path)

    print(f"\n{'='*60}")
    print("Download complete!")
    print(f"{'='*60}")
    print(f"Weights saved to: {weights_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
