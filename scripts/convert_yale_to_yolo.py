#!/usr/bin/env python3
"""
Convert Yale Face Dataset to YOLO annotation format.

Reads PGM/PNG images from Yale dataset structure (subject folders),
converts them to PNG format, and creates YOLO format annotations with
normalized bounding box coordinates.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Tuple

import cv2
from tqdm import tqdm


def bbox_to_yolo(bbox: Tuple[int, int, int, int], img_width: int, img_height: int) -> str:
    """
    Convert absolute bounding box to YOLO normalized format.

    Args:
        bbox: tuple (x1, y1, x2, y2) in absolute pixel coordinates
        img_width: image width in pixels
        img_height: image height in pixels

    Returns:
        string: "0 center_x center_y width height\\n" (normalized to [0,1])
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    center_x = (x1 + x2) / 2.0 / img_width
    center_y = (y1 + y2) / 2.0 / img_height
    width = w / img_width
    height = h / img_height

    return f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n"


def generate_approximate_bbox(img_width: int, img_height: int) -> Tuple[int, int, int, int]:
    """
    Generate approximate bounding box for face in Yale dataset.

    Yale dataset images are centered faces. This approximation uses
    a bounding box covering 60% of image width and 70% of image height,
    centered at (0.5, 0.5).

    Args:
        img_width: image width in pixels
        img_height: image height in pixels

    Returns:
        tuple: (x1, y1, x2, y2) in absolute pixel coordinates
    """
    center_x = img_width // 2
    center_y = img_height // 2

    bbox_width = int(img_width * 0.6)
    bbox_height = int(img_height * 0.7)

    x1 = center_x - bbox_width // 2
    y1 = center_y - bbox_height // 2
    x2 = center_x + bbox_width // 2
    y2 = center_y + bbox_height // 2

    return (x1, y1, x2, y2)


def convert_yale_to_yolo(yale_dir: str, output_dir: str) -> dict:
    """
    Convert Yale Face Dataset to YOLO format.

    Args:
        yale_dir: Path to Yale Face Dataset source directory
                  (contains subject folders: subject01/, subject02/, ...)
        output_dir: Path to output directory for YOLO format dataset

    Returns:
        dict: Conversion statistics (images_converted, failures, errors)
    """
    yale_path = Path(yale_dir)
    output_path = Path(output_dir)

    # Create output directories
    images_output = output_path / "images" / "train"
    labels_output = output_path / "labels" / "train"
    images_output.mkdir(parents=True, exist_ok=True)
    labels_output.mkdir(parents=True, exist_ok=True)

    # Find all subject folders
    subject_folders = sorted([f for f in yale_path.iterdir() if f.is_dir() and f.name.startswith("subject")])

    if not subject_folders:
        print(f"Error: No subject folders found in {yale_dir}")
        print("Expected structure: yale_dir/subject01/, subject02/, ...")
        return {"images_converted": 0, "failures": 0, "errors": ["No subject folders found"]}

    print(f"Found {len(subject_folders)} subject folders")
    print(f"Output directory: {output_dir}")

    # Convert images
    images_converted = 0
    failures = 0
    errors = []

    for subject_folder in tqdm(subject_folders, desc="Converting subjects"):
        subject_name = subject_folder.name

        # Find all image files (PGM or PNG)
        image_files = []
        for ext in ['*.pgm', '*.png']:
            image_files.extend(subject_folder.glob(ext))

        if not image_files:
            warnings.warn(f"No images found in {subject_name}")
            continue

        for img_file in image_files:
            # Load image
            img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)

            if img is None:
                errors.append(f"Failed to load: {img_file}")
                failures += 1
                continue

            h, w = img.shape

            # Generate approximate bounding box
            bbox = generate_approximate_bbox(w, h)

            # Convert to YOLO format
            yolo_annotation = bbox_to_yolo(bbox, w, h)

            # Save image as PNG
            img_name = f"{subject_name}_{img_file.stem}.png"
            img_output = images_output / img_name
            cv2.imwrite(str(img_output), img)

            # Save annotation
            label_name = f"{subject_name}_{img_file.stem}.txt"
            label_output = labels_output / label_name
            with open(label_output, 'w') as f:
                f.write(yolo_annotation)

            images_converted += 1

    # Print summary
    print(f"\n{'='*50}")
    print(f"Conversion complete!")
    print(f"{'='*50}")
    print(f"Images converted: {images_converted}")
    print(f"Failures: {failures}")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for error in errors[:10]:  # Show first 10 errors
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more errors")

    return {
        "images_converted": images_converted,
        "failures": failures,
        "errors": errors
    }


def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(
        description="Convert Yale Face Dataset to YOLO format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python scripts/convert_yale_to_yolo.py --yale_dir /path/to/yale --output_dir yale_face_dataset
  python scripts/convert_yale_to_yolo.py  # Uses current directory as yale_dir
        """
    )

    parser.add_argument(
        '--yale_dir',
        type=str,
        default='.',
        help='Path to Yale Face Dataset source directory (default: current directory)'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='yale_face_dataset',
        help='Path to output directory for YOLO format dataset (default: yale_face_dataset)'
    )

    args = parser.parse_args()

    # Check if yale_dir exists
    if not os.path.exists(args.yale_dir):
        print(f"Error: Yale dataset directory not found: {args.yale_dir}")
        sys.exit(1)

    # Run conversion
    stats = convert_yale_to_yolo(args.yale_dir, args.output_dir)

    # Exit with error if conversion failed
    if stats["images_converted"] == 0:
        print("\nError: No images were converted successfully")
        sys.exit(1)


if __name__ == "__main__":
    import warnings
    main()
