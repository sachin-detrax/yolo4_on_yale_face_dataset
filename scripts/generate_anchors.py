#!/usr/bin/env python3
"""
Generate custom anchor boxes for YOLOv4 using k-means clustering.

Reads YOLO format annotations, extracts bounding box dimensions,
and generates 9 anchor boxes optimized for the dataset using
k-means clustering.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm


def calculate_iou(box1: Tuple[float, float], box2: Tuple[float, float]) -> float:
    """
    Calculate IoU between two boxes (width, height).

    Args:
        box1: tuple (width, height) normalized to [0,1]
        box2: tuple (width, height) normalized to [0,1]

    Returns:
        float: IoU score [0, 1]
    """
    w1, h1 = box1
    w2, h2 = box2

    # Intersection
    inter_w = min(w1, w2)
    inter_h = min(h1, h2)
    inter_area = inter_w * inter_h

    # Union
    union_area = w1 * h1 + w2 * h2 - inter_area

    return inter_area / union_area if union_area > 0 else 0


def evaluate_anchors(anchors: np.ndarray, bboxes: np.ndarray) -> float:
    """
    Evaluate anchor quality by computing mean IoU with nearest anchor.

    Args:
        anchors: numpy array of shape (n_anchors, 2) with (width, height) tuples
        bboxes: numpy array of shape (n_samples, 2) with (width, height) tuples

    Returns:
        float: mean IoU score
    """
    best_iou = []
    for bbox in bboxes:
        ious = [calculate_iou(tuple(bbox), tuple(anchor)) for anchor in anchors]
        best_iou.append(max(ious))
    return np.mean(best_iou)


def generate_anchors(labels_dir: str, n_anchors: int = 9, output_path: str = None,
                    random_state: int = 42, visualize: bool = False) -> Tuple[List[float], float]:
    """
    Generate anchor boxes using k-means clustering.

    Args:
        labels_dir: Path to directory containing YOLO format annotations
        n_anchors: Number of anchors to generate (default: 9 for YOLOv4)
        output_path: Path to save anchors.txt (default: <labels_dir>/../../anchors.txt)
        random_state: Random seed for reproducibility
        visualize: If True, generate visualization plots

    Returns:
        tuple: (anchors_flat, mean_iou) where anchors_flat is list of 18 numbers
    """
    labels_path = Path(labels_dir)

    if not labels_path.exists():
        print(f"Error: Labels directory not found: {labels_dir}")
        sys.exit(1)

    # Find all annotation files
    annotation_files = list(labels_path.glob("*.txt"))

    if not annotation_files:
        print(f"Error: No annotation files found in {labels_dir}")
        sys.exit(1)

    if len(annotation_files) < 10:
        print(f"Warning: Only {len(annotation_files)} annotations found. "
              f"K-means clustering works best with 10+ annotations.")

    # Extract bounding boxes (width, height) from annotations
    bboxes = []
    for ann_file in tqdm(annotation_files, desc="Reading annotations"):
        try:
            with open(ann_file, 'r') as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Parse YOLO format: class_id x_center y_center width height
                parts = line.split()
                if len(parts) != 5:
                    continue  # Skip malformed lines

                # Extract width and height (indices 3 and 4)
                width = float(parts[3])
                height = float(parts[4])

                # Validate coordinates
                if not (0.0 <= width <= 1.0) or not (0.0 <= height <= 1.0):
                    print(f"Warning: Invalid coordinates in {ann_file.name}: {width}, {height}")
                    continue

                bboxes.append((width, height))

        except Exception as e:
            print(f"Warning: Failed to read {ann_file.name}: {e}")
            continue

    if len(bboxes) == 0:
        print("Error: No valid bounding boxes found in annotations")
        sys.exit(1)

    # Convert to numpy array
    X = np.array(bboxes)

    print(f"\nExtracted {len(bboxes)} bounding boxes from {len(annotation_files)} annotation files")

    # Run K-means clustering
    print(f"Running K-means clustering with {n_anchors} anchors...")
    kmeans = KMeans(n_clusters=n_anchors, random_state=random_state, n_init='auto')
    kmeans.fit(X)

    # Extract cluster centers as anchors
    anchors = kmeans.cluster_centers_

    # Sort anchors by area (width * height) in ascending order
    anchor_areas = anchors[:, 0] * anchors[:, 1]
    sorted_idx = np.argsort(anchor_areas)
    anchors = anchors[sorted_idx]

    # Evaluate anchor quality
    mean_iou = evaluate_anchors(anchors, X)

    # Flatten anchors to list format: [w1, h1, w2, h2, ..., w9, h9]
    anchors_flat = anchors.flatten().tolist()

    # Print statistics
    print(f"\n{'='*50}")
    print(f"Anchor Generation Complete!")
    print(f"{'='*50}")
    print(f"Number of anchors: {n_anchors}")
    print(f"Mean IoU with nearest anchor: {mean_iou:.4f}")

    if mean_iou > 0.80:
        print("Anchor quality: GOOD (mean IoU > 0.80)")
    elif mean_iou > 0.70:
        print("Anchor quality: ACCEPTABLE (mean IoU > 0.70)")
    else:
        print("WARNING: Anchor quality may be suboptimal (mean IoU < 0.70)")

    print(f"\nAnchor dimensions (sorted by area):")
    for i, anchor in enumerate(anchors):
        area = anchor[0] * anchor[1]
        print(f"  Anchor {i+1}: {anchor[0]:.4f} × {anchor[1]:.4f} (area: {area:.4f})")

    # Save to file
    if output_path is None:
        # Default to <labels_dir>/../../anchors.txt
        labels_path = Path(labels_dir)
        output_path = labels_path.parent.parent / "anchors.txt"

    output_path = Path(output_path)
    anchors_str = ",".join(f"{a:.6f}" for a in anchors_flat)

    with open(output_path, 'w') as f:
        f.write(anchors_str)

    print(f"\nAnchors saved to: {output_path}")

    # Generate visualization if requested
    if visualize:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 6))

        # Plot bounding box distribution
        plt.subplot(1, 2, 1)
        plt.scatter(X[:, 0], X[:, 1], alpha=0.5, label='Ground truth boxes')
        plt.scatter(anchors[:, 0], anchors[:, 1], c='red', s=100, marker='x',
                   linewidths=3, label='Anchors')
        plt.xlabel('Width (normalized)')
        plt.ylabel('Height (normalized)')
        plt.title('Bounding Box Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot anchor areas
        plt.subplot(1, 2, 2)
        anchor_areas_sorted = anchors[:, 0] * anchors[:, 1]
        plt.bar(range(1, len(anchors) + 1), anchor_areas_sorted, color='steelblue')
        plt.xlabel('Anchor Index')
        plt.ylabel('Area (normalized)')
        plt.title('Anchor Areas (sorted)')
        plt.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        viz_path = output_path.parent / "anchor_visualization.png"
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {viz_path}")
        plt.close()

    return anchors_flat, mean_iou


def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(
        description="Generate custom anchor boxes using k-means clustering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python scripts/generate_anchors.py --labels_dir yale_face_dataset/labels/train
  python scripts/generate_anchors.py --labels_dir yale_face_dataset/labels/train --n_anchors 6
  python scripts/generate_anchors.py --labels_dir yale_face_dataset/labels/train --visualize
        """
    )

    parser.add_argument(
        '--labels_dir',
        type=str,
        default='yale_face_dataset/labels/train',
        help='Path to directory containing YOLO format annotations (default: yale_face_dataset/labels/train)'
    )

    parser.add_argument(
        '--n_anchors',
        type=int,
        default=9,
        help='Number of anchors to generate (default: 9 for YOLOv4)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save anchors.txt (default: <labels_dir>/../../anchors.txt)'
    )

    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )

    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Generate visualization plots'
    )

    args = parser.parse_args()

    # Run anchor generation
    anchors, mean_iou = generate_anchors(
        args.labels_dir,
        n_anchors=args.n_anchors,
        output_path=args.output,
        random_state=args.random_state,
        visualize=args.visualize
    )

    # Warn if anchor quality is poor
    if mean_iou < 0.70:
        print(f"\nWARNING: Mean IoU ({mean_iou:.4f}) is below recommended threshold of 0.70")
        print("Consider:")
        print("  1. Checking annotation quality (are boxes accurate?)")
        print("  2. Adjusting number of anchors (--n_anchors)")
        sys.exit(1)


if __name__ == "__main__":
    main()
