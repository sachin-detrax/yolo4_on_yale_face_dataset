"""
Detection overlay visualization for YOLOv4 face detection results.

Draws bounding boxes with confidence scores on images and creates
grid layouts for batch visualization. Input images are never mutated.

Exports:
    draw_detections: Annotate image with bounding boxes and confidence text
    save_detection_grid: Create grid layout of multiple annotated images

Requirements: INF-06
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw_detections(
    image: np.ndarray,
    detections: List[Dict],
    class_names: Optional[List[str]] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw bounding boxes and confidence labels on an image copy.

    Creates a new copy of the input image (immutability guarantee) and
    draws rectangles and text labels for each detection. Line thickness
    scales with image dimensions for consistent appearance.

    Args:
        image: BGR image as numpy array (H, W, 3)
        detections: List of detection dicts with keys:
            - bbox: [x1, y1, x2, y2] absolute pixel coordinates
            - confidence: float detection score
            - class_id: int class identifier
        class_names: Optional list mapping class_id to name (default ["face"])
        color: BGR tuple for box color (default green)

    Returns:
        New numpy array with annotations drawn (original is unchanged)

    Example:
        >>> img = cv2.imread("test.png")
        >>> dets = [{"bbox": [10, 10, 100, 100], "confidence": 0.95, "class_id": 0}]
        >>> annotated = draw_detections(img, dets)
        >>> cv2.imwrite("annotated.png", annotated)
    """
    if class_names is None:
        class_names = ["face"]

    annotated = np.copy(image)
    h, w = annotated.shape[:2]

    # Scale line thickness with image size
    thickness = max(1, int(0.6 * (h + w) / 600))
    font_scale = 0.6
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
        confidence = det["confidence"]
        class_id = det["class_id"]

        class_name = class_names[class_id] if class_id < len(class_names) else "face"
        label = f"{class_name}: {confidence:.2f}"

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        # Draw label background
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        bg_y1 = max(0, y1 - text_h - baseline - 4)
        bg_y2 = y1
        cv2.rectangle(annotated, (x1, bg_y1), (x1 + text_w + 4, bg_y2), color, cv2.FILLED)

        # Draw label text
        text_color = (0, 0, 0) if sum(color) > 384 else (255, 255, 255)
        cv2.putText(
            annotated, label,
            (x1 + 2, y1 - baseline - 2),
            font, font_scale, text_color, thickness,
        )

    return annotated


def save_detection_grid(
    images_with_detections: List[Tuple[np.ndarray, List[Dict]]],
    output_path: str,
    grid_cols: int = 3,
    figsize: Tuple[int, int] = (15, 10),
) -> plt.Figure:
    """Create a grid layout of annotated detection images.

    Takes pairs of (image_bgr, detections) and renders each with
    draw_detections() in a matplotlib grid. Empty detection lists
    get a "No detections" text overlay.

    Args:
        images_with_detections: List of (image_bgr, detections) tuples
        output_path: File path for saved PNG
        grid_cols: Number of columns in grid layout (default 3)
        figsize: Figure size as (width, height) in inches

    Returns:
        matplotlib Figure object

    Example:
        >>> pairs = [(img1, dets1), (img2, dets2)]
        >>> fig = save_detection_grid(pairs, "output/grid.png")
    """
    n_images = len(images_with_detections)
    grid_rows = max(1, math.ceil(n_images / grid_cols))

    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=figsize)

    # Normalize axes to 2D array for consistent indexing
    if grid_rows == 1 and grid_cols == 1:
        axes = np.array([[axes]])
    elif grid_rows == 1:
        axes = axes[np.newaxis, :]
    elif grid_cols == 1:
        axes = axes[:, np.newaxis]

    for idx in range(grid_rows * grid_cols):
        row = idx // grid_cols
        col = idx % grid_cols
        ax = axes[row, col]

        if idx < n_images:
            image_bgr, detections = images_with_detections[idx]
            annotated = draw_detections(image_bgr, detections)
            # Convert BGR to RGB for matplotlib
            image_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            ax.imshow(image_rgb)

            if len(detections) == 0:
                ax.text(
                    0.5, 0.5, "No detections",
                    transform=ax.transAxes,
                    ha="center", va="center",
                    fontsize=14, color="red",
                    fontweight="bold",
                )

            ax.set_title(f"Image {idx + 1} ({len(detections)} detections)", fontsize=10)
        else:
            ax.set_visible(False)

        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize detection results on images")
    parser.add_argument(
        "--images",
        nargs="+",
        required=True,
        help="Paths to input images",
    )
    parser.add_argument(
        "--detections-json",
        type=str,
        required=True,
        help="Path to JSON file with detection results (list of lists)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output image path",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Create grid layout instead of single annotated image",
    )
    args = parser.parse_args()

    with open(args.detections_json, "r") as f:
        all_detections = json.load(f)

    if args.grid:
        pairs = []
        for img_path, dets in zip(args.images, all_detections):
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"Could not read image: {img_path}")
            pairs.append((img, dets))
        save_detection_grid(pairs, args.output)
    else:
        img = cv2.imread(args.images[0])
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.images[0]}")
        annotated = draw_detections(img, all_detections[0] if isinstance(all_detections[0], list) else all_detections)
        cv2.imwrite(args.output, annotated)

    print(f"Detection visualization saved to {args.output}")
