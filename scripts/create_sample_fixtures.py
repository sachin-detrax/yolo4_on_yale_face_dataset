#!/usr/bin/env python3
"""
Create sample test fixtures for validation testing.

Generates sample images, YOLO annotations, data.yaml, anchors.txt, and k_fold_splits.json.
"""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml


def create_sample_images(output_dir, num_images=10, size=(256, 256)):
    """
    Create sample grayscale images with face-like patterns.

    Args:
        output_dir: Output directory for images
        num_images: Number of images to create
        size: Image size as (width, height)

    Returns:
        List of created image file paths
    """
    images_dir = Path(output_dir) / "images" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []

    for i in range(num_images):
        # Create grayscale image with face-like pattern
        img = np.ones(size, dtype=np.uint8) * 128  # Gray background

        # Add some "face-like" features (darker/brighter regions)
        center_x, center_y = size[0] // 2, size[1] // 2

        # Face region (lighter)
        face_radius = min(size) // 3
        cv2.circle(img, (center_x, center_y), face_radius, 180, -1)

        # Eye regions (darker)
        eye_offset = face_radius // 2
        eye_radius = face_radius // 6
        cv2.circle(img, (center_x - eye_offset, center_y - eye_offset // 2), eye_radius, 100, -1)
        cv2.circle(img, (center_x + eye_offset, center_y - eye_offset // 2), eye_radius, 100, -1)

        # Nose (slightly darker)
        nose_size = face_radius // 4
        cv2.ellipse(img, (center_x, center_y + eye_offset // 2), (nose_size // 2, nose_size),
                     0, 0, 360, 150, -1)

        # Mouth (darker)
        mouth_width = face_radius
        mouth_y = center_y + eye_offset
        cv2.ellipse(img, (center_x, mouth_y), (mouth_width // 2, face_radius // 8),
                     0, 0, 180, 120, -1)

        # Add some noise for realism
        noise = np.random.randint(-20, 20, size, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Save image
        image_path = images_dir / f"sample_{i+1:02d}.png"
        cv2.imwrite(str(image_path), img)
        image_paths.append(str(image_path.name))

    return image_paths


def create_yolo_annotations(output_dir, image_paths, num_faces_per_image=1):
    """
    Create YOLO format annotations for sample images.

    Args:
        output_dir: Output directory for annotations
        image_paths: List of image file names
        num_faces_per_image: Number of faces per image (always 1 for Yale dataset)

    Returns:
        List of annotation file paths
    """
    labels_dir = Path(output_dir) / "labels" / "train"
    labels_dir.mkdir(parents=True, exist_ok=True)

    annotation_paths = []

    for img_name in image_paths:
        # Get corresponding annotation file name
        ann_name = img_name.replace('.png', '.txt')
        ann_path = labels_dir / ann_name

        # Create YOLO format annotation (class_id x_center y_center width height)
        # For simplicity, use a centered face bounding box
        class_id = 0  # Single class: face

        # Vary the box slightly for each image to add realism
        img_index = int(ann_name.split('_')[1].split('.')[0]) - 1
        offset = (img_index % 5) * 0.02

        x_center = 0.5 + offset
        y_center = 0.5 - offset
        width = 0.6 + (img_index % 3) * 0.05
        height = 0.7 + (img_index % 2) * 0.05

        # Ensure coordinates are in [0, 1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        width = max(0.0, min(1.0, width))
        height = max(0.0, min(1.0, height))

        annotation = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"

        with open(ann_path, 'w') as f:
            f.write(annotation)

        annotation_paths.append(str(ann_name))

    return annotation_paths


def create_data_yaml(output_dir):
    """
    Create sample data.yaml configuration file.

    Args:
        output_dir: Output directory for data.yaml
    """
    yaml_path = Path(output_dir) / "data.yaml"

    data = {
        'path': 'tests/fixtures/sample_yale_images',
        'train': 'images/train',
        'val': 'images/train',
        'nc': 1,
        'names': ['face']
    }

    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def create_anchors_txt(output_dir):
    """
    Create sample anchors.txt file.

    Args:
        output_dir: Output directory for anchors.txt
    """
    anchors_path = Path(output_dir) / "anchors.txt"

    # 18 comma-separated numbers (9 anchor boxes × 2 dimensions)
    # Sorted by area (ascending)
    anchors = [
        0.05, 0.10,   # Area: 0.005
        0.08, 0.12,   # Area: 0.0096
        0.10, 0.20,   # Area: 0.02
        0.12, 0.18,   # Area: 0.0216
        0.15, 0.25,   # Area: 0.0375
        0.18, 0.30,   # Area: 0.054
        0.20, 0.35,   # Area: 0.07
        0.25, 0.40,   # Area: 0.1
        0.30, 0.50    # Area: 0.15
    ]

    anchors_str = ",".join(f"{a:.2f}" for a in anchors)

    with open(anchors_path, 'w') as f:
        f.write(anchors_str)


def create_kfold_splits(output_dir, image_paths):
    """
    Create sample k_fold_splits.json file.

    Args:
        output_dir: Output directory for k_fold_splits.json
        image_paths: List of image file names
    """
    kfold_path = Path(output_dir) / "sample_k_fold_splits.json"

    # Create subject IDs (group IDs for GroupKFold)
    # 10 images, 5 subjects, 2 images per subject
    subject_ids = ['subj1', 'subj1', 'subj2', 'subj2', 'subj3',
                   'subj3', 'subj4', 'subj4', 'subj5', 'subj5']

    # Create 2 folds for quick testing
    # Fold 1: subj1, subj2 in train; subj3, subj4, subj5 in val
    fold_1 = {
        'train': [0, 1, 2, 3],  # Indices of subj1, subj2 images
        'val': [4, 5, 6, 7, 8, 9],  # Indices of subj3, subj4, subj5 images
        'train_images': [image_paths[i] for i in [0, 1, 2, 3]],
        'val_images': [image_paths[i] for i in [4, 5, 6, 7, 8, 9]]
    }

    # Fold 2: subj3, subj4, subj5 in train; subj1, subj2 in val
    fold_2 = {
        'train': [4, 5, 6, 7, 8, 9],
        'val': [0, 1, 2, 3],
        'train_images': [image_paths[i] for i in [4, 5, 6, 7, 8, 9]],
        'val_images': [image_paths[i] for i in [0, 1, 2, 3]]
    }

    splits = {
        'fold_1': fold_1,
        'fold_2': fold_2
    }

    with open(kfold_path, 'w') as f:
        json.dump(splits, f, indent=2)


def main():
    """Main function to create all sample fixtures."""
    # Define output directory
    output_dir = Path("tests/fixtures/sample_yale_images")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Creating sample test fixtures...")

    # Create sample images
    print("  Creating sample images...")
    image_paths = create_sample_images(output_dir, num_images=10)
    print(f"  Created {len(image_paths)} sample images")

    # Create YOLO annotations
    print("  Creating YOLO annotations...")
    annotation_paths = create_yolo_annotations(output_dir, image_paths)
    print(f"  Created {len(annotation_paths)} annotation files")

    # Create data.yaml
    print("  Creating sample data.yaml...")
    create_data_yaml(output_dir)
    print(f"  Created sample_data.yaml")

    # Create anchors.txt
    print("  Creating sample anchors.txt...")
    create_anchors_txt(output_dir)
    print(f"  Created sample_anchors.txt")

    # Create k_fold_splits.json
    print("  Creating sample k_fold_splits.json...")
    create_kfold_splits(output_dir, image_paths)
    print(f"  Created sample_k_fold_splits.json")

    print(f"\nAll fixtures created in: {output_dir}")
    print(f"  Images: {len(image_paths)}")
    print(f"  Annotations: {len(annotation_paths)}")
    print(f"  Config files: 3 (data.yaml, anchors.txt, k_fold_splits.json)")


if __name__ == "__main__":
    main()
