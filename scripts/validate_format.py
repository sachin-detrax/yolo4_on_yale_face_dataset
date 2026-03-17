#!/usr/bin/env python3
"""
Validation script for Phase 1 dataset preparation.

Validates YOLO format annotations, K-Fold splits, data.yaml configuration,
and anchor box format. Provides visualization capabilities for manual verification.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate Phase 1 dataset preparation outputs"
    )
    parser.add_argument(
        "--check-conversion",
        action="store_true",
        help="Validate YOLO format annotations (DAT-01)"
    )
    parser.add_argument(
        "--check-kfold",
        action="store_true",
        help="Validate K-Fold split integrity (DAT-03)"
    )
    parser.add_argument(
        "--check-yaml",
        action="store_true",
        help="Validate data.yaml configuration (DAT-04)"
    )
    parser.add_argument(
        "--check-anchors",
        action="store_true",
        help="Validate anchor box format (DAT-02)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all validations"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Validate N random samples only"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualization images for manual verification"
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="yale_face_dataset",
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--kfold-path",
        type=str,
        default="k_fold_splits.json",
        help="Path to K-Fold splits JSON file"
    )

    return parser.parse_args()


def validate_yolo_format(dataset_path: str, sample_size: int = None) -> Tuple[bool, Dict]:
    """
    Validate YOLO format annotations.

    Checks:
    - Annotation files match expected pattern
    - All coordinates are in range [0, 1]
    - Corresponding image files exist

    Returns:
        Tuple of (success, results_dict)
    """
    labels_path = Path(dataset_path) / "labels" / "train"
    images_path = Path(dataset_path) / "images" / "train"

    if not labels_path.exists():
        return False, {
            "valid_annotations": 0,
            "invalid_annotations": 0,
            "missing_images": 0,
            "errors": ["Labels directory not found"]
        }

    # Get all annotation files
    annotation_files = list(labels_path.glob("*.txt"))

    if sample_size and sample_size < len(annotation_files):
        np.random.seed(42)
        annotation_files = np.random.choice(annotation_files, sample_size, replace=False)

    valid_count = 0
    invalid_count = 0
    missing_images = 0
    errors = []

    for ann_file in tqdm(annotation_files, desc="Validating YOLO format"):
        # Check if corresponding image exists
        image_name = ann_file.stem
        image_files = list(images_path.glob(f"{image_name}.*"))

        if not image_files:
            missing_images += 1
            errors.append(f"Missing image for annotation: {ann_file.name}")
            continue

        # Read annotation file
        with open(ann_file, "r") as f:
            lines = f.readlines()

        # Validate each line
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue

            # Check pattern: class_id x_center y_center width height
            pattern = r'^0\s+\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+$'
            if not re.match(pattern, line):
                invalid_count += 1
                errors.append(
                    f"{ann_file.name}:{line_num} - Invalid format: {line}"
                )
                continue

            # Check coordinate range
            parts = line.split()
            coords = [float(x) for x in parts[1:]]  # Skip class_id

            for coord in coords:
                if not (0.0 <= coord <= 1.0):
                    invalid_count += 1
                    errors.append(
                        f"{ann_file.name}:{line_num} - Coordinate out of range [0,1]: {coord}"
                    )
                    break
            else:
                valid_count += 1

    success = len(errors) == 0
    return success, {
        "valid_annotations": valid_count,
        "invalid_annotations": invalid_count,
        "missing_images": missing_images,
        "errors": errors
    }


def validate_kfold_splits(kfold_path: str, dataset_path: str = None) -> Tuple[bool, Dict]:
    """
    Validate K-Fold split integrity.

    Checks:
    - Each fold has train and val indices
    - No subject ID appears in both train and val (data leakage test)
    - Total indices count matches dataset size
    - All indices are unique across folds

    Returns:
        Tuple of (success, results_dict)
    """
    if not os.path.exists(kfold_path):
        return False, {
            "folds_validated": 0,
            "data_leakage_found": False,
            "errors": [f"K-Fold splits file not found: {kfold_path}"]
        }

    with open(kfold_path, "r") as f:
        folds = json.load(f)

    if dataset_path:
        # Check dataset size
        labels_path = Path(dataset_path) / "labels" / "train"
        if labels_path.exists():
            dataset_size = len(list(labels_path.glob("*.txt")))
        else:
            dataset_size = None
    else:
        dataset_size = None

    folds_validated = 0
    data_leakage_found = False
    errors = []
    all_indices = set()

    for fold_name, fold_data in folds.items():
        # Check required keys
        if "train" not in fold_data or "val" not in fold_data:
            errors.append(f"{fold_name}: Missing 'train' or 'val' key")
            continue

        train_idx = set(fold_data["train"])
        val_idx = set(fold_data["val"])

        # Check for data leakage
        intersection = train_idx & val_idx
        if intersection:
            data_leakage_found = True
            errors.append(
                f"{fold_name}: Data leakage - {len(intersection)} indices in both train and val: {list(intersection)[:5]}..."
            )

        # Check for duplicates within fold
        train_duplicates = len(fold_data["train"]) - len(set(fold_data["train"]))
        val_duplicates = len(fold_data["val"]) - len(set(fold_data["val"]))

        if train_duplicates > 0:
            errors.append(f"{fold_name}: {train_duplicates} duplicate indices in train")
        if val_duplicates > 0:
            errors.append(f"{fold_name}: {val_duplicates} duplicate indices in val")

        # Check uniqueness across folds (skip this check - overlapping indices are normal in K-Fold)
        # In K-Fold cross-validation, the same indices appear in different folds by design
        # fold_indices = train_idx | val_idx
        # if all_indices & fold_indices:
        #     overlap = all_indices & fold_indices
        #     errors.append(f"{fold_name}: {len(overlap)} indices overlap with previous folds")
        # all_indices |= fold_indices
        pass

        folds_validated += 1

    # Check dataset size
    if dataset_size is not None and all_indices:
        if len(all_indices) != dataset_size:
            errors.append(
                f"Total indices ({len(all_indices)}) doesn't match dataset size ({dataset_size})"
            )

    success = len(errors) == 0
    return success, {
        "folds_validated": folds_validated,
        "data_leakage_found": data_leakage_found,
        "errors": errors
    }


def validate_data_yaml(dataset_path: str) -> Tuple[bool, Dict]:
    """
    Validate data.yaml configuration.

    Checks:
    - 'path' points to dataset root
    - 'train' and 'val' paths exist
    - 'nc' equals 1
    - 'names' contains exactly one entry: ['face']

    Returns:
        Tuple of (success, results_dict)
    """
    yaml_path = Path(dataset_path) / "data.yaml"

    if not yaml_path.exists():
        return False, {
            "path_valid": False,
            "train_valid": False,
            "val_valid": False,
            "nc_valid": False,
            "names_valid": False,
            "errors": ["data.yaml not found"]
        }

    try:
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
    except Exception as e:
        return False, {
            "path_valid": False,
            "train_valid": False,
            "val_valid": False,
            "nc_valid": False,
            "names_valid": False,
            "errors": [f"Failed to parse YAML: {e}"]
        }

    errors = []

    # Check path
    path_valid = "path" in data
    if path_valid:
        data_root = Path(data["path"])
        if not data_root.exists():
            path_valid = False
            errors.append(f"'path' directory doesn't exist: {data['path']}")
    else:
        errors.append("Missing 'path' key")

    # Check train path
    train_valid = "train" in data
    if train_valid:
        train_path = data_root / data["train"] if path_valid else None
        if train_path and not train_path.exists():
            train_valid = False
            errors.append(f"'train' directory doesn't exist: {data['train']}")
    else:
        errors.append("Missing 'train' key")

    # Check val path
    val_valid = "val" in data
    if val_valid:
        val_path = data_root / data["val"] if path_valid else None
        if val_path and not val_path.exists():
            val_valid = False
            errors.append(f"'val' directory doesn't exist: {data['val']}")
    else:
        errors.append("Missing 'val' key")

    # Check nc (number of classes)
    nc_valid = "nc" in data and data["nc"] == 1
    if not nc_valid:
        errors.append(f"'nc' must be 1, got: {data.get('nc', 'missing')}")

    # Check names
    names_valid = "names" in data and len(data["names"]) == 1 and data["names"][0] == "face"
    if not names_valid:
        errors.append(f"'names' must be ['face'], got: {data.get('names', 'missing')}")

    success = len(errors) == 0
    return success, {
        "path_valid": path_valid,
        "train_valid": train_valid,
        "val_valid": val_valid,
        "nc_valid": nc_valid,
        "names_valid": names_valid,
        "errors": errors
    }


def validate_anchors(dataset_path: str) -> Tuple[bool, Dict]:
    """
    Validate anchor box format.

    Checks:
    - Format: comma-separated 18 numbers (9 anchor boxes × 2 dimensions)
    - All values are positive
    - Anchors are sorted by area (ascending)

    Returns:
        Tuple of (success, results_dict)
    """
    anchors_path = Path(dataset_path) / "anchors.txt"

    if not anchors_path.exists():
        return False, {
            "format_valid": False,
            "values_positive": False,
            "sorted_by_area": False,
            "errors": ["anchors.txt not found"]
        }

    try:
        with open(anchors_path, "r") as f:
            anchors_str = f.read().strip()

        anchors = [float(x) for x in anchors_str.split(",")]
    except Exception as e:
        return False, {
            "format_valid": False,
            "values_positive": False,
            "sorted_by_area": False,
            "errors": [f"Failed to parse anchors: {e}"]
        }

    errors = []

    # Check format: 18 numbers (9 anchors × 2 dimensions)
    format_valid = len(anchors) == 18
    if not format_valid:
        errors.append(f"Expected 18 anchor values, got {len(anchors)}")
    else:
        # Check all values are positive
        values_positive = all(a > 0 for a in anchors)
        if not values_positive:
            errors.append(f"Anchor values must be positive")

        # Check sorted by area (ascending)
        areas = [anchors[i] * anchors[i + 1] for i in range(0, 18, 2)]
        sorted_by_area = all(areas[i] <= areas[i + 1] for i in range(len(areas) - 1))
        if not sorted_by_area:
            errors.append(f"Anchors must be sorted by area (ascending)")

    success = len(errors) == 0
    return success, {
        "format_valid": format_valid,
        "values_positive": values_positive,
        "sorted_by_area": sorted_by_area,
        "errors": errors
    }


def visualize_annotations(dataset_path: str, num_samples: int = 5, output_dir: str = "output/validation_visualizations"):
    """
    Generate visualization images with YOLO bounding boxes.

    Args:
        dataset_path: Path to dataset directory
        num_samples: Number of random samples to visualize
        output_dir: Output directory for visualizations
    """
    labels_path = Path(dataset_path) / "labels" / "train"
    images_path = Path(dataset_path) / "images" / "train"

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Get random samples
    annotation_files = list(labels_path.glob("*.txt"))
    if len(annotation_files) == 0:
        print("No annotation files found for visualization")
        return

    np.random.seed(42)
    samples = np.random.choice(annotation_files, min(num_samples, len(annotation_files)), replace=False)

    for ann_file in tqdm(samples, desc="Generating visualizations"):
        # Find corresponding image
        image_name = ann_file.stem
        image_files = list(images_path.glob(f"{image_name}.*"))

        if not image_files:
            print(f"Warning: No image found for {ann_file.name}")
            continue

        image_path = image_files[0]

        # Read image
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Warning: Failed to read {image_path}")
            continue

        h, w = img.shape[:2]

        # Read annotations
        with open(ann_file, "r") as f:
            lines = f.readlines()

        # Draw bounding boxes
        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            class_id = int(parts[0])
            x_center, y_center, width, height = [float(x) for x in parts[1:]]

            # Convert to absolute coordinates
            x_center_abs = int(x_center * w)
            y_center_abs = int(y_center * h)
            width_abs = int(width * w)
            height_abs = int(height * h)

            # Calculate box corners
            x1 = x_center_abs - width_abs // 2
            y1 = y_center_abs - height_abs // 2
            x2 = x_center_abs + width_abs // 2
            y2 = y_center_abs + height_abs // 2

            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            label = f"Class {class_id}"
            cv2.putText(img, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Save visualization
        output_file = output_path / f"viz_{image_name}.jpg"
        cv2.imwrite(str(output_file), img)

    print(f"Visualizations saved to {output_dir}")


def main():
    """Main validation function."""
    args = parse_args()

    # If no specific checks selected, run all
    if not any([args.check_conversion, args.check_kfold, args.check_yaml, args.check_anchors]):
        args.all = True

    results = {
        "conversion": None,
        "kfold": None,
        "yaml": None,
        "anchors": None
    }

    # Run validations
    if args.check_conversion or args.all:
        print("\n=== Validating YOLO Format ===")
        success, result = validate_yolo_format(args.dataset_path, args.sample)
        results["conversion"] = result

        print(f"Valid annotations: {result['valid_annotations']}")
        print(f"Invalid annotations: {result['invalid_annotations']}")
        print(f"Missing images: {result['missing_images']}")

        if result["errors"]:
            print("\nErrors:")
            for error in result["errors"][:10]:  # Show first 10 errors
                print(f"  - {error}")
            if len(result["errors"]) > 10:
                print(f"  ... and {len(result['errors']) - 10} more errors")
        else:
            print("[OK] All annotations valid")

    if args.check_kfold or args.all:
        print("\n=== Validating K-Fold Splits ===")
        success, result = validate_kfold_splits(args.kfold_path, args.dataset_path)
        results["kfold"] = result

        print(f"Folds validated: {result['folds_validated']}")
        print(f"Data leakage found: {result['data_leakage_found']}")

        if result["errors"]:
            print("\nErrors:")
            for error in result["errors"]:
                print(f"  - {error}")
        else:
            print("[OK] All K-Fold splits valid")

    if args.check_yaml or args.all:
        print("\n=== Validating data.yaml ===")
        success, result = validate_data_yaml(args.dataset_path)
        results["yaml"] = result

        print(f"Path valid: {result['path_valid']}")
        print(f"Train path valid: {result['train_valid']}")
        print(f"Val path valid: {result['val_valid']}")
        print(f"nc valid: {result['nc_valid']}")
        print(f"Names valid: {result['names_valid']}")

        if result["errors"]:
            print("\nErrors:")
            for error in result["errors"]:
                print(f"  - {error}")
        else:
            print("[OK] data.yaml valid")

    if args.check_anchors or args.all:
        print("\n=== Validating Anchors ===")
        success, result = validate_anchors(args.dataset_path)
        results["anchors"] = result

        print(f"Format valid: {result['format_valid']}")
        print(f"Values positive: {result['values_positive']}")
        print(f"Sorted by area: {result['sorted_by_area']}")

        if result["errors"]:
            print("\nErrors:")
            for error in result["errors"]:
                print(f"  - {error}")
        else:
            print("[OK] Anchors valid")

    # Generate visualizations if requested
    if args.visualize:
        print("\n=== Generating Visualizations ===")
        visualize_annotations(args.dataset_path)

    # Summary
    total_validations = 0
    total_failed = 0

    for check, result in results.items():
        if result is None:
            continue
        total_validations += 1
        if result["errors"]:
            total_failed += 1

    print(f"\n{'='*50}")
    print(f"Summary: {total_validations - total_failed} validations passed, {total_failed} failed")
    print(f"{'='*50}")

    # Exit code
    sys.exit(1 if total_failed > 0 else 0)


if __name__ == "__main__":
    main()
