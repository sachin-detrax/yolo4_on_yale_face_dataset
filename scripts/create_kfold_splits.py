#!/usr/bin/env python3
"""
K-Fold cross-validation splitting with subject-level stratification for YOLO dataset.

This script creates K-Fold cross-validation splits for YOLO datasets, ensuring
that all images from the same subject stay within the same fold to prevent
data leakage. It saves split indices to JSON for reproducibility and can
create validation directories for specific folds.
"""

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import GroupKFold


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create K-Fold cross-validation splits with subject-level stratification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create 5-fold splits
  python scripts/create_kfold_splits.py --dataset_dir yale_face_dataset

  # Create 10-fold splits
  python scripts/create_kfold_splits.py --dataset_dir yale_face_dataset --n_splits 10

  # Create validation directories for fold 1
  python scripts/create_kfold_splits.py --dataset_dir yale_face_dataset --split_fold 1

  # Validate splits for data leakage
  python scripts/create_kfold_splits.py --dataset_dir yale_face_dataset --validate
        """
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="yale_face_dataset",
        help="Path to YOLO dataset directory (default: yale_face_dataset)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="yale_face_dataset",
        help="Path to save split configuration (default: same as dataset_dir)"
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of folds (default: 5)"
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--split_fold",
        type=int,
        default=None,
        help="Create validation directories for specific fold (1-indexed)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate splits for data leakage"
    )
    parser.add_argument(
        "--splits_file",
        type=str,
        default="k_fold_splits.json",
        help="Name of K-Fold splits JSON file (default: k_fold_splits.json)"
    )

    return parser.parse_args()


def create_kfold_splits(
    dataset_dir: str,
    output_dir: str,
    n_splits: int = 5,
    random_state: int = 42,
    splits_file: str = "k_fold_splits.json"
) -> Dict[str, Dict]:
    """
    Create K-Fold splits with subject-level stratification.

    Args:
        dataset_dir: Path to YOLO dataset (yale_face_dataset/)
        output_dir: Path to save split configuration
        n_splits: Number of folds (5 or 10)
        random_state: Seed for reproducibility
        splits_file: Name of splits JSON file

    Returns:
        dict: K-Fold splits mapping fold number to train/val indices

    Raises:
        AssertionError: If data leakage is detected or validation fails
        FileNotFoundError: If dataset directories don't exist
    """
    # Get all image paths
    images_dir = os.path.join(dataset_dir, 'images', 'train')

    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    image_paths = sorted(glob.glob(os.path.join(images_dir, '*.png')))

    if len(image_paths) == 0:
        raise FileNotFoundError(f"No images found in {images_dir}")

    # Extract subject IDs from filenames
    # Yale format: subject01.centerlight.png -> subject01
    # Generic format: any filename with .png extension
    subject_ids = []
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        # Try to extract subject ID (handles various naming conventions)
        # Common patterns: subject01.*, person01.*, s01.*, or use full filename
        if '.' in filename:
            base_name = filename.split('.')[0]
            # If base name contains numbers, use that as subject ID
            if any(c.isdigit() for c in base_name):
                # Extract the numeric part or use the whole base name
                subject_id = base_name
            else:
                subject_id = base_name
        else:
            subject_id = filename

        subject_ids.append(subject_id)

    # Verify inputs
    assert len(image_paths) == len(subject_ids), "image_paths and subject_ids must have same length"
    assert len(image_paths) > 0, "No images found in dataset"

    print(f"Found {len(image_paths)} images with {len(set(subject_ids))} unique subjects")

    # Create GroupKFold splitter
    group_kfold = GroupKFold(n_splits=n_splits)

    splits = {}
    data_leakage_folds = []

    for fold, (train_idx, val_idx) in enumerate(group_kfold.split(image_paths, groups=subject_ids)):
        fold_num = fold + 1  # Use 1-indexed fold numbers

        # Extract train/val subject sets
        train_subjects = [subject_ids[i] for i in train_idx]
        val_subjects = [subject_ids[i] for i in val_idx]
        train_subjects_set = set(train_subjects)
        val_subjects_set = set(val_subjects)

        # Verify no data leakage
        overlap = train_subjects_set.intersection(val_subjects_set)
        if len(overlap) > 0:
            data_leakage_folds.append(fold_num)
            print(f"WARNING: Data leakage detected in fold {fold_num}: {overlap}")
            assert len(overlap) == 0, f"Data leakage detected in fold {fold_num}: {overlap}"

        splits[f'fold_{fold_num}'] = {
            'train': train_idx.tolist(),
            'val': val_idx.tolist(),
            'train_images': [image_paths[i] for i in train_idx],
            'val_images': [image_paths[i] for i in val_idx],
            'train_subjects': list(train_subjects_set),
            'val_subjects': list(val_subjects_set),
            'n_train': len(train_idx),
            'n_val': len(val_idx)
        }

        print(f"Fold {fold_num}: Train={len(train_idx)} ({len(train_subjects_set)} subjects), "
              f"Val={len(val_idx)} ({len(val_subjects_set)} subjects)")

    if data_leakage_folds:
        raise ValueError(f"Data leakage detected in folds: {data_leakage_folds}")

    # Save to JSON for reproducibility
    os.makedirs(output_dir, exist_ok=True)
    splits_path = os.path.join(output_dir, splits_file)

    with open(splits_path, 'w') as f:
        json.dump(splits, f, indent=2)

    print(f"\nCreated {n_splits}-fold splits saved to: {splits_path}")
    print(f"Summary: Total images={len(image_paths)}, Splits={n_splits}, "
          f"Train per fold~{int(len(image_paths) * (n_splits-1) / n_splits)}, "
          f"Val per fold~{int(len(image_paths) / n_splits)}")

    return splits


def split_dataset(
    dataset_dir: str,
    fold_num: int,
    splits_file: str = "k_fold_splits.json"
) -> Tuple[int, int]:
    """
    Split dataset for a specific fold by moving validation images to val directories.

    Args:
        dataset_dir: Path to YOLO dataset (yale_face_dataset/)
        fold_num: Fold number (1-indexed)
        splits_file: Name of K-Fold splits JSON file

    Returns:
        Tuple of (n_train, n_val) images

    Raises:
        FileNotFoundError: If splits file doesn't exist
        KeyError: If fold number not found
    """
    # Load K-Fold splits
    splits_path = os.path.join(dataset_dir, splits_file)

    if not os.path.exists(splits_path):
        raise FileNotFoundError(f"K-Fold splits file not found: {splits_path}")

    with open(splits_path, 'r') as f:
        splits = json.load(f)

    fold_key = f'fold_{fold_num}'
    if fold_key not in splits:
        raise KeyError(f"Fold {fold_num} not found in splits. Available folds: {list(splits.keys())}")

    fold_data = splits[fold_key]

    # Create val directories
    val_images_dir = os.path.join(dataset_dir, 'images', 'val')
    val_labels_dir = os.path.join(dataset_dir, 'labels', 'val')

    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)

    # Clear existing val directories
    for existing_file in glob.glob(os.path.join(val_images_dir, '*')):
        os.remove(existing_file)
    for existing_file in glob.glob(os.path.join(val_labels_dir, '*')):
        os.remove(existing_file)

    # Get validation indices
    val_idx = fold_data['val']
    val_images = [fold_data['val_images'][i] for i in range(len(val_idx))]

    # Move validation images and labels
    moved_images = 0
    moved_labels = 0

    for img_path in val_images:
        if not os.path.exists(img_path):
            print(f"WARNING: Image not found: {img_path}")
            continue

        # Get corresponding label path
        img_filename = os.path.basename(img_path)
        img_name = os.path.splitext(img_filename)[0]
        label_filename = f"{img_name}.txt"
        label_path = os.path.join(dataset_dir, 'labels', 'train', label_filename)

        # Move image to val directory
        dst_img_path = os.path.join(val_images_dir, img_filename)
        shutil.move(img_path, dst_img_path)
        moved_images += 1

        # Move label to val directory (if exists)
        if os.path.exists(label_path):
            dst_label_path = os.path.join(val_labels_dir, label_filename)
            shutil.move(label_path, dst_label_path)
            moved_labels += 1
        else:
            print(f"WARNING: Label not found for image: {img_filename}")

    n_train = fold_data['n_train']
    n_val = fold_data['n_val']

    print(f"\nSplit dataset for fold {fold_num}:")
    print(f"  Moved {moved_images} images to val/")
    print(f"  Moved {moved_labels} labels to val/")
    print(f"  Train: {n_train} images")
    print(f"  Val: {n_val} images")
    print(f"  Train subjects: {len(fold_data['train_subjects'])}")
    print(f"  Val subjects: {len(fold_data['val_subjects'])}")

    return n_train, n_val


def validate_splits(
    dataset_dir: str,
    splits_file: str = "k_fold_splits.json"
) -> bool:
    """
    Validate K-Fold splits for data leakage and correctness.

    Args:
        dataset_dir: Path to YOLO dataset
        splits_file: Name of K-Fold splits JSON file

    Returns:
        bool: True if validation passes, False otherwise
    """
    splits_path = os.path.join(dataset_dir, splits_file)

    if not os.path.exists(splits_path):
        print(f"ERROR: K-Fold splits file not found: {splits_path}")
        return False

    with open(splits_path, 'r') as f:
        splits = json.load(f)

    print("Validating K-Fold splits...")
    print(f"Found {len(splits)} folds")

    all_valid = True

    for fold_name, fold_data in splits.items():
        print(f"\n{fold_name}:")

        # Check required keys
        required_keys = ['train', 'val', 'train_images', 'val_images',
                         'train_subjects', 'val_subjects', 'n_train', 'n_val']
        missing_keys = [key for key in required_keys if key not in fold_data]

        if missing_keys:
            print(f"  ERROR: Missing keys: {missing_keys}")
            all_valid = False
            continue

        # Check for data leakage
        train_subjects = set(fold_data['train_subjects'])
        val_subjects = set(fold_data['val_subjects'])
        overlap = train_subjects.intersection(val_subjects)

        if overlap:
            print(f"  ERROR: Data leakage - {len(overlap)} subjects in both train and val: {list(overlap)}")
            all_valid = False
        else:
            print(f"  OK: No data leakage ({len(train_subjects)} train subjects, {len(val_subjects)} val subjects)")

        # Check counts
        n_train = fold_data['n_train']
        n_val = fold_data['n_val']
        train_list = fold_data['train']
        val_list = fold_data['val']

        if n_train != len(train_list):
            print(f"  WARNING: n_train ({n_train}) != len(train) ({len(train_list)})")

        if n_val != len(val_list):
            print(f"  WARNING: n_val ({n_val}) != len(val) ({len(val_list)})")

        # Check for duplicates
        train_duplicates = len(train_list) - len(set(train_list))
        val_duplicates = len(val_list) - len(set(val_list))

        if train_duplicates > 0:
            print(f"  WARNING: {train_duplicates} duplicate indices in train")
            all_valid = False

        if val_duplicates > 0:
            print(f"  WARNING: {val_duplicates} duplicate indices in val")
            all_valid = False

        print(f"  OK: Train={n_train}, Val={n_val}")

    print(f"\nValidation: {'PASSED' if all_valid else 'FAILED'}")
    return all_valid


def main():
    """Main function."""
    args = parse_args()

    try:
        if args.validate:
            # Validate existing splits
            success = validate_splits(args.dataset_dir, args.splits_file)
            sys.exit(0 if success else 1)

        elif args.split_fold:
            # Create validation directories for specific fold
            print(f"Creating validation directories for fold {args.split_fold}...")
            n_train, n_val = split_dataset(
                args.dataset_dir,
                args.split_fold,
                args.splits_file
            )
            print(f"\nDataset split complete for fold {args.split_fold}")

        else:
            # Create K-Fold splits
            print(f"Creating {args.n_splits}-fold splits...")
            splits = create_kfold_splits(
                args.dataset_dir,
                args.output_dir,
                args.n_splits,
                args.random_state,
                args.splits_file
            )

            # Validate splits immediately
            print("\nValidating splits for data leakage...")
            validate_splits(args.dataset_dir, args.splits_file)

            print(f"\nK-Fold splits created successfully!")
            print(f"Use --split_fold N to create validation directories for a specific fold.")

    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
