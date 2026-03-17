#!/usr/bin/env python3
"""
Create YOLO data.yaml configuration file for training.

This script creates a data.yaml configuration file that specifies the dataset
paths, number of classes, and class names for YOLO training. It integrates with
K-Fold cross-validation by updating validation paths based on the current fold.
"""

import argparse
import os
import sys
from pathlib import Path

import yaml


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create YOLO data.yaml configuration file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create data.yaml for dataset
  python scripts/create_data_yaml.py --dataset_dir yale_face_dataset

  # Create data.yaml with custom output filename
  python scripts/create_data_yaml.py --dataset_dir yale_face_dataset --output_file my_data.yaml

  # Update data.yaml for K-Fold fold 1
  python scripts/create_data_yaml.py --dataset_dir yale_face_dataset --fold 1

  # Create data.yaml for single-class face detection
  python scripts/create_data_yaml.py --dataset_dir yale_face_dataset --nc 1 --names face
        """
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="yale_face_dataset",
        help="Path to dataset root directory (default: yale_face_dataset)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="data.yaml",
        help="Name of output YAML file (default: data.yaml)"
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=1,
        help="Number of classes (default: 1)"
    )
    parser.add_argument(
        "--names",
        type=str,
        nargs="+",
        default=["face"],
        help="Class names (default: face)"
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="K-Fold number to update validation path for (1-indexed)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate existing data.yaml file"
    )

    return parser.parse_args()


def create_data_yaml(
    dataset_dir: str,
    output_file: str = "data.yaml",
    nc: int = 1,
    names: list = None,
    fold: int = None
) -> str:
    """
    Create YOLO data.yaml configuration file.

    Args:
        dataset_dir: Path to dataset root directory (yale_face_dataset/)
        output_file: Name of output YAML file (default: data.yaml)
        nc: Number of classes (default: 1)
        names: List of class names (default: ['face'])
        fold: K-Fold number to update validation path for (1-indexed)

    Returns:
        str: Path to created YAML file

    Raises:
        AssertionError: If configuration validation fails
        FileNotFoundError: If required directories don't exist
    """
    if names is None:
        names = ["face"]

    # Validate number of classes matches class names
    assert len(names) == nc, f"Number of class names ({len(names)}) must match nc ({nc})"

    # Validate dataset directories exist
    dataset_path = Path(dataset_dir)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    train_path = dataset_path / "images" / "train"

    if fold:
        # For K-Fold, check if val directory exists
        val_path = dataset_path / "images" / "val"
        if not val_path.exists():
            raise FileNotFoundError(f"Validation directory not found: {val_path}")
        val_dir = "images/val"
    else:
        # Default validation path (will be created later)
        val_path = dataset_path / "images" / "val"
        val_dir = "images/val"

    if not train_path.exists():
        raise FileNotFoundError(f"Train directory not found: {train_path}")

    # Validate train directory contains images
    train_images = list(train_path.glob("*.png")) + list(train_path.glob("*.jpg"))

    if len(train_images) == 0:
        raise FileNotFoundError(f"No images found in train directory: {train_path}")

    # Create configuration dictionary
    config = {
        'path': str(dataset_path),  # dataset root dir (absolute path)
        'train': 'images/train',    # train images (relative to 'path')
        'val': val_dir,             # val images (relative to 'path')
        'nc': nc,                   # number of classes
        'names': names              # class names
    }

    # Write YAML file
    yaml_path = dataset_path / output_file

    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Created data.yaml at: {yaml_path}")
    print(f"Configuration:")
    print(f"  path: {config['path']}")
    print(f"  train: {config['train']}")
    print(f"  val: {config['val']}")
    print(f"  nc: {config['nc']}")
    print(f"  names: {config['names']}")
    print(f"  Train images: {len(train_images)}")

    if fold:
        print(f"  Fold: {fold}")
    else:
        if val_path.exists():
            val_images = list(val_path.glob("*.png")) + list(val_path.glob("*.jpg"))
            print(f"  Val images: {len(val_images)}")

    return str(yaml_path)


def validate_data_yaml(dataset_dir: str, yaml_file: str = "data.yaml") -> bool:
    """
    Validate existing data.yaml configuration file.

    Args:
        dataset_dir: Path to dataset root directory
        yaml_file: Name of YAML file (default: data.yaml)

    Returns:
        bool: True if validation passes, False otherwise
    """
    yaml_path = Path(dataset_dir) / yaml_file

    if not yaml_path.exists():
        print(f"ERROR: data.yaml not found: {yaml_path}")
        return False

    try:
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
    except Exception as e:
        print(f"ERROR: Failed to parse YAML: {e}")
        return False

    print("Validating data.yaml...")

    errors = []

    # Check path
    if 'path' not in data:
        errors.append("Missing 'path' key")
        path_valid = False
    else:
        data_root = Path(data['path'])
        path_valid = data_root.exists()
        if not path_valid:
            errors.append(f"'path' directory doesn't exist: {data['path']}")

    # Check train path
    if 'train' not in data:
        errors.append("Missing 'train' key")
        train_valid = False
    else:
        train_path = data_root / data['train'] if path_valid else None
        train_valid = train_path.exists() if train_path else False
        if not train_valid:
            errors.append(f"'train' directory doesn't exist: {data['train']}")

    # Check val path
    if 'val' not in data:
        errors.append("Missing 'val' key")
        val_valid = False
    else:
        val_path = data_root / data['val'] if path_valid else None
        val_valid = val_path.exists() if val_path else False
        if not val_valid:
            errors.append(f"'val' directory doesn't exist: {data['val']}")

    # Check nc (number of classes)
    nc_valid = 'nc' in data and data['nc'] == 1
    if not nc_valid:
        errors.append(f"'nc' must be 1 for single-class face detection, got: {data.get('nc', 'missing')}")

    # Check names
    names_valid = 'names' in data and len(data['names']) == 1 and data['names'][0] == 'face'
    if not names_valid:
        errors.append(f"'names' must be ['face'] for single-class face detection, got: {data.get('names', 'missing')}")

    # Print validation results
    if path_valid:
        print(f"  OK: path = {data['path']}")
    else:
        print(f"  ERROR: path validation failed")

    if train_valid:
        train_images = list((data_root / data['train']).glob("*.png")) + \
                       list((data_root / data['train']).glob("*.jpg"))
        print(f"  OK: train = {data['train']} ({len(train_images)} images)")
    else:
        print(f"  ERROR: train validation failed")

    if val_valid:
        val_images = list((data_root / data['val']).glob("*.png")) + \
                     list((data_root / data['val']).glob("*.jpg"))
        print(f"  OK: val = {data['val']} ({len(val_images)} images)")
    else:
        print(f"  ERROR: val validation failed")

    if nc_valid:
        print(f"  OK: nc = {data['nc']}")
    else:
        print(f"  ERROR: nc validation failed")

    if names_valid:
        print(f"  OK: names = {data['names']}")
    else:
        print(f"  ERROR: names validation failed")

    # Print errors
    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"  - {error}")

    success = len(errors) == 0
    print(f"\nValidation: {'PASSED' if success else 'FAILED'}")
    return success


def main():
    """Main function."""
    args = parse_args()

    try:
        if args.validate:
            # Validate existing data.yaml
            success = validate_data_yaml(args.dataset_dir, args.output_file)
            sys.exit(0 if success else 1)

        else:
            # Create data.yaml
            print(f"Creating data.yaml...")
            yaml_path = create_data_yaml(
                args.dataset_dir,
                args.output_file,
                args.nc,
                args.names,
                args.fold
            )

            # Validate the created file
            print("\nValidating created data.yaml...")
            validate_data_yaml(args.dataset_dir, args.output_file)

            print(f"\ndata.yaml created successfully at: {yaml_path}")

    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
