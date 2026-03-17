#!/usr/bin/env python3
"""
Unit tests for GroupKFold splitting logic.

Tests GroupKFold splitting, data leakage prevention, fold coverage, and output format.
Mock functions are used until actual implementation exists.
"""

import pytest
import json
from sklearn.model_selection import GroupKFold


# Mock function until actual implementation exists
def mock_create_kfold_splits(image_paths, subject_ids, n_splits=2, random_state=42):
    """
    Mock implementation of create_kfold_splits() function.

    Args:
        image_paths: List of image file paths
        subject_ids: List of subject IDs for each image
        n_splits: Number of folds for K-Fold splitting
        random_state: Random seed for reproducibility

    Returns:
        Dictionary with fold structure:
        {
            'fold_1': {'train': [...], 'val': [...], 'train_images': [...], 'val_images': [...]},
            'fold_2': {'train': [...], 'val': [...], 'train_images': [...], 'val_images': [...]}
        }
    """
    group_kfold = GroupKFold(n_splits=n_splits)
    splits = {}

    for fold, (train_idx, val_idx) in enumerate(group_kfold.split(image_paths, groups=subject_ids)):
        splits[f'fold_{fold+1}'] = {
            'train': train_idx.tolist(),
            'val': val_idx.tolist(),
            'train_images': [image_paths[i] for i in train_idx],
            'val_images': [image_paths[i] for i in val_idx]
        }

    return splits


# Test fixtures
@pytest.fixture
def sample_image_paths():
    """Sample image paths for testing."""
    return [
        'img1.jpg',
        'img2.jpg',
        'img3.jpg',
        'img4.jpg',
        'img5.jpg'
    ]


@pytest.fixture
def sample_subject_ids():
    """Sample subject IDs for testing (GroupKFold groups)."""
    return ['subj1', 'subj1', 'subj2', 'subj3', 'subj3']


@pytest.fixture
def sample_kfold_output():
    """Expected K-Fold output structure."""
    return {
        'fold_1': {
            'train': [0, 1, 2],
            'val': [3, 4],
            'train_images': ['img1.jpg', 'img2.jpg', 'img3.jpg'],
            'val_images': ['img4.jpg', 'img5.jpg']
        },
        'fold_2': {
            'train': [0, 3, 4],
            'val': [1, 2],
            'train_images': ['img1.jpg', 'img4.jpg', 'img5.jpg'],
            'val_images': ['img2.jpg', 'img3.jpg']
        }
    }


# Tests
def test_group_kfold_split_correct_folds(sample_image_paths, sample_subject_ids):
    """
    Test that create_kfold_splits() returns correct number of folds.
    """
    n_splits = 2
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=n_splits)

    assert len(splits) == n_splits, f"Expected {n_splits} folds, got {len(splits)}"
    assert 'fold_1' in splits, "Missing 'fold_1' in splits"
    assert 'fold_2' in splits, "Missing 'fold_2' in splits"


def test_group_kfold_split_train_val_indices(sample_image_paths, sample_subject_ids):
    """
    Test that each fold has train and val indices.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    for fold_name, fold_data in splits.items():
        assert 'train' in fold_data, f"{fold_name}: Missing 'train' key"
        assert 'val' in fold_data, f"{fold_name}: Missing 'val' key"

        # Check that train and val are lists
        assert isinstance(fold_data['train'], list), f"{fold_name}: 'train' is not a list"
        assert isinstance(fold_data['val'], list), f"{fold_name}: 'val' is not a list"

        # Check that indices are non-negative integers
        for idx in fold_data['train']:
            assert isinstance(idx, int) and idx >= 0, \
                f"{fold_name}: Invalid train index: {idx}"

        for idx in fold_data['val']:
            assert isinstance(idx, int) and idx >= 0, \
                f"{fold_name}: Invalid val index: {idx}"


def test_group_kfold_split_total_indices(sample_image_paths, sample_subject_ids):
    """
    Test that total indices count matches input size.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)
    total_input_size = len(sample_image_paths)

    for fold_name, fold_data in splits.items():
        total_indices = len(fold_data['train']) + len(fold_data['val'])
        assert total_indices == total_input_size, \
            f"{fold_name}: Expected {total_input_size} total indices, got {total_indices}"


def test_group_kfold_split_unique_indices(sample_image_paths, sample_subject_ids):
    """
    Test that all indices are unique (no duplicates in train or val).
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    for fold_name, fold_data in splits.items():
        train_idx = fold_data['train']
        val_idx = fold_data['val']

        # Check for duplicates in train
        train_duplicates = len(train_idx) - len(set(train_idx))
        assert train_duplicates == 0, \
            f"{fold_name}: Found {train_duplicates} duplicates in train indices"

        # Check for duplicates in val
        val_duplicates = len(val_idx) - len(set(val_idx))
        assert val_duplicates == 0, \
            f"{fold_name}: Found {val_duplicates} duplicates in val indices"


def test_group_kfold_split_reproducibility(sample_image_paths, sample_subject_ids):
    """
    Test reproducibility with same random_state.
    """
    splits1 = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2, random_state=42)
    splits2 = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2, random_state=42)

    # Compare fold structures
    assert splits1.keys() == splits2.keys(), "Different fold structures"

    for fold_name in splits1.keys():
        assert splits1[fold_name]['train'] == splits2[fold_name]['train'], \
            f"{fold_name}: Train indices differ between runs"
        assert splits1[fold_name]['val'] == splits2[fold_name]['val'], \
            f"{fold_name}: Val indices differ between runs"


def test_no_data_leakage(sample_image_paths, sample_subject_ids):
    """
    Test that no subject appears in both train and val for any fold.

    This is critical for preventing data leakage in face detection.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    for fold_name, fold_data in splits.items():
        train_idx = set(fold_data['train'])
        val_idx = set(fold_data['val'])

        # Check for overlapping indices
        intersection = train_idx & val_idx
        assert len(intersection) == 0, \
            f"{fold_name}: Data leakage - {len(intersection)} indices in both train and val: {list(intersection)}"

        # Check subject-level leakage (all images of same subject stay together)
        train_subjects = set([sample_subject_ids[i] for i in train_idx])
        val_subjects = set([sample_subject_ids[i] for i in val_idx])
        subject_intersection = train_subjects & val_subjects
        assert len(subject_intersection) == 0, \
            f"{fold_name}: Subject-level data leakage - subjects in both train and val: {subject_intersection}"


def test_fold_coverage(sample_image_paths, sample_subject_ids):
    """
    Test that each subject appears in at least one val fold across all K folds.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    # Collect all subjects that appear in val sets
    val_subjects = set()
    for fold_data in splits.values():
        val_idx = fold_data['val']
        val_subjects.update([sample_subject_ids[i] for i in val_idx])

    # Check that all subjects appear in at least one val fold
    all_subjects = set(sample_subject_ids)
    missing_subjects = all_subjects - val_subjects

    assert len(missing_subjects) == 0, \
        f"Not all subjects appear in val folds: {missing_subjects}"


def test_image_coverage(sample_image_paths, sample_subject_ids):
    """
    Test that each image appears in exactly one val fold.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    # Track which images appear in which val folds
    image_val_folds = {}

    for fold_name, fold_data in splits.items():
        val_images = fold_data['val_images']
        for img_path in val_images:
            if img_path not in image_val_folds:
                image_val_folds[img_path] = []
            image_val_folds[img_path].append(fold_name)

    # Check that each image appears in exactly one val fold
    for img_path, folds in image_val_folds.items():
        assert len(folds) == 1, \
            f"Image {img_path} appears in {len(folds)} val folds: {folds}"

    # Check that all images are covered
    assert len(image_val_folds) == len(sample_image_paths), \
        f"Not all images covered in val folds: {len(image_val_folds)}/{len(sample_image_paths)}"


def test_output_format(sample_image_paths, sample_subject_ids):
    """
    Test that output dictionary format matches expected structure.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    # Check overall structure
    assert isinstance(splits, dict), "Splits is not a dictionary"
    assert len(splits) > 0, "Splits is empty"

    for fold_name, fold_data in splits.items():
        # Check fold name format
        assert fold_name.startswith('fold_'), f"Invalid fold name: {fold_name}"

        # Check required keys
        required_keys = ['train', 'val', 'train_images', 'val_images']
        for key in required_keys:
            assert key in fold_data, f"{fold_name}: Missing required key '{key}'"

        # Check that train and val contain indices (lists of ints)
        assert isinstance(fold_data['train'], list), f"{fold_name}: 'train' is not a list"
        assert isinstance(fold_data['val'], list), f"{fold_name}: 'val' is not a list"

        # Check that train_images and val_images contain image paths (lists of strings)
        assert isinstance(fold_data['train_images'], list), f"{fold_name}: 'train_images' is not a list"
        assert isinstance(fold_data['val_images'], list), f"{fold_name}: 'val_images' is not a list"

        # Check that lengths match
        assert len(fold_data['train']) == len(fold_data['train_images']), \
            f"{fold_name}: Mismatch between train indices and train_images"
        assert len(fold_data['val']) == len(fold_data['val_images']), \
            f"{fold_name}: Mismatch between val indices and val_images"


def test_json_serialization(sample_image_paths, sample_subject_ids):
    """
    Test that JSON serialization/deserialization works correctly.
    """
    splits = mock_create_kfold_splits(sample_image_paths, sample_subject_ids, n_splits=2)

    # Serialize to JSON
    json_str = json.dumps(splits, indent=2)

    # Deserialize from JSON
    restored_splits = json.loads(json_str)

    # Check that structure is preserved
    assert splits.keys() == restored_splits.keys(), "Keys differ after JSON roundtrip"

    for fold_name in splits.keys():
        assert splits[fold_name]['train'] == restored_splits[fold_name]['train'], \
            f"{fold_name}: Train indices differ after JSON roundtrip"
        assert splits[fold_name]['val'] == restored_splits[fold_name]['val'], \
            f"{fold_name}: Val indices differ after JSON roundtrip"
        assert splits[fold_name]['train_images'] == restored_splits[fold_name]['train_images'], \
            f"{fold_name}: train_images differ after JSON roundtrip"
        assert splits[fold_name]['val_images'] == restored_splits[fold_name]['val_images'], \
            f"{fold_name}: val_images differ after JSON roundtrip"


def test_kfold_5_splits():
    """
    Test that K-Fold works with n_splits=5 (typical value for this project).
    """
    # Create larger sample with 10 subjects to support 5 splits
    image_paths = [f'img{i}.jpg' for i in range(20)]
    subject_ids = [f'subj{i//2}' for i in range(20)]  # 10 subjects, 2 images each

    n_splits = 5
    splits = mock_create_kfold_splits(image_paths, subject_ids, n_splits=n_splits)

    assert len(splits) == n_splits, f"Expected {n_splits} folds, got {len(splits)}"

    # Check all folds have required structure
    for fold_name in splits.keys():
        assert 'train' in splits[fold_name], f"{fold_name}: Missing 'train'"
        assert 'val' in splits[fold_name], f"{fold_name}: Missing 'val'"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
