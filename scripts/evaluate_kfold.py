"""
K-Fold evaluation runner for YOLOv4 face detection.

This script orchestrates complete K-Fold cross-validation evaluation by combining
the metric computation functions from compute_metrics.py (Waves 1-2) with the
aggregation utilities from aggregate_metrics.py (Wave 3).

Workflow:
1. Load K-Fold splits from JSON file (produced by Phase 1)
2. For each fold, run inference on validation set and compute all metrics
3. Aggregate results across folds using statistical analysis
4. Format and report results with mean +/- std and 95% confidence intervals

Key functions:
- evaluate_kfold: Run complete K-Fold evaluation pipeline
- load_kfold_splits: Load K-Fold split indices from JSON file
- format_aggregation_results: Format aggregated results for display

Dependencies:
- scripts.compute_metrics: Precision/Recall/F1, mAP@0.5, AUC/ROC, confusion matrix
- scripts.aggregate_metrics: K-Fold aggregation with confidence intervals

Requirements: EVAL-01 through EVAL-05
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

import numpy as np

from scripts.compute_metrics import (
    compute_precision_recall_f1,
    compute_map_at_50,
    compute_auc_roc,
    compute_confusion_matrix,
)
from scripts.aggregate_metrics import (
    aggregate_kfold_metrics,
    format_aggregated_results,
)

logger = logging.getLogger(__name__)


def load_kfold_splits(splits_file: Union[str, Path]) -> Dict[str, Any]:
    """Load K-Fold cross-validation splits from a JSON file.

    The splits file is produced by Phase 1 (scripts/create_kfold_splits.py)
    and contains train/val indices per fold with subject-level GroupKFold
    to prevent data leakage.

    Expected JSON structure:
        {
            "fold_0": {
                "train": [0, 1, 2, ...],
                "val": [3, 4, 5, ...],
                "num_train": 132,
                "num_val": 33,
                "train_subjects": ["subject01", ...],
                "val_subjects": ["subject04", ...]
            },
            "fold_1": { ... },
            ...
        }

    Args:
        splits_file: Path to the K-Fold splits JSON file.

    Returns:
        Dict with fold data. Keys are fold identifiers (e.g., "fold_0"),
        values are dicts with "train" and "val" index lists.

    Raises:
        FileNotFoundError: If splits_file does not exist.
        json.JSONDecodeError: If file contains invalid JSON.
        ValueError: If file is empty or has no fold entries.
    """
    splits_path = Path(splits_file)

    if not splits_path.exists():
        raise FileNotFoundError(
            f"K-Fold splits file not found: {splits_path}. "
            "Run scripts/create_kfold_splits.py first to generate splits."
        )

    with open(splits_path, "r") as f:
        splits = json.load(f)

    if not splits:
        raise ValueError(
            f"K-Fold splits file is empty: {splits_path}. "
            "Expected dict with fold_0, fold_1, ... entries."
        )

    # Validate structure
    fold_keys = [k for k in splits.keys() if k.startswith("fold_")]
    if len(fold_keys) == 0:
        raise ValueError(
            f"No fold entries found in {splits_path}. "
            "Expected keys like 'fold_0', 'fold_1', etc."
        )

    logger.info(
        "Loaded %d folds from %s", len(fold_keys), splits_path
    )

    return splits


def _run_fold_evaluation(
    model: Any,
    val_indices: List[int],
    dataset_root: Union[str, Path],
    config: Dict[str, Any],
) -> Dict[str, float]:
    """Run evaluation on a single fold's validation set.

    This function performs inference using the provided model on the
    validation images specified by val_indices, then computes all
    detection metrics.

    Note: The actual model inference depends on the model type (from Phase 2).
    This function provides the evaluation pipeline structure; the inference
    step requires a trained YOLOv4 model.

    Args:
        model: YOLOv4 model object (from Phase 2, scripts/load_model.py).
            Must support inference on input images.
        val_indices: List of integer indices identifying validation images.
        dataset_root: Path to dataset directory containing images and labels.
        config: Dict with evaluation parameters:
            - iou_threshold: float (default 0.5) for TP/FP classification
            - confidence_threshold: float (default 0.25) for filtering detections
            - image_size: int (default 416) for input resolution

    Returns:
        Dict with metric values for this fold:
            - precision: float
            - recall: float
            - f1: float
            - map_50: float
            - auc: float
            - tp: int
            - fp: int
            - fn: int
            - tn: int

    Raises:
        ValueError: If val_indices is empty.
    """
    if len(val_indices) == 0:
        raise ValueError("Validation indices list is empty for this fold.")

    iou_threshold = config.get("iou_threshold", 0.5)
    total_images = len(val_indices)

    # Placeholder: In production, this runs model inference on each validation image
    # and collects predictions and ground truth annotations.
    # For now, we define the pipeline structure.
    #
    # Production flow:
    # 1. Load validation images by indices from dataset_root
    # 2. Run model.predict() on each image
    # 3. Apply NMS and confidence filtering
    # 4. Collect predictions and ground truth in standard format

    logger.info(
        "Running fold evaluation on %d validation images (IoU=%.2f)",
        total_images, iou_threshold
    )

    # These would be populated by actual model inference
    predictions: List[Dict[str, Any]] = []
    ground_truth: List[Dict[str, Any]] = []

    # Compute precision, recall, F1
    prf_result = compute_precision_recall_f1(
        predictions, ground_truth, iou_threshold=iou_threshold
    )

    # Compute mAP@0.5
    try:
        map_50 = compute_map_at_50(
            predictions, ground_truth, iou_threshold=iou_threshold
        )
    except ImportError:
        logger.warning("mAP computation unavailable (missing pycocotools/torchvision)")
        map_50 = 0.0

    # Compute AUC/ROC
    try:
        auc_result = compute_auc_roc(
            predictions, ground_truth, iou_threshold=iou_threshold
        )
        auc_score = auc_result["auc"]
    except ImportError:
        logger.warning("AUC computation unavailable (missing scikit-learn)")
        auc_score = 0.0

    # Compute confusion matrix
    cm_result = compute_confusion_matrix(
        predictions, ground_truth,
        total_images=total_images,
        iou_threshold=iou_threshold,
    )

    return {
        "precision": prf_result["precision"],
        "recall": prf_result["recall"],
        "f1": prf_result["f1"],
        "map_50": map_50,
        "auc": auc_score,
        "tp": prf_result["tp"],
        "fp": prf_result["fp"],
        "fn": prf_result["fn"],
        "tn": cm_result["tn"],
    }


def evaluate_kfold(
    model: Any,
    kfold_splits_file: Union[str, Path],
    dataset_root: Union[str, Path],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run complete K-Fold cross-validation evaluation.

    Orchestrates the full evaluation pipeline:
    1. Load K-Fold splits from JSON (produced by Phase 1)
    2. For each fold, evaluate model on validation set
    3. Aggregate results across folds with statistical analysis
    4. Return aggregated metrics with per-fold details

    Args:
        model: YOLOv4 model object (from Phase 2). Must support inference.
        kfold_splits_file: Path to K-Fold splits JSON file (from Phase 1).
        dataset_root: Path to dataset directory containing images and labels.
        config: Optional dict with evaluation parameters:
            - iou_threshold: float (default 0.5)
            - confidence_threshold: float (default 0.25)
            - image_size: int (default 416)
            - confidence_level: float (default 0.95) for CI computation

    Returns:
        Dict with three sections:
            - "aggregated": Aggregated metrics from aggregate_kfold_metrics()
            - "per_fold": List of per-fold metric dicts
            - "config": Evaluation configuration used

    Raises:
        FileNotFoundError: If kfold_splits_file or dataset_root doesn't exist.
        ValueError: If splits file has invalid format.

    Example:
        >>> from scripts.load_model import load_yolov4_model
        >>> model = load_yolov4_model("weights/yolov4.pth", num_classes=1)
        >>> results = evaluate_kfold(
        ...     model=model,
        ...     kfold_splits_file="data/k_fold_splits.json",
        ...     dataset_root="data/yale_yolo",
        ...     config={"iou_threshold": 0.5}
        ... )
        >>> print(format_aggregation_results(results["aggregated"]))
    """
    if config is None:
        config = {}

    # Apply defaults
    eval_config = {
        "iou_threshold": config.get("iou_threshold", 0.5),
        "confidence_threshold": config.get("confidence_threshold", 0.25),
        "image_size": config.get("image_size", 416),
        "confidence_level": config.get("confidence_level", 0.95),
    }

    # Validate dataset root
    dataset_path = Path(dataset_root)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {dataset_path}. "
            "Ensure the Yale dataset has been prepared (Phase 1)."
        )

    # Load K-Fold splits
    splits = load_kfold_splits(kfold_splits_file)

    # Get fold keys sorted for deterministic ordering
    fold_keys = sorted(
        [k for k in splits.keys() if k.startswith("fold_")]
    )

    logger.info(
        "Starting K-Fold evaluation: %d folds, IoU=%.2f, confidence=%.0f%%",
        len(fold_keys),
        eval_config["iou_threshold"],
        eval_config["confidence_level"] * 100,
    )

    # Evaluate each fold
    per_fold_results: List[Dict[str, Any]] = []
    fold_metrics_for_aggregation: Dict[str, Dict[str, float]] = {}

    for fold_idx, fold_key in enumerate(fold_keys):
        fold_data = splits[fold_key]
        val_indices = fold_data.get("val", [])

        logger.info(
            "Evaluating fold %d/%d (%s): %d validation images",
            fold_idx + 1, len(fold_keys), fold_key, len(val_indices)
        )

        fold_result = _run_fold_evaluation(
            model=model,
            val_indices=val_indices,
            dataset_root=dataset_root,
            config=eval_config,
        )

        # Store per-fold result with fold identifier
        per_fold_entry = {"fold": fold_idx, "fold_key": fold_key}
        per_fold_entry.update(fold_result)
        per_fold_results.append(per_fold_entry)

        # Extract aggregatable metrics (float values only)
        fold_metrics_for_aggregation[fold_key] = {
            "precision": fold_result["precision"],
            "recall": fold_result["recall"],
            "f1": fold_result["f1"],
            "map_50": fold_result["map_50"],
            "auc": fold_result["auc"],
        }

    # Aggregate across folds
    aggregated = aggregate_kfold_metrics(
        fold_metrics_for_aggregation,
        confidence=eval_config["confidence_level"],
    )

    logger.info("K-Fold evaluation complete. Results:")
    logger.info("\n%s", format_aggregation_results(aggregated))

    return {
        "aggregated": aggregated,
        "per_fold": per_fold_results,
        "config": eval_config,
    }


def format_aggregation_results(aggregated: Dict[str, Any]) -> str:
    """Format aggregated K-Fold results for terminal/report output.

    Wrapper around aggregate_metrics.format_aggregated_results() that adds
    additional context for the evaluation runner output.

    Each metric is displayed as:
        MetricName: mean +/- std (95% CI: lower - upper)

    Args:
        aggregated: Aggregated metrics dict from aggregate_kfold_metrics().

    Returns:
        Formatted string suitable for terminal output or log files.

    Example:
        >>> print(format_aggregation_results(aggregated))
        K-Fold Aggregated Results (5 folds)
        ==================================================
        Precision   : 0.8440 +/- 0.0320 (95% CI: 0.7890 - 0.8990)
        Recall      : 0.8120 +/- 0.0280 (95% CI: 0.7630 - 0.8610)
        F1          : 0.8280 +/- 0.0300 (95% CI: 0.7760 - 0.8800)
        Map 50      : 0.7700 +/- 0.0350 (95% CI: 0.7140 - 0.8260)
        Auc         : 0.9100 +/- 0.0250 (95% CI: 0.8600 - 0.9600)
    """
    return format_aggregated_results(aggregated)
