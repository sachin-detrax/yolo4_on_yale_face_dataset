"""
Evaluation metrics for object detection.

This module provides core detection metrics including Precision, Recall, F1-Score,
mAP@0.5 computation, AUC/ROC curve analysis, and confusion matrix generation.
Functions support configurable confidence thresholds and IoU-based matching for
True Positive/False Positive/False Negative classification.

Key functions:
- compute_iou: Calculate Intersection over Union for two bounding boxes
- compute_precision_recall_f1: Compute Precision, Recall, and F1-Score with IoU-based matching
- compute_map_at_50: Compute Mean Average Precision at IoU threshold 0.5 using COCO evaluator
- convert_to_coco_format: Convert annotations to COCO format for pycocotools.COCOeval
- match_predictions_to_ground_truth: Greedy IoU-based matching of predictions to ground truth
- compute_auc_roc: Compute AUC and ROC curve treating detection as binary classification
- compute_confusion_matrix: Compute TP, FP, FN, TN counts with IoU-based matching

Requirements: EVAL-01, EVAL-02, EVAL-03, EVAL-04
"""

import numpy as np
from typing import List, Dict, Tuple

# Import scikit-learn for AUC/ROC computation
try:
    from sklearn.metrics import roc_auc_score, roc_curve
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Try to import pycocotools, fallback to torchvision if not available
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    PYCOCOTOOLS_AVAILABLE = True
except ImportError:
    PYCOCOTOOLS_AVAILABLE = False

# Always try to import torchvision as fallback for mAP computation
try:
    import torch
    from torchvision.ops import box_iou as torchvision_box_iou
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute Intersection over Union (IoU) between two bounding boxes.

    IoU = intersection_area / union_area

    Args:
        box1: First bounding box as [x1, y1, x2, y2] (absolute coordinates)
        box2: Second bounding box as [x1, y1, x2, y2] (absolute coordinates)

    Returns:
        IoU value as float between 0 and 1 (0 if no overlap, 1 if identical)

    Example:
        >>> box_a = [100, 100, 200, 200]
        >>> box_b = [150, 150, 250, 250]
        >>> iou = compute_iou(box_a, box_b)
        >>> print(f"IoU: {iou:.6f}")  # 0.142857
    """
    # Calculate intersection coordinates
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    # Calculate intersection area
    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    # Calculate areas of both boxes
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Calculate union area
    union = area1 + area2 - intersection

    # Handle division by zero
    if union == 0:
        return 0.0

    return intersection / union


def compute_precision_recall_f1(
    predictions: List[Dict[str, any]],
    ground_truth: List[Dict[str, any]],
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """Compute Precision, Recall, and F1-Score for object detection predictions.

    Uses greedy matching based on IoU to classify predictions as True Positives (TP)
    or False Positives (FP). Unmatched ground truth boxes are False Negatives (FN).

    Matching algorithm:
    1. Sort predictions by confidence (descending)
    2. For each prediction, find ground truth with highest IoU > iou_threshold
    3. Each ground truth can match at most one prediction (greedy matching)

    Metrics:
    - Precision = TP / (TP + FP)  # Of all detections, how many are correct?
    - Recall = TP / (TP + FN)     # Of all ground truth, how many were detected?
    - F1-Score = 2 * Precision * Recall / (Precision + Recall)

    Args:
        predictions: List of detection dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - confidence: float (detection confidence)
            - class_id: int (class identifier)
        ground_truth: List of ground truth dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - class_id: int (class identifier)
        iou_threshold: Float (default 0.5) for TP/FP classification

    Returns:
        Dict with keys:
            - precision: float (Precision score, 0.0 if no predictions)
            - recall: float (Recall score, 0.0 if no ground truth)
            - f1: float (F1-Score, 0.0 if precision+recall=0)
            - tp: int (True Positive count)
            - fp: int (False Positive count)
            - fn: int (False Negative count)

    Example:
        >>> predictions = [
        ...     {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        ...     {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0}
        ... ]
        >>> ground_truth = [
        ...     {"bbox": [100, 100, 200, 200], "class_id": 0},
        ...     {"bbox": [300, 150, 400, 250], "class_id": 0}
        ... ]
        >>> metrics = compute_precision_recall_f1(predictions, ground_truth)
        >>> print(f"Precision: {metrics['precision']:.2f}")  # 1.00
        >>> print(f"Recall: {metrics['recall']:.2f}")  # 1.00
        >>> print(f"F1-Score: {metrics['f1']:.2f}")  # 1.00
    """
    # Edge case: no predictions
    if len(predictions) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0 if len(ground_truth) > 0 else 1.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": len(ground_truth)
        }

    # Edge case: no ground truth
    if len(ground_truth) == 0:
        return {
            "precision": 0.0,
            "recall": 1.0,
            "f1": 0.0,
            "tp": 0,
            "fp": len(predictions),
            "fn": 0
        }

    # Sort predictions by confidence (descending)
    sorted_predictions = sorted(predictions, key=lambda x: x["confidence"], reverse=True)

    # Track matched ground truth boxes
    matched_gt_indices = set()
    tp = 0
    fp = 0

    # Greedy matching: match predictions to ground truth
    for pred in sorted_predictions:
        best_iou = 0.0
        best_gt_idx = -1

        # Find best matching ground truth box
        for gt_idx, gt in enumerate(ground_truth):
            # Skip already matched ground truth
            if gt_idx in matched_gt_indices:
                continue

            # Skip different classes
            if pred["class_id"] != gt["class_id"]:
                continue

            # Compute IoU
            iou = compute_iou(pred["bbox"], gt["bbox"])

            # Update best match if IoU exceeds threshold
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        # Classify prediction based on best match
        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp += 1
            matched_gt_indices.add(best_gt_idx)
        else:
            fp += 1

    # Count false negatives (unmatched ground truth)
    fn = len(ground_truth) - len(matched_gt_indices)

    # Compute precision with division by zero handling
    if tp + fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)

    # Compute recall with division by zero handling
    if tp + fn == 0:
        recall = 0.0
    else:
        recall = tp / (tp + fn)

    # Compute F1-Score with division by zero handling
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }


def convert_to_coco_format(
    annotations: List[Dict[str, any]],
    is_ground_truth: bool = False
) -> List[Dict[str, any]]:
    """Convert annotations to COCO format for pycocotools.COCOeval.

    COCO format uses [x, y, width, height] instead of [x1, y1, x2, y2].

    For predictions (is_ground_truth=False):
        {"image_id": int, "category_id": int, "bbox": [x, y, w, h], "score": float}

    For ground truth (is_ground_truth=True):
        {"image_id": int, "category_id": int, "bbox": [x, y, w, h], "iscrowd": int}

    Args:
        annotations: List of annotation dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - confidence: float (only for predictions)
            - class_id: int
        is_ground_truth: Bool (False for predictions, True for ground truth)

    Returns:
        List of COCO-format annotation dicts

    Example:
        >>> predictions = [
        ...     {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0}
        ... ]
        >>> coco_pred = convert_to_coco_format(predictions, is_ground_truth=False)
        >>> print(coco_pred[0])
        # {'image_id': 0, 'category_id': 0, 'bbox': [100.0, 100.0, 100.0, 100.0], 'score': 0.95}
    """
    coco_annotations = []

    for idx, ann in enumerate(annotations):
        # Convert [x1, y1, x2, y2] to [x, y, w, h]
        x1, y1, x2, y2 = ann["bbox"]
        w = x2 - x1
        h = y2 - y1

        if is_ground_truth:
            coco_ann = {
                "image_id": idx,  # Use index as image_id for single-image case
                "category_id": ann["class_id"],
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "iscrowd": 0
            }
        else:
            coco_ann = {
                "image_id": idx,  # Use index as image_id for single-image case
                "category_id": ann["class_id"],
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(ann["confidence"])
            }

        coco_annotations.append(coco_ann)

    return coco_annotations


def compute_map_at_50(
    predictions: List[Dict[str, any]],
    ground_truth: List[Dict[str, any]],
    iou_threshold: float = 0.5
) -> float:
    """Compute Mean Average Precision at IoU threshold 0.5 using COCO evaluator.

    This function uses pycocotools.COCOeval (gold-standard COCO metrics) to compute
    mAP@0.5. If pycocotools is not available, it falls back to a custom implementation
    using torchvision.ops.box_iou and average precision calculation.

    Args:
        predictions: List of detection dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - confidence: float (detection confidence)
            - class_id: int
        ground_truth: List of ground truth dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - class_id: int
        iou_threshold: Float (default 0.5) for mAP calculation

    Returns:
        mAP@0.5 value as float (0.0 if no predictions or ground truth)

    Raises:
        ImportError: If neither pycocotools nor torchvision is available

    Example:
        >>> predictions = [
        ...     {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0}
        ... ]
        >>> ground_truth = [
        ...     {"bbox": [100, 100, 200, 200], "class_id": 0}
        ... ]
        >>> map_score = compute_map_at_50(predictions, ground_truth)
        >>> print(f"mAP@0.5: {map_score:.4f}")
    """
    # Edge cases
    if len(predictions) == 0 or len(ground_truth) == 0:
        return 0.0

    # Use pycocotools if available
    if PYCOCOTOOLS_AVAILABLE:
        try:
            # Convert to COCO format
            coco_predictions = convert_to_coco_format(predictions, is_ground_truth=False)
            coco_gt = convert_to_coco_format(ground_truth, is_ground_truth=True)

            # Create COCO ground truth object
            coco_gt_obj = COCO()

            # Add images (one per annotation for simplicity)
            for idx in range(len(ground_truth)):
                coco_gt_obj.loadImgs([{"id": idx}])

            # Add annotations
            coco_gt_obj.dataset["annotations"] = coco_gt
            coco_gt_obj.dataset["images"] = [{"id": idx} for idx in range(len(ground_truth))]
            coco_gt_obj.dataset["categories"] = [{"id": 0, "name": "face"}]
            coco_gt_obj.createIndex()

            # Create COCO results object
            coco_dt_obj = coco_gt_obj.loadRes(coco_predictions)

            # Initialize COCO evaluator
            coco_eval = COCOeval(coco_gt_obj, coco_dt_obj, 'bbox')

            # Set IoU threshold
            coco_eval.params.iouThrs = [iou_threshold]

            # Run evaluation
            coco_eval.evaluate()
            coco_eval.accumulate()

            # Extract mAP@0.5 (stats[0] is mAP@[.5])
            map_50 = coco_eval.stats[0]

            return float(map_50) if not np.isnan(map_50) else 0.0

        except Exception as e:
            print(f"Warning: pycocotools evaluation failed: {e}")
            print("Falling back to custom implementation...")

    # Fallback: custom implementation using torchvision
    if TORCHVISION_AVAILABLE:
        return _compute_map_fallback(predictions, ground_truth, iou_threshold)

    # No implementation available
    raise ImportError(
        "Neither pycocotools nor torchvision is available. "
        "Please install one of them to compute mAP@0.5."
    )


def _compute_map_fallback(
    predictions: List[Dict[str, any]],
    ground_truth: List[Dict[str, any]],
    iou_threshold: float = 0.5
) -> float:
    """Fallback mAP computation using torchvision.ops.box_iou.

    This is a simplified average precision calculation that doesn't match
    the full COCO evaluation but provides a reasonable approximation.

    Args:
        predictions: List of detection dicts
        ground_truth: List of ground truth dicts
        iou_threshold: IoU threshold for matching

    Returns:
        Approximate mAP@0.5 value
    """
    # Sort predictions by confidence
    sorted_preds = sorted(predictions, key=lambda x: x["confidence"], reverse=True)

    # Track matched ground truth
    matched_gt = [False] * len(ground_truth)

    # Compute precision and recall at each threshold
    tp_list = []
    fp_list = []
    num_gt = len(ground_truth)

    for pred in sorted_preds:
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(ground_truth):
            if matched_gt[gt_idx]:
                continue

            if pred["class_id"] != gt["class_id"]:
                continue

            # Convert to torch tensors for torchvision
            box1 = torch.tensor([pred["bbox"]], dtype=torch.float32)
            box2 = torch.tensor([gt["bbox"]], dtype=torch.float32)
            iou = torchvision_box_iou(box1, box2).item()

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp_list.append(1)
            fp_list.append(0)
            matched_gt[best_gt_idx] = True
        else:
            tp_list.append(0)
            fp_list.append(1)

    # Compute precision and recall at each point
    tp_cumsum = np.cumsum(tp_list)
    fp_cumsum = np.cumsum(fp_list)

    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
    recall = tp_cumsum / (num_gt + 1e-10)

    # Compute average precision using 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        if np.sum(recall >= t) == 0:
            p = 0
        else:
            p = np.max(precision[recall >= t])
        ap += p / 11

    return float(ap)


def match_predictions_to_ground_truth(
    predictions: List[Dict[str, any]],
    ground_truth: List[Dict[str, any]],
    iou_threshold: float = 0.5
) -> List[bool]:
    """Match predictions to ground truth using greedy IoU-based matching.

    Algorithm:
    1. Sort predictions by confidence (descending) for greedy priority
    2. For each prediction, find the ground truth box with highest IoU
    3. If IoU > iou_threshold, mark as matched (True Positive)
    4. Each ground truth can match at most one prediction (prevents double-counting)

    This greedy approach is standard for single-class object detection evaluation.
    Higher-confidence predictions get priority in matching, which aligns with
    how detectors rank their outputs.

    Args:
        predictions: List of detection dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - confidence: float (detection confidence score)
            - class_id: int (class identifier, 0 for face)
        ground_truth: List of ground truth dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - class_id: int (class identifier)
        iou_threshold: Float (default 0.5) minimum IoU for a valid match

    Returns:
        List of bools (same length as predictions, in confidence-sorted order):
            True = matched to a ground truth box (True Positive)
            False = unmatched (False Positive)

    Example:
        >>> preds = [
        ...     {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        ...     {"bbox": [600, 600, 700, 700], "confidence": 0.30, "class_id": 0},
        ... ]
        >>> gt = [{"bbox": [100, 100, 200, 200], "class_id": 0}]
        >>> matches = match_predictions_to_ground_truth(preds, gt, iou_threshold=0.5)
        >>> print(matches)  # [True, False]
    """
    if len(predictions) == 0 or len(ground_truth) == 0:
        return [False] * len(predictions)

    # Sort predictions by confidence (descending)
    sorted_indices = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i]["confidence"],
        reverse=True
    )

    # Track which ground truth boxes have been matched
    matched_gt_indices = set()
    # Results in sorted order
    match_results = [False] * len(predictions)

    for pred_idx in sorted_indices:
        pred = predictions[pred_idx]
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(ground_truth):
            # Skip already matched ground truth
            if gt_idx in matched_gt_indices:
                continue

            # Skip different classes
            if pred["class_id"] != gt["class_id"]:
                continue

            iou = compute_iou(pred["bbox"], gt["bbox"])

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            match_results[pred_idx] = True
            matched_gt_indices.add(best_gt_idx)

    return match_results


def compute_auc_roc(
    predictions: List[Dict[str, any]],
    ground_truth: List[Dict[str, any]],
    iou_threshold: float = 0.5
) -> Dict[str, any]:
    """Compute AUC (Area Under ROC Curve) treating detection as binary classification.

    This function converts object detection results into a binary classification problem:
    - Each prediction is treated as a binary decision (face detected or not)
    - y_true: 1 if prediction matched a ground truth box (TP), 0 if unmatched (FP)
    - y_scores: Confidence scores for all predictions

    The ROC curve plots True Positive Rate vs False Positive Rate at varying
    confidence thresholds, and AUC measures the overall discrimination ability.

    AUC interpretation:
    - AUC = 1.0: Perfect classifier (all TPs have higher confidence than all FPs)
    - AUC = 0.5: Random classifier (no discrimination between TPs and FPs)
    - AUC < 0.5: Worse than random

    Args:
        predictions: List of detection dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - confidence: float (detection confidence score)
            - class_id: int (class identifier)
        ground_truth: List of ground truth dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - class_id: int (class identifier)
        iou_threshold: Float (default 0.5) for TP/FP classification

    Returns:
        Dict with keys:
            - auc: float (AUC score, 0.0 if computation not possible)
            - fpr: np.ndarray (False Positive Rates at each threshold)
            - tpr: np.ndarray (True Positive Rates at each threshold)
            - thresholds: np.ndarray (Confidence thresholds)

    Raises:
        ImportError: If scikit-learn is not available

    Example:
        >>> preds = [
        ...     {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        ...     {"bbox": [600, 600, 700, 700], "confidence": 0.10, "class_id": 0},
        ... ]
        >>> gt = [{"bbox": [100, 100, 200, 200], "class_id": 0}]
        >>> result = compute_auc_roc(preds, gt)
        >>> print(f"AUC: {result['auc']:.4f}")
    """
    if not SKLEARN_AVAILABLE:
        raise ImportError(
            "scikit-learn is required for AUC/ROC computation. "
            "Install it with: pip install scikit-learn"
        )

    # Edge case: no predictions
    if len(predictions) == 0:
        return {
            "auc": 0.0,
            "fpr": np.array([0.0, 1.0]),
            "tpr": np.array([0.0, 1.0]),
            "thresholds": np.array([1.0, 0.0])
        }

    # Edge case: no ground truth (all predictions are FP)
    if len(ground_truth) == 0:
        return {
            "auc": 0.0,
            "fpr": np.array([0.0, 1.0]),
            "tpr": np.array([0.0, 1.0]),
            "thresholds": np.array([1.0, 0.0])
        }

    # Match predictions to ground truth using greedy IoU matching
    match_results = match_predictions_to_ground_truth(
        predictions, ground_truth, iou_threshold
    )

    # Create binary labels: 1 for matched (TP), 0 for unmatched (FP)
    y_true = np.array([1 if matched else 0 for matched in match_results])

    # Confidence scores for all predictions
    y_scores = np.array([pred["confidence"] for pred in predictions])

    # Check if both classes are present (scikit-learn requirement)
    unique_labels = np.unique(y_true)
    if len(unique_labels) < 2:
        # Only one class present - AUC is undefined
        # Return 0.0 for all-TP (perfect but no negatives) or all-FP (worst case)
        return {
            "auc": 0.0,
            "fpr": np.array([0.0, 1.0]),
            "tpr": np.array([0.0, 1.0]),
            "thresholds": np.array([1.0, 0.0])
        }

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    # Compute AUC
    auc_score = roc_auc_score(y_true, y_scores)

    return {
        "auc": float(auc_score),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds
    }


def compute_confusion_matrix(
    predictions: List[Dict[str, any]],
    ground_truth: List[Dict[str, any]],
    total_images: int,
    iou_threshold: float = 0.5
) -> Dict[str, any]:
    """Compute confusion matrix with IoU-based matching for object detection.

    Classifies each prediction as True Positive (TP) or False Positive (FP)
    using greedy IoU matching, and counts unmatched ground truth as False
    Negatives (FN). True Negatives (TN) represent the remaining capacity
    in the dataset (total_images - TP - FP - FN).

    Confusion matrix layout:
        [[TN, FP],
         [FN, TP]]

    Count definitions for object detection:
    - TP: Predictions matched to ground truth with IoU > threshold
    - FP: Predictions not matching any ground truth (IoU <= threshold or no match)
    - FN: Ground truth boxes with no matching prediction
    - TN: total_images - (TP + FP + FN), representing background/unoccupied slots

    Args:
        predictions: List of detection dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - confidence: float (detection confidence score)
            - class_id: int (class identifier)
        ground_truth: List of ground truth dicts with keys:
            - bbox: [x1, y1, x2, y2] (absolute coordinates)
            - class_id: int (class identifier)
        total_images: Int, total number of images/slots in the dataset.
            Used for TN calculation: TN = total_images - (TP + FP + FN)
        iou_threshold: Float (default 0.5) for TP/FP classification

    Returns:
        Dict with keys:
            - tp: int (True Positive count)
            - fp: int (False Positive count)
            - fn: int (False Negative count)
            - tn: int (True Negative count)
            - confusion_matrix: np.ndarray shape (2, 2) [[TN, FP], [FN, TP]]

    Example:
        >>> preds = [
        ...     {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        ...     {"bbox": [600, 600, 700, 700], "confidence": 0.30, "class_id": 0},
        ... ]
        >>> gt = [{"bbox": [100, 100, 200, 200], "class_id": 0}]
        >>> result = compute_confusion_matrix(preds, gt, total_images=100)
        >>> print(f"TP={result['tp']}, FP={result['fp']}, FN={result['fn']}, TN={result['tn']}")
        # TP=1, FP=1, FN=0, TN=98
    """
    # Match predictions to ground truth using greedy IoU matching
    match_results = match_predictions_to_ground_truth(
        predictions, ground_truth, iou_threshold
    )

    # Count TP and FP from match results
    tp = sum(1 for matched in match_results if matched)
    fp = sum(1 for matched in match_results if not matched)

    # Count FN: ground truth boxes that were not matched
    fn = len(ground_truth) - tp

    # Count TN: remaining slots in the dataset
    tn = max(0, total_images - (tp + fp + fn))

    # Create confusion matrix: [[TN, FP], [FN, TP]]
    confusion_matrix = np.array([[tn, fp], [fn, tp]])

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "confusion_matrix": confusion_matrix
    }
