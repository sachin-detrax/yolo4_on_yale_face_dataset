"""
Test suite for Phase 4 evaluation metrics.

This module contains unit and integration tests for all evaluation requirements:
- EVAL-01: Precision, Recall, F1-Score computation
- EVAL-02: mAP@0.5 computation with COCO evaluator
- EVAL-03: AUC (ROC curve) computation
- EVAL-04: Confusion matrix generation with IoU matching
- EVAL-05: K-Fold result aggregation with confidence intervals

All tests are currently stubbed and marked with pytest.mark.skip.
Implementations will be added in subsequent plans (04-01 through 04-05).
"""

import pytest
import numpy as np


# ===== EVAL-01: Precision, Recall, F1-Score Tests =====

def test_precision_recall_compute():
    """Test Precision and Recall computation from TP/FP/FN counts.

    Precision = TP / (TP + FP)
    Recall = TP / (TP + FN)

    Requirements: EVAL-01
    """
    from scripts.compute_metrics import compute_precision_recall_f1

    # Create predictions and ground truth with known overlap
    # 8 predictions match ground truth (TP), 2 don't (FP), 3 ground truth unmatched (FN)
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},  # TP
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},  # TP
        {"bbox": [150, 300, 250, 400], "confidence": 0.90, "class_id": 0},  # TP
        {"bbox": [350, 350, 450, 450], "confidence": 0.75, "class_id": 0},  # TP
        {"bbox": [50, 50, 150, 150], "confidence": 0.80, "class_id": 0},   # TP
        {"bbox": [400, 50, 500, 150], "confidence": 0.70, "class_id": 0},   # TP
        {"bbox": [100, 400, 200, 500], "confidence": 0.65, "class_id": 0},  # TP
        {"bbox": [300, 450, 400, 550], "confidence": 0.55, "class_id": 0},  # TP
        {"bbox": [500, 100, 600, 200], "confidence": 0.50, "class_id": 0},  # FP (no match)
        {"bbox": [600, 300, 700, 400], "confidence": 0.45, "class_id": 0},  # FP (no match)
    ]

    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
        {"bbox": [350, 350, 450, 450], "class_id": 0},
        {"bbox": [50, 50, 150, 150], "class_id": 0},
        {"bbox": [400, 50, 500, 150], "class_id": 0},
        {"bbox": [100, 400, 200, 500], "class_id": 0},
        {"bbox": [300, 450, 400, 550], "class_id": 0},
        {"bbox": [550, 400, 650, 500], "class_id": 0},  # FN (no prediction)
        {"bbox": [200, 250, 300, 350], "class_id": 0},  # FN (no prediction)
        {"bbox": [450, 500, 550, 600], "class_id": 0},  # FN (no prediction)
    ]

    result = compute_precision_recall_f1(predictions, ground_truth, iou_threshold=0.5)

    # TP=8, FP=2, FN=3
    # Precision = 8/(8+2) = 0.8
    # Recall = 8/(8+3) = 0.727
    assert abs(result["precision"] - 0.8) < 0.01, f"Expected precision ~0.8, got {result['precision']}"
    assert abs(result["recall"] - 0.727) < 0.01, f"Expected recall ~0.727, got {result['recall']}"
    assert result["tp"] == 8, f"Expected TP=8, got {result['tp']}"
    assert result["fp"] == 2, f"Expected FP=2, got {result['fp']}"
    assert result["fn"] == 3, f"Expected FN=3, got {result['fn']}"


def test_f1_score_compute():
    """Test F1-Score computation from Precision and Recall.

    F1-Score = 2 * Precision * Recall / (Precision + Recall)

    Requirements: EVAL-01
    """
    from scripts.compute_metrics import compute_precision_recall_f1

    # Create predictions and ground truth
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},
        {"bbox": [150, 300, 250, 400], "confidence": 0.90, "class_id": 0},
        {"bbox": [350, 350, 450, 450], "confidence": 0.75, "class_id": 0},
        {"bbox": [50, 50, 150, 150], "confidence": 0.80, "class_id": 0},
        {"bbox": [400, 50, 500, 150], "confidence": 0.70, "class_id": 0},
        {"bbox": [100, 400, 200, 500], "confidence": 0.65, "class_id": 0},
        {"bbox": [300, 450, 400, 550], "confidence": 0.55, "class_id": 0},
    ]

    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
        {"bbox": [350, 350, 450, 450], "class_id": 0},
        {"bbox": [50, 50, 150, 150], "class_id": 0},
        {"bbox": [400, 50, 500, 150], "class_id": 0},
        {"bbox": [100, 400, 200, 500], "class_id": 0},
        {"bbox": [300, 450, 400, 550], "class_id": 0},
    ]

    result = compute_precision_recall_f1(predictions, ground_truth, iou_threshold=0.5)

    # Perfect predictions: TP=8, FP=0, FN=0
    # Precision = 8/(8+0) = 1.0
    # Recall = 8/(8+0) = 1.0
    # F1 = 2*1.0*1.0/(1.0+1.0) = 1.0
    assert abs(result["precision"] - 1.0) < 0.01, f"Expected precision=1.0, got {result['precision']}"
    assert abs(result["recall"] - 1.0) < 0.01, f"Expected recall=1.0, got {result['recall']}"
    assert abs(result["f1"] - 1.0) < 0.01, f"Expected F1=1.0, got {result['f1']}"
    assert result["tp"] == 8, f"Expected TP=8, got {result['tp']}"
    assert result["fp"] == 0, f"Expected FP=0, got {result['fp']}"
    assert result["fn"] == 0, f"Expected FN=0, got {result['fn']}"


# ===== EVAL-02: mAP@0.5 Tests =====

def test_map_50_compute():
    """Test mAP@0.5 computation from detections and ground truth.

    mAP@0.5 = Mean Average Precision at IoU threshold 0.5

    Requirements: EVAL-02
    """
    from scripts.compute_metrics import compute_map_at_50

    # Create predictions and ground truth
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},
        {"bbox": [150, 300, 250, 400], "confidence": 0.90, "class_id": 0},
        {"bbox": [350, 350, 450, 450], "confidence": 0.75, "class_id": 0},
        {"bbox": [50, 50, 150, 150], "confidence": 0.80, "class_id": 0},
    ]

    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
        {"bbox": [350, 350, 450, 450], "class_id": 0},
        {"bbox": [50, 50, 150, 150], "class_id": 0},
    ]

    map_score = compute_map_at_50(predictions, ground_truth, iou_threshold=0.5)

    # Perfect predictions should give mAP close to 1.0
    assert map_score > 0.9, f"Expected mAP > 0.9, got {map_score}"


def test_map_with_coco_evaluator():
    """Test mAP computation using pycocotools.COCOeval.

    Integration test with COCO format annotations and detections.

    Requirements: EVAL-02
    """
    from scripts.compute_metrics import compute_map_at_50, convert_to_coco_format

    # Create predictions and ground truth
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},
        {"bbox": [150, 300, 250, 400], "confidence": 0.90, "class_id": 0},
    ]

    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
    ]

    # Test COCO format conversion
    coco_pred = convert_to_coco_format(predictions, is_ground_truth=False)
    coco_gt = convert_to_coco_format(ground_truth, is_ground_truth=True)

    # Verify COCO format
    assert len(coco_pred) == 3, f"Expected 3 COCO predictions, got {len(coco_pred)}"
    assert len(coco_gt) == 3, f"Expected 3 COCO ground truth, got {len(coco_gt)}"
    assert "image_id" in coco_pred[0], "Missing image_id in COCO prediction"
    assert "score" in coco_pred[0], "Missing score in COCO prediction"
    assert "iscrowd" in coco_gt[0], "Missing iscrowd in COCO ground truth"

    # Test mAP computation
    map_score = compute_map_at_50(predictions, ground_truth, iou_threshold=0.5)

    # Perfect predictions should give mAP close to 1.0
    assert map_score > 0.9, f"Expected mAP > 0.9, got {map_score}"


def test_kfold_map_aggregation():
    """Test K-Fold mAP aggregation (mean +/- standard deviation).

    Uses aggregate_kfold_metrics() to aggregate mAP@0.5 across 5 folds.

    Requirements: EVAL-02, EVAL-05
    """
    from scripts.aggregate_metrics import aggregate_kfold_metrics

    # Mock mAP values across 5 folds
    fold_results = {
        f"fold_{i}": {"map_50": score}
        for i, score in enumerate([0.72, 0.78, 0.75, 0.80, 0.76])
    }

    aggregated = aggregate_kfold_metrics(fold_results)

    expected_mean = np.mean([0.72, 0.78, 0.75, 0.80, 0.76])
    expected_std = np.std([0.72, 0.78, 0.75, 0.80, 0.76], ddof=1)

    assert abs(aggregated["map_50"]["mean"] - expected_mean) < 1e-5
    assert abs(aggregated["map_50"]["std"] - expected_std) < 1e-5


# ===== EVAL-03: AUC (ROC Curve) Tests =====

def test_auc_compute():
    """Test AUC computation for object detection using IoU-based matching.

    Tests compute_auc_roc() with perfect separation, random, and poor classifiers.
    AUC = Area Under ROC Curve, computed via sklearn.metrics.roc_auc_score.

    Requirements: EVAL-03
    """
    from scripts.compute_metrics import compute_auc_roc

    # Test 1: Perfect separation - all high-confidence predictions match ground truth
    predictions_perfect = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.90, "class_id": 0},
        {"bbox": [150, 300, 250, 400], "confidence": 0.85, "class_id": 0},
        {"bbox": [350, 350, 450, 450], "confidence": 0.80, "class_id": 0},
        # FP predictions with low confidence
        {"bbox": [600, 600, 700, 700], "confidence": 0.15, "class_id": 0},
        {"bbox": [700, 700, 800, 800], "confidence": 0.10, "class_id": 0},
    ]
    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
        {"bbox": [350, 350, 450, 450], "class_id": 0},
    ]
    result = compute_auc_roc(predictions_perfect, ground_truth, iou_threshold=0.5)
    assert result["auc"] >= 0.9, f"Expected AUC >= 0.9 for perfect separation, got {result['auc']}"

    # Test 2: Random classifier - all same confidence
    predictions_random = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.5, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.5, "class_id": 0},
        {"bbox": [600, 600, 700, 700], "confidence": 0.5, "class_id": 0},
        {"bbox": [700, 700, 800, 800], "confidence": 0.5, "class_id": 0},
    ]
    gt_random = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
    ]
    result_random = compute_auc_roc(predictions_random, gt_random, iou_threshold=0.5)
    assert abs(result_random["auc"] - 0.5) < 0.15, \
        f"Expected AUC ~0.5 for random classifier, got {result_random['auc']}"

    # Test 3: ROC curve arrays returned
    assert "fpr" in result, "Missing fpr in result"
    assert "tpr" in result, "Missing tpr in result"
    assert "thresholds" in result, "Missing thresholds in result"
    assert len(result["fpr"]) == len(result["tpr"]), "fpr and tpr must have same length"

    # Test 4: Edge case - only one class in labels (all TPs or all FPs)
    predictions_all_tp = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},
    ]
    gt_all_tp = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
    ]
    result_one_class = compute_auc_roc(predictions_all_tp, gt_all_tp, iou_threshold=0.5)
    # When only one class exists, function should handle gracefully (return 0.0 or similar)
    assert "auc" in result_one_class, "Should handle single-class case"

    # Test 5: Empty predictions
    result_empty = compute_auc_roc([], ground_truth, iou_threshold=0.5)
    assert result_empty["auc"] == 0.0, "Empty predictions should return AUC=0.0"


def test_roc_curve_generation():
    """Test ROC curve generation returns correct fpr, tpr, thresholds arrays.

    Uses compute_auc_roc() which returns ROC curve data.

    Requirements: EVAL-03
    """
    from scripts.compute_metrics import compute_auc_roc

    # Predictions with mix of TPs and FPs at varying confidences
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},  # TP
        {"bbox": [300, 150, 400, 250], "confidence": 0.85, "class_id": 0},  # TP
        {"bbox": [150, 300, 250, 400], "confidence": 0.75, "class_id": 0},  # TP
        {"bbox": [600, 600, 700, 700], "confidence": 0.40, "class_id": 0},  # FP
        {"bbox": [700, 700, 800, 800], "confidence": 0.20, "class_id": 0},  # FP
    ]
    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
    ]

    result = compute_auc_roc(predictions, ground_truth, iou_threshold=0.5)

    fpr = result["fpr"]
    tpr = result["tpr"]
    thresholds = result["thresholds"]

    # ROC curve properties
    assert len(fpr) > 0, "fpr should not be empty"
    assert len(tpr) > 0, "tpr should not be empty"
    assert fpr[0] == 0.0, f"First FPR should be 0.0, got {fpr[0]}"
    assert tpr[-1] == 1.0, f"Last TPR should be 1.0, got {tpr[-1]}"

    # FPR and TPR should be monotonically non-decreasing
    for i in range(1, len(fpr)):
        assert fpr[i] >= fpr[i-1], "FPR should be monotonically non-decreasing"
    for i in range(1, len(tpr)):
        assert tpr[i] >= tpr[i-1], "TPR should be monotonically non-decreasing"

    # AUC should be high for this well-separated case
    assert result["auc"] > 0.8, f"Expected AUC > 0.8, got {result['auc']}"


# ===== EVAL-04: Confusion Matrix Tests =====

def test_confusion_matrix_compute():
    """Test confusion matrix computation from detections and ground truth.

    Tests compute_confusion_matrix() with various scenarios including
    partial matches, perfect detections, no detections, and empty predictions.

    Requirements: EVAL-04
    """
    from scripts.compute_metrics import compute_confusion_matrix

    # Test 1: Mixed results - TP=8, FP=2, FN=2
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},  # TP
        {"bbox": [300, 150, 400, 250], "confidence": 0.90, "class_id": 0},  # TP
        {"bbox": [150, 300, 250, 400], "confidence": 0.85, "class_id": 0},  # TP
        {"bbox": [350, 350, 450, 450], "confidence": 0.80, "class_id": 0},  # TP
        {"bbox": [50, 50, 150, 150], "confidence": 0.75, "class_id": 0},    # TP
        {"bbox": [400, 50, 500, 150], "confidence": 0.70, "class_id": 0},   # TP
        {"bbox": [100, 400, 200, 500], "confidence": 0.65, "class_id": 0},  # TP
        {"bbox": [300, 450, 400, 550], "confidence": 0.60, "class_id": 0},  # TP
        {"bbox": [600, 600, 700, 700], "confidence": 0.40, "class_id": 0},  # FP
        {"bbox": [700, 700, 800, 800], "confidence": 0.30, "class_id": 0},  # FP
    ]
    ground_truth = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
        {"bbox": [150, 300, 250, 400], "class_id": 0},
        {"bbox": [350, 350, 450, 450], "class_id": 0},
        {"bbox": [50, 50, 150, 150], "class_id": 0},
        {"bbox": [400, 50, 500, 150], "class_id": 0},
        {"bbox": [100, 400, 200, 500], "class_id": 0},
        {"bbox": [300, 450, 400, 550], "class_id": 0},
        {"bbox": [550, 400, 650, 500], "class_id": 0},   # FN (no matching prediction)
        {"bbox": [200, 250, 300, 350], "class_id": 0},   # FN (no matching prediction)
    ]

    result = compute_confusion_matrix(predictions, ground_truth, total_images=100)
    assert result["tp"] == 8, f"Expected TP=8, got {result['tp']}"
    assert result["fp"] == 2, f"Expected FP=2, got {result['fp']}"
    assert result["fn"] == 2, f"Expected FN=2, got {result['fn']}"
    # TN = total_images - (TP + FP + FN) for detection context
    assert result["tn"] == 88, f"Expected TN=88, got {result['tn']}"

    # Test 2: Perfect detections
    perfect_preds = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},
        {"bbox": [300, 150, 400, 250], "confidence": 0.90, "class_id": 0},
    ]
    perfect_gt = [
        {"bbox": [100, 100, 200, 200], "class_id": 0},
        {"bbox": [300, 150, 400, 250], "class_id": 0},
    ]
    result_perfect = compute_confusion_matrix(perfect_preds, perfect_gt, total_images=100)
    assert result_perfect["tp"] == 2, f"Expected TP=2, got {result_perfect['tp']}"
    assert result_perfect["fp"] == 0, f"Expected FP=0, got {result_perfect['fp']}"
    assert result_perfect["fn"] == 0, f"Expected FN=0, got {result_perfect['fn']}"
    assert result_perfect["tn"] == 98, f"Expected TN=98, got {result_perfect['tn']}"

    # Test 3: No detections
    result_no_det = compute_confusion_matrix([], perfect_gt, total_images=100)
    assert result_no_det["tp"] == 0, f"Expected TP=0, got {result_no_det['tp']}"
    assert result_no_det["fp"] == 0, f"Expected FP=0, got {result_no_det['fp']}"
    assert result_no_det["fn"] == 2, f"Expected FN=2, got {result_no_det['fn']}"
    assert result_no_det["tn"] == 98, f"Expected TN=98, got {result_no_det['tn']}"

    # Test 4: Confusion matrix shape
    assert result["confusion_matrix"].shape == (2, 2), \
        f"Expected shape (2,2), got {result['confusion_matrix'].shape}"
    # Format: [[TN, FP], [FN, TP]]
    assert result["confusion_matrix"][0][0] == result["tn"]
    assert result["confusion_matrix"][0][1] == result["fp"]
    assert result["confusion_matrix"][1][0] == result["fn"]
    assert result["confusion_matrix"][1][1] == result["tp"]


def test_iou_matching():
    """Test IoU calculation and greedy matching algorithm.

    Tests compute_iou() for correctness and match_predictions_to_ground_truth()
    for proper greedy matching behavior.

    Requirements: EVAL-04
    """
    from scripts.compute_metrics import compute_iou, match_predictions_to_ground_truth

    # Test 1: IoU computation
    box_a = [100, 100, 200, 200]
    box_b = [150, 150, 250, 250]
    # Intersection: [150,150,200,200] -> 50x50 = 2500
    # Union: 10000 + 10000 - 2500 = 17500
    # IoU: 2500/17500 = 0.142857
    iou = compute_iou(box_a, box_b)
    assert abs(iou - 0.142857) < 1e-5, f"Expected IoU ~0.142857, got {iou}"

    # Test 2: Perfect overlap
    iou_perfect = compute_iou([0, 0, 100, 100], [0, 0, 100, 100])
    assert abs(iou_perfect - 1.0) < 1e-5, f"Expected IoU=1.0, got {iou_perfect}"

    # Test 3: No overlap
    iou_none = compute_iou([0, 0, 50, 50], [100, 100, 200, 200])
    assert iou_none == 0.0, f"Expected IoU=0.0, got {iou_none}"

    # Test 4: Greedy matching - higher confidence gets priority
    predictions = [
        {"bbox": [100, 100, 200, 200], "confidence": 0.95, "class_id": 0},  # Should match
        {"bbox": [105, 105, 205, 205], "confidence": 0.50, "class_id": 0},  # Should NOT match (gt already taken)
        {"bbox": [600, 600, 700, 700], "confidence": 0.30, "class_id": 0},  # FP
    ]
    gt = [{"bbox": [100, 100, 200, 200], "class_id": 0}]

    matches = match_predictions_to_ground_truth(predictions, gt, iou_threshold=0.5)
    assert matches[0] is True, "High-confidence prediction should match"
    assert matches[1] is False, "Low-confidence overlapping prediction should not match (gt taken)"
    assert matches[2] is False, "Non-overlapping prediction should not match"

    # Test 5: Empty predictions
    empty_matches = match_predictions_to_ground_truth([], gt, iou_threshold=0.5)
    assert empty_matches == [], "Empty predictions should return empty list"


# ===== EVAL-05: K-Fold Aggregation Tests =====

def test_kfold_aggregation():
    """Test K-Fold result aggregation (mean +/- standard deviation).

    Aggregates metrics across 5 folds: precision, recall, f1, map_50, auc.
    Uses aggregate_kfold_metrics() which computes mean, std, and 95% CI for each metric.

    Requirements: EVAL-05
    """
    from scripts.aggregate_metrics import aggregate_kfold_metrics

    # Test 1: Aggregate 5-fold metrics with known values
    fold_results = {
        "fold_0": {"precision": 0.85, "recall": 0.82, "f1": 0.83, "map_50": 0.78, "auc": 0.92},
        "fold_1": {"precision": 0.82, "recall": 0.80, "f1": 0.81, "map_50": 0.75, "auc": 0.90},
        "fold_2": {"precision": 0.88, "recall": 0.85, "f1": 0.86, "map_50": 0.80, "auc": 0.93},
        "fold_3": {"precision": 0.80, "recall": 0.78, "f1": 0.79, "map_50": 0.73, "auc": 0.89},
        "fold_4": {"precision": 0.87, "recall": 0.84, "f1": 0.85, "map_50": 0.79, "auc": 0.91},
    }

    aggregated = aggregate_kfold_metrics(fold_results)

    # Verify precision: mean of [0.85, 0.82, 0.88, 0.80, 0.87] = 0.844
    precision_values = [0.85, 0.82, 0.88, 0.80, 0.87]
    expected_p_mean = np.mean(precision_values)
    expected_p_std = np.std(precision_values, ddof=1)
    assert abs(aggregated["precision"]["mean"] - expected_p_mean) < 1e-5, \
        f"Expected precision mean={expected_p_mean}, got {aggregated['precision']['mean']}"
    assert abs(aggregated["precision"]["std"] - expected_p_std) < 1e-5, \
        f"Expected precision std={expected_p_std}, got {aggregated['precision']['std']}"

    # Verify all metrics present
    for metric in ["precision", "recall", "f1", "map_50", "auc"]:
        assert metric in aggregated, f"Missing metric: {metric}"
        assert "mean" in aggregated[metric], f"Missing mean for {metric}"
        assert "std" in aggregated[metric], f"Missing std for {metric}"
        assert "ci_lower" in aggregated[metric], f"Missing ci_lower for {metric}"
        assert "ci_upper" in aggregated[metric], f"Missing ci_upper for {metric}"

    # Verify num_folds
    assert aggregated["num_folds"] == 5, f"Expected num_folds=5, got {aggregated['num_folds']}"

    # Verify CI bounds: ci_lower < mean < ci_upper
    for metric in ["precision", "recall", "f1", "map_50", "auc"]:
        assert aggregated[metric]["ci_lower"] < aggregated[metric]["mean"], \
            f"ci_lower should be < mean for {metric}"
        assert aggregated[metric]["ci_upper"] > aggregated[metric]["mean"], \
            f"ci_upper should be > mean for {metric}"

    # Test 2: High variance F1 values
    fold_results_var = {
        "fold_0": {"f1": 0.7},
        "fold_1": {"f1": 0.9},
        "fold_2": {"f1": 0.6},
        "fold_3": {"f1": 0.8},
        "fold_4": {"f1": 0.75},
    }
    agg_var = aggregate_kfold_metrics(fold_results_var)
    f1_values = [0.7, 0.9, 0.6, 0.8, 0.75]
    assert abs(agg_var["f1"]["mean"] - np.mean(f1_values)) < 1e-5
    assert abs(agg_var["f1"]["std"] - np.std(f1_values, ddof=1)) < 1e-5

    # Test 3: Single fold edge case
    fold_results_single = {
        "fold_0": {"precision": 0.85, "recall": 0.82},
    }
    agg_single = aggregate_kfold_metrics(fold_results_single)
    assert agg_single["precision"]["mean"] == 0.85
    assert agg_single["precision"]["std"] == 0.0
    assert agg_single["precision"]["ci_lower"] == 0.85
    assert agg_single["precision"]["ci_upper"] == 0.85
    assert agg_single["num_folds"] == 1


def test_confidence_intervals():
    """Test 95% confidence interval computation.

    CI formula: mean +/- z * (std / sqrt(n)), where z=1.96 for 95% CI.
    Uses compute_confidence_interval() from aggregate_metrics module.

    Requirements: EVAL-05
    """
    from scripts.aggregate_metrics import compute_confidence_interval

    # Test 1: Standard 5-fold case
    values = [0.85, 0.82, 0.88, 0.80, 0.87]
    result = compute_confidence_interval(values, confidence=0.95)

    expected_mean = np.mean(values)
    expected_std = np.std(values, ddof=1)
    sem = expected_std / np.sqrt(len(values))
    z = 1.96  # approximate z-score for 95% CI
    expected_ci_lower = expected_mean - z * sem
    expected_ci_upper = expected_mean + z * sem

    assert abs(result["mean"] - expected_mean) < 1e-5
    assert abs(result["std"] - expected_std) < 1e-5
    assert abs(result["ci_lower"] - expected_ci_lower) < 0.01  # tolerance for z-score precision
    assert abs(result["ci_upper"] - expected_ci_upper) < 0.01

    # Test 2: Higher variance values
    values_var = [0.72, 0.78, 0.75, 0.80, 0.76]
    result_var = compute_confidence_interval(values_var, confidence=0.95)
    assert result_var["ci_lower"] < result_var["mean"]
    assert result_var["ci_upper"] > result_var["mean"]
    # Wider CI due to larger spread
    ci_width_var = result_var["ci_upper"] - result_var["ci_lower"]
    assert ci_width_var > 0, "CI width should be positive"

    # Test 3: Single value edge case
    result_single = compute_confidence_interval([0.85], confidence=0.95)
    assert result_single["mean"] == 0.85
    assert result_single["std"] == 0.0
    assert result_single["ci_lower"] == 0.85
    assert result_single["ci_upper"] == 0.85

    # Test 4: 99% confidence interval (wider than 95%)
    result_99 = compute_confidence_interval(values, confidence=0.99)
    ci_width_95 = result["ci_upper"] - result["ci_lower"]
    ci_width_99 = result_99["ci_upper"] - result_99["ci_lower"]
    assert ci_width_99 > ci_width_95, "99% CI should be wider than 95% CI"

    # Test 5: 90% confidence interval (narrower than 95%)
    result_90 = compute_confidence_interval(values, confidence=0.90)
    ci_width_90 = result_90["ci_upper"] - result_90["ci_lower"]
    assert ci_width_90 < ci_width_95, "90% CI should be narrower than 95% CI"
