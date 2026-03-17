"""
Metric visualization for YOLOv4 face detection evaluation.

Generates Precision-Recall curves and ROC curves from detection results.
Uses compute_metrics module for IoU matching and AUC computation.
Designed for headless environments using Agg backend.

Exports:
    plot_pr_curve: Precision-Recall curve with AP score annotation
    plot_roc_curve: ROC curve with AUC score in legend

Requirements: INF-04, INF-05
"""

import argparse
import json
from typing import Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from sklearn.metrics import average_precision_score, precision_recall_curve

from scripts.compute_metrics import (
    compute_auc_roc,
    match_predictions_to_ground_truth,
)


def plot_pr_curve(
    predictions: List[Dict],
    ground_truth: List[Dict],
    output_path: str,
    iou_threshold: float = 0.5,
    show: bool = False,
) -> plt.Figure:
    """Plot Precision-Recall curve with Average Precision annotation.

    Converts detection results to binary classification labels via IoU matching,
    then computes precision-recall curve and average precision score.

    Args:
        predictions: List of detection dicts with bbox, confidence, class_id
        ground_truth: List of ground truth dicts with bbox, class_id
        output_path: File path for saved PNG
        iou_threshold: IoU threshold for TP/FP matching (default 0.5)
        show: If True, display plot interactively

    Returns:
        matplotlib Figure object

    Example:
        >>> fig = plot_pr_curve(preds, gt, "output/pr_curve.png")
    """
    sns.set_style("whitegrid")

    # Match predictions to ground truth to get binary labels
    match_results = match_predictions_to_ground_truth(
        predictions, ground_truth, iou_threshold
    )

    y_true = np.array([1 if m else 0 for m in match_results])
    y_scores = np.array([p["confidence"] for p in predictions])

    # Compute precision-recall curve
    if len(np.unique(y_true)) < 2:
        # Edge case: only one class present
        precision_vals = np.array([1.0, 0.0])
        recall_vals = np.array([0.0, 1.0])
        ap = float(np.mean(y_true))
    else:
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_scores)
        ap = average_precision_score(y_true, y_scores)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(recall_vals, precision_vals, color="#3498db", linewidth=2)
    ax.fill_between(recall_vals, precision_vals, alpha=0.2, color="#3498db")

    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve (AP={ap:.3f})", fontsize=14, fontweight="bold")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    return fig


def plot_roc_curve(
    predictions: List[Dict],
    ground_truth: List[Dict],
    output_path: str,
    iou_threshold: float = 0.5,
    show: bool = False,
) -> plt.Figure:
    """Plot ROC curve with AUC score in legend.

    Uses compute_auc_roc() from compute_metrics to obtain FPR, TPR, and AUC
    values, then renders the ROC curve with a random classifier reference line.

    Args:
        predictions: List of detection dicts with bbox, confidence, class_id
        ground_truth: List of ground truth dicts with bbox, class_id
        output_path: File path for saved PNG
        iou_threshold: IoU threshold for TP/FP matching (default 0.5)
        show: If True, display plot interactively

    Returns:
        matplotlib Figure object

    Example:
        >>> fig = plot_roc_curve(preds, gt, "output/roc_curve.png")
    """
    sns.set_style("whitegrid")

    roc_data = compute_auc_roc(predictions, ground_truth, iou_threshold)
    fpr = roc_data["fpr"]
    tpr = roc_data["tpr"]
    auc_score = roc_data["auc"]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        fpr, tpr,
        color="#e74c3c",
        linewidth=2,
        label=f"ROC Curve (AUC = {auc_score:.3f})",
    )
    ax.plot(
        [0, 1], [0, 1],
        color="gray",
        linewidth=1,
        linestyle="--",
        label="Random Classifier",
    )

    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve - Face Detection", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)

    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot evaluation metric curves")
    parser.add_argument(
        "--predictions-json",
        type=str,
        required=True,
        help="Path to JSON file with predictions list",
    )
    parser.add_argument(
        "--ground-truth-json",
        type=str,
        required=True,
        help="Path to JSON file with ground truth list",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for output PNG files",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for matching (default 0.5)",
    )
    args = parser.parse_args()

    with open(args.predictions_json, "r") as f:
        preds = json.load(f)
    with open(args.ground_truth_json, "r") as f:
        gt = json.load(f)

    from pathlib import Path
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_pr_curve(preds, gt, str(out / "pr_curve.png"), args.iou_threshold)
    plot_roc_curve(preds, gt, str(out / "roc_curve.png"), args.iou_threshold)
    print(f"Metric curves saved to {args.output_dir}")
