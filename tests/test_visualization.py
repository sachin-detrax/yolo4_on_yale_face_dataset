"""
Tests for visualization functionality (INF-03, INF-04, INF-05, INF-06).

Tests verify:
- INF-03: Loss curve visualization with dual y-axes
- INF-04: Precision-Recall curve with AP score annotation
- INF-05: ROC curve with AUC score in legend
- INF-06: Detection overlay visualization with immutability
"""

import os
import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


# INF-03: Loss curve visualization


def test_plot_loss_curves_creates_file(sample_training_history, output_dir):
    """Loss curve plot saves PNG file to specified path."""
    from scripts.visualize_training import plot_loss_curves

    output_path = os.path.join(output_dir, "loss_curves.png")
    fig = plot_loss_curves(sample_training_history, output_path)

    assert os.path.exists(output_path), "Loss curve PNG file was not created"
    assert os.path.getsize(output_path) > 0, "Loss curve PNG file is empty"
    assert isinstance(fig, Figure), "Return value should be a matplotlib Figure"


def test_plot_loss_curves_dual_axis(sample_training_history, output_dir):
    """Loss curve has train_loss on left y-axis, val_map on right y-axis."""
    from scripts.visualize_training import plot_loss_curves

    output_path = os.path.join(output_dir, "loss_curves_dual.png")
    fig = plot_loss_curves(sample_training_history, output_path)

    axes = fig.get_axes()
    assert len(axes) == 2, f"Expected 2 axes (dual y-axis), got {len(axes)}"

    # Check left axis label contains loss reference
    left_label = axes[0].get_ylabel().lower()
    assert "loss" in left_label, f"Left y-axis should mention 'loss', got '{axes[0].get_ylabel()}'"

    # Check right axis label contains map reference
    right_label = axes[1].get_ylabel().lower()
    assert "map" in right_label, f"Right y-axis should mention 'map', got '{axes[1].get_ylabel()}'"


# INF-04: Precision-Recall curve


def test_plot_pr_curve_creates_file(sample_predictions, sample_ground_truth, output_dir):
    """PR curve plot saves PNG file to specified path."""
    from scripts.visualize_metrics import plot_pr_curve

    output_path = os.path.join(output_dir, "pr_curve.png")
    fig = plot_pr_curve(sample_predictions, sample_ground_truth, output_path)

    assert os.path.exists(output_path), "PR curve PNG file was not created"
    assert os.path.getsize(output_path) > 0, "PR curve PNG file is empty"
    assert isinstance(fig, Figure), "Return value should be a matplotlib Figure"


def test_plot_pr_curve_shows_ap_score(sample_predictions, sample_ground_truth, output_dir):
    """PR curve title includes Average Precision score."""
    from scripts.visualize_metrics import plot_pr_curve

    output_path = os.path.join(output_dir, "pr_curve_ap.png")
    fig = plot_pr_curve(sample_predictions, sample_ground_truth, output_path)

    ax = fig.get_axes()[0]
    title = ax.get_title()
    assert "AP" in title or "ap" in title.lower(), (
        f"PR curve title should contain AP score, got '{title}'"
    )
    # Check that a numeric value is present in the title
    import re
    numbers = re.findall(r"\d+\.\d+", title)
    assert len(numbers) > 0, f"PR curve title should contain a numeric AP value, got '{title}'"


# INF-05: ROC curve


def test_plot_roc_curve_creates_file(sample_predictions, sample_ground_truth, output_dir):
    """ROC curve plot saves PNG file to specified path."""
    from scripts.visualize_metrics import plot_roc_curve

    output_path = os.path.join(output_dir, "roc_curve.png")
    fig = plot_roc_curve(sample_predictions, sample_ground_truth, output_path)

    assert os.path.exists(output_path), "ROC curve PNG file was not created"
    assert os.path.getsize(output_path) > 0, "ROC curve PNG file is empty"
    assert isinstance(fig, Figure), "Return value should be a matplotlib Figure"


def test_plot_roc_curve_shows_auc(sample_predictions, sample_ground_truth, output_dir):
    """ROC curve includes AUC score in legend."""
    from scripts.visualize_metrics import plot_roc_curve

    output_path = os.path.join(output_dir, "roc_curve_auc.png")
    fig = plot_roc_curve(sample_predictions, sample_ground_truth, output_path)

    ax = fig.get_axes()[0]
    legend = ax.get_legend()
    assert legend is not None, "ROC curve should have a legend"

    legend_texts = [t.get_text() for t in legend.get_texts()]
    legend_combined = " ".join(legend_texts).lower()
    assert "auc" in legend_combined, (
        f"ROC curve legend should contain AUC score, got texts: {legend_texts}"
    )


# INF-06: Detection overlay visualization


def test_draw_detections_creates_file(sample_image_path, sample_detections, output_dir):
    """Detection overlay returns an annotated image that can be saved."""
    import cv2
    from scripts.visualize_detections import draw_detections

    image = cv2.imread(sample_image_path)
    annotated = draw_detections(image, sample_detections)

    output_path = os.path.join(output_dir, "detections.png")
    cv2.imwrite(output_path, annotated)

    assert os.path.exists(output_path), "Detection overlay PNG was not created"
    assert os.path.getsize(output_path) > 0, "Detection overlay PNG is empty"
    assert annotated.shape == image.shape, "Annotated image should have same shape as input"


def test_draw_detections_shows_confidence(sample_image_path, sample_detections, output_dir):
    """Confidence score text appears on the image (verified by pixel difference)."""
    import cv2
    from scripts.visualize_detections import draw_detections

    image = cv2.imread(sample_image_path)
    annotated = draw_detections(image, sample_detections)

    # Annotated image should differ from original (boxes and text drawn)
    diff = np.abs(annotated.astype(np.int16) - image.astype(np.int16))
    assert diff.sum() > 0, "Annotated image should differ from original (confidence text drawn)"


def test_draw_detections_immutable_input(sample_image_path, sample_detections, output_dir):
    """Original image is not mutated - a new copy is returned."""
    import cv2
    from scripts.visualize_detections import draw_detections

    image = cv2.imread(sample_image_path)
    original_copy = image.copy()

    annotated = draw_detections(image, sample_detections)

    # Original image should be unchanged
    np.testing.assert_array_equal(
        image, original_copy,
        err_msg="Original image was mutated by draw_detections()"
    )
    # Annotated should be a different object
    assert annotated is not image, "draw_detections should return a new array, not the input"
