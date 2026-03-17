"""
Training loss curve visualization for YOLOv4 face detection.

Generates dual-axis plots showing training loss and validation mAP@0.5
over epochs. Designed for headless environments (Colab, CI) using Agg backend.

Exports:
    plot_loss_curves: Create dual y-axis loss/mAP plot and save to PNG

Requirements: INF-03
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def plot_loss_curves(
    training_history: Dict[str, List[float]],
    output_path: str,
    show: bool = False,
) -> plt.Figure:
    """Plot training loss and validation mAP on dual y-axes.

    Creates a publication-quality figure with:
    - Left y-axis: Training loss (red, decreasing over epochs)
    - Right y-axis: Validation mAP@0.5 (green, increasing over epochs)
    - 1-indexed epoch labels on x-axis

    Args:
        training_history: Dict with keys:
            - train_loss: List of float loss values per epoch
            - val_map: List of float mAP values per epoch
        output_path: File path for saved PNG
        show: If True, display plot interactively (default False for headless)

    Returns:
        matplotlib Figure object (figure is closed after saving to free memory)

    Example:
        >>> history = {"train_loss": [2.0, 1.5, 1.0], "val_map": [0.3, 0.5, 0.7]}
        >>> fig = plot_loss_curves(history, "output/loss.png")
    """
    sns.set_style("whitegrid")

    epochs = list(range(1, len(training_history["train_loss"]) + 1))

    fig, ax_loss = plt.subplots(figsize=(10, 6))
    ax_map = ax_loss.twinx()

    # Left axis: training loss
    ax_loss.plot(
        epochs,
        training_history["train_loss"],
        color="#e74c3c",
        linewidth=2,
        label="Training Loss",
    )
    ax_loss.set_xlabel("Epoch", fontsize=12)
    ax_loss.set_ylabel("Training Loss", fontsize=12, color="#e74c3c")
    ax_loss.tick_params(axis="y", labelcolor="#e74c3c")

    # Right axis: validation mAP
    ax_map.plot(
        epochs,
        training_history["val_map"],
        color="#2ecc71",
        linewidth=2,
        label="Validation mAP@0.5",
    )
    ax_map.set_ylabel("Validation mAP@0.5", fontsize=12, color="#2ecc71")
    ax_map.tick_params(axis="y", labelcolor="#2ecc71")

    # Title and legend
    fig.suptitle("Training Loss and Validation mAP@0.5", fontsize=14, fontweight="bold")

    # Combined legend from both axes
    lines_loss, labels_loss = ax_loss.get_legend_handles_labels()
    lines_map, labels_map = ax_map.get_legend_handles_labels()
    ax_loss.legend(lines_loss + lines_map, labels_loss + labels_map, loc="center right")

    # Save
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training loss curves")
    parser.add_argument(
        "--history-json",
        type=str,
        required=True,
        help="Path to JSON file containing training_history dict",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output PNG file path",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plot interactively",
    )
    args = parser.parse_args()

    with open(args.history_json, "r") as f:
        history = json.load(f)

    fig = plot_loss_curves(history, args.output, show=args.show)
    print(f"Loss curves saved to {args.output}")
