"""
K-Fold result aggregation and statistical analysis utilities.

This module provides functions for aggregating evaluation metrics across K-Fold
cross-validation folds, computing mean, standard deviation, and confidence intervals
for robust performance estimation on small datasets.

Statistical formulas:
- Mean: mu = (1/n) * sum(x_i)
- Sample standard deviation: sigma = sqrt((1/(n-1)) * sum((x_i - mu)^2))
- Standard error of mean: SEM = sigma / sqrt(n)
- Confidence interval: mu +/- z * SEM
  - 90% CI: z = 1.645
  - 95% CI: z = 1.960
  - 99% CI: z = 2.576

Key functions:
- aggregate_kfold_metrics: Aggregate metrics across K folds with mean, std, CI
- compute_confidence_interval: Compute confidence interval for a list of values

Requirements: EVAL-05
"""

import numpy as np
from typing import Dict, List, Union

# Z-score lookup table for common confidence levels.
# Used instead of scipy.stats.norm.ppf to avoid scipy dependency.
# Values from standard normal distribution table.
Z_SCORE_TABLE = {
    0.80: 1.282,
    0.85: 1.440,
    0.90: 1.645,
    0.95: 1.960,
    0.99: 2.576,
}

# Try scipy for precise z-scores; fall back to lookup table
try:
    from scipy.stats import norm as _scipy_norm
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def _get_z_score(confidence: float) -> float:
    """Get z-score for a given confidence level.

    Uses scipy.stats.norm.ppf if available, otherwise falls back to a
    lookup table for common confidence levels (0.80, 0.85, 0.90, 0.95, 0.99).

    Args:
        confidence: Confidence level as float between 0 and 1 (e.g., 0.95 for 95%).

    Returns:
        Z-score as float.

    Raises:
        ValueError: If confidence level not in lookup table and scipy unavailable.
    """
    if SCIPY_AVAILABLE:
        return float(_scipy_norm.ppf((1 + confidence) / 2))

    if confidence in Z_SCORE_TABLE:
        return Z_SCORE_TABLE[confidence]

    # Find nearest confidence level in table
    nearest = min(Z_SCORE_TABLE.keys(), key=lambda x: abs(x - confidence))
    return Z_SCORE_TABLE[nearest]


def compute_confidence_interval(
    values: List[float],
    confidence: float = 0.95,
) -> Dict[str, float]:
    """Compute confidence interval for a list of metric values.

    Calculates the mean, sample standard deviation, and confidence interval
    using the normal distribution (z-score method). This is appropriate for
    K-Fold cross-validation where n (number of folds) is typically 5-10.

    Statistical formulas:
        mean = (1/n) * sum(values)
        std = sqrt((1/(n-1)) * sum((x_i - mean)^2))  [sample std, ddof=1]
        SEM = std / sqrt(n)
        CI = mean +/- z * SEM

    Edge cases:
        - Single value (n=1): Returns mean=value, std=0.0, CI=[value, value]
          (no variation to estimate, so CI collapses to the point estimate)

    Args:
        values: List of float values (e.g., precision scores across K folds).
            Must contain at least one value.
        confidence: Confidence level as float between 0 and 1. Default 0.95
            for 95% confidence interval. Common values: 0.90, 0.95, 0.99.

    Returns:
        Dict with keys:
            - mean: float (arithmetic mean of values)
            - std: float (sample standard deviation, ddof=1)
            - ci_lower: float (lower bound of confidence interval)
            - ci_upper: float (upper bound of confidence interval)

    Example:
        >>> values = [0.85, 0.82, 0.88, 0.80, 0.87]
        >>> result = compute_confidence_interval(values, confidence=0.95)
        >>> print(f"Mean: {result['mean']:.3f} +/- {result['std']:.3f}")
        >>> print(f"95% CI: [{result['ci_lower']:.3f}, {result['ci_upper']:.3f}]")
    """
    arr = np.array(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))

    # Edge case: single value - no variance to estimate
    if n <= 1:
        return {
            "mean": mean,
            "std": 0.0,
            "ci_lower": mean,
            "ci_upper": mean,
        }

    std = float(np.std(arr, ddof=1))
    sem = std / np.sqrt(n)
    z = _get_z_score(confidence)
    margin = z * sem

    return {
        "mean": mean,
        "std": std,
        "ci_lower": float(mean - margin),
        "ci_upper": float(mean + margin),
    }


def aggregate_kfold_metrics(
    fold_results: Dict[str, Dict[str, float]],
    confidence: float = 0.95,
) -> Dict[str, Union[Dict[str, float], int]]:
    """Aggregate evaluation metrics across K-Fold cross-validation folds.

    Takes per-fold metric dictionaries and computes mean, sample standard
    deviation, and confidence intervals for each metric independently.
    This provides robust performance estimates with uncertainty quantification,
    which is critical for small datasets like Yale Face Dataset (165 images).

    Algorithm:
    1. Discover all metric names from fold results (e.g., precision, recall, f1)
    2. For each metric, collect values across all folds
    3. Compute mean, std, and CI using compute_confidence_interval()
    4. Return aggregated dict with per-metric statistics

    Args:
        fold_results: Dict of dicts with metrics per fold. Keys are fold
            identifiers (e.g., "fold_0", "fold_1"), values are dicts mapping
            metric names to float values.
            Example:
            {
                "fold_0": {"precision": 0.85, "recall": 0.82, "f1": 0.83},
                "fold_1": {"precision": 0.82, "recall": 0.80, "f1": 0.81},
                ...
            }
        confidence: Confidence level for CI computation. Default 0.95 (95% CI).

    Returns:
        Dict with aggregated metrics. Each metric key maps to a dict with
        mean, std, ci_lower, ci_upper. Also includes "num_folds" count.
        Example:
        {
            "precision": {"mean": 0.844, "std": 0.032, "ci_lower": 0.789, "ci_upper": 0.899},
            "recall": {"mean": 0.812, "std": 0.028, "ci_lower": 0.763, "ci_upper": 0.861},
            "num_folds": 5
        }

    Example:
        >>> fold_results = {
        ...     "fold_0": {"precision": 0.85, "recall": 0.82},
        ...     "fold_1": {"precision": 0.82, "recall": 0.80},
        ...     "fold_2": {"precision": 0.88, "recall": 0.85},
        ... }
        >>> aggregated = aggregate_kfold_metrics(fold_results)
        >>> print(f"Precision: {aggregated['precision']['mean']:.3f} +/- {aggregated['precision']['std']:.3f}")
    """
    # Collect all fold dicts into a list
    folds = list(fold_results.values())
    num_folds = len(folds)

    # Discover all metric names across folds
    metric_names = set()
    for fold_metrics in folds:
        metric_names.update(fold_metrics.keys())

    # Aggregate each metric independently
    aggregated: Dict[str, Union[Dict[str, float], int]] = {}

    for metric_name in sorted(metric_names):
        # Collect values for this metric across all folds that have it
        values = [
            fold_metrics[metric_name]
            for fold_metrics in folds
            if metric_name in fold_metrics
        ]

        if len(values) == 0:
            continue

        # Compute statistics using confidence interval function
        stats = compute_confidence_interval(values, confidence=confidence)
        aggregated[metric_name] = stats

    aggregated["num_folds"] = num_folds

    return aggregated


def format_aggregated_results(
    aggregated: Dict[str, Union[Dict[str, float], int]],
) -> str:
    """Format aggregated K-Fold results for display/reporting.

    Produces a human-readable string with mean +/- std and 95% CI for each
    metric. Suitable for terminal output, log files, or report generation.

    Args:
        aggregated: Aggregated metrics dict from aggregate_kfold_metrics().

    Returns:
        Formatted string with one line per metric.

    Example:
        >>> formatted = format_aggregated_results(aggregated)
        >>> print(formatted)
        K-Fold Aggregated Results (5 folds)
        ====================================
        Precision: 0.844 +/- 0.032 (95% CI: 0.789 - 0.899)
        Recall:    0.812 +/- 0.028 (95% CI: 0.763 - 0.861)
        ...
    """
    num_folds = aggregated.get("num_folds", "?")
    lines = [
        f"K-Fold Aggregated Results ({num_folds} folds)",
        "=" * 50,
    ]

    # Display order for standard detection metrics
    display_order = ["precision", "recall", "f1", "map_50", "auc"]

    # Display ordered metrics first, then any remaining
    displayed = set()
    for metric_name in display_order:
        if metric_name in aggregated and isinstance(aggregated[metric_name], dict):
            stats = aggregated[metric_name]
            label = metric_name.replace("_", " ").title()
            lines.append(
                f"{label:12s}: {stats['mean']:.4f} +/- {stats['std']:.4f} "
                f"(95% CI: {stats['ci_lower']:.4f} - {stats['ci_upper']:.4f})"
            )
            displayed.add(metric_name)

    # Display any additional metrics not in standard order
    for metric_name, stats in sorted(aggregated.items()):
        if metric_name == "num_folds" or metric_name in displayed:
            continue
        if isinstance(stats, dict):
            label = metric_name.replace("_", " ").title()
            lines.append(
                f"{label:12s}: {stats['mean']:.4f} +/- {stats['std']:.4f} "
                f"(95% CI: {stats['ci_lower']:.4f} - {stats['ci_upper']:.4f})"
            )

    return "\n".join(lines)
