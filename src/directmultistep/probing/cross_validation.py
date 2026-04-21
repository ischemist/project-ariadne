"""shared helpers for probing cross-validation splits and metric summaries."""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_stratified_kfold(labels: np.ndarray, *, requested_splits: int, random_state: int) -> StratifiedKFold:
    """build a stratified k-fold splitter with a safe number of splits."""
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) < 2:
        raise ValueError("classification requires labels from at least two classes")

    effective_splits = min(requested_splits, int(counts.min()))
    if effective_splits < 2:
        raise ValueError("classification requires at least two samples in each class for cross-validation")

    return StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)


def weighted_mean_and_std(values: list[float], weights: list[int]) -> tuple[float, float]:
    """compute a weighted mean and weighted population std."""
    values_np = np.asarray(values, dtype=np.float64)
    weights_np = np.asarray(weights, dtype=np.float64)
    mean = float(np.average(values_np, weights=weights_np))
    variance = float(np.average((values_np - mean) ** 2, weights=weights_np))
    return mean, float(np.sqrt(variance))


def summarize_fold_metrics(fold_results: list[dict[str, float | int]], metric_names: list[str]) -> dict[str, float]:
    """summarize fold metrics using validation-set sizes as weights."""
    weights = [int(result["n_val"]) for result in fold_results]
    summary: dict[str, float] = {}
    for metric_name in metric_names:
        values = [float(result[metric_name]) for result in fold_results]
        mean, std = weighted_mean_and_std(values, weights)
        summary[metric_name] = mean
        summary[f"{metric_name}_std"] = std
    return summary
