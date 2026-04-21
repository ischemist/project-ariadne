"""
ECFP4 baseline comparisons for probing experiments.

generates ECFP4 (Morgan) fingerprints and evaluates them using the same
cross-validation protocol as model features, enabling direct comparison.
"""

import json

import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold

from directmultistep.chem import smiles_to_morgan_fingerprint
from directmultistep.logging import logger
from directmultistep.probing.config import ProbingConfig
from directmultistep.probing.cross_validation import make_stratified_kfold, summarize_fold_metrics

console = Console()


def _smiles_to_ecfp4(
    smiles_list: list[str],
    *,
    radius: int,
    n_bits: int,
    use_features: bool,
) -> tuple[np.ndarray, list[int]]:
    """
    convert SMILES strings to ECFP4 fingerprints.

    returns:
        fingerprints: numpy array of shape (n_valid, n_bits)
        valid_indices: list of indices of successfully converted molecules
    """
    logger.info(f"Generating ECFP{2 * radius} fingerprints (radius={radius}, nBits={n_bits})")

    fingerprints = []
    valid_indices = []
    failed_count = 0

    for idx, smi in enumerate(smiles_list):
        fp_array = smiles_to_morgan_fingerprint(
            smi,
            radius=radius,
            n_bits=n_bits,
            use_features=use_features,
        )

        if fp_array is not None:
            fingerprints.append(fp_array)
            valid_indices.append(idx)
        else:
            failed_count += 1

    if fingerprints:
        fingerprints_array = np.array(fingerprints, dtype=np.float32)
    else:
        fingerprints_array = np.empty((0, n_bits), dtype=np.float32)

    logger.info(f"Successfully generated {len(fingerprints)} fingerprints")
    if failed_count > 0:
        logger.warning(f"Failed to process {failed_count} molecules ({100 * failed_count / len(smiles_list):.1f}%)")

    return fingerprints_array, valid_indices


def _evaluate_classification(
    X: np.ndarray,
    y: np.ndarray,
    config: ProbingConfig,
) -> dict:
    """perform k-fold CV for classification."""
    skf = make_stratified_kfold(
        y,
        requested_splits=config.analysis.cv_folds,
        random_state=config.analysis.random_state,
    )
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # fit logistic regression
        log_reg = LogisticRegression(max_iter=1000, random_state=config.analysis.random_state)
        log_reg.fit(X_train, y_train)

        # predict on validation set
        y_pred_proba = log_reg.predict_proba(X_val)[:, 1]
        y_pred_class = log_reg.predict(X_val)

        # calculate metrics for this fold
        fold_result = {
            "fold": fold_idx + 1,
            "n_val": len(val_idx),
            "auroc": float(roc_auc_score(y_val, y_pred_proba)),
            "accuracy": float(accuracy_score(y_val, y_pred_class)),
            "precision": float(precision_score(y_val, y_pred_class, zero_division=0)),
            "recall": float(recall_score(y_val, y_pred_class, zero_division=0)),
            "f1_score": float(f1_score(y_val, y_pred_class, zero_division=0)),
        }
        fold_results.append(fold_result)

    # aggregate metrics
    mean_metrics = summarize_fold_metrics(fold_results, ["auroc", "accuracy", "precision", "recall", "f1_score"])

    return {
        "fold_results": fold_results,
        "mean_metrics": mean_metrics,
    }


def _evaluate_regression(
    X: np.ndarray,
    y: np.ndarray,
    config: ProbingConfig,
) -> dict:
    """perform k-fold CV for regression."""
    kf = KFold(n_splits=config.analysis.cv_folds, shuffle=True, random_state=config.analysis.random_state)
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # fit linear regression
        lin_reg = LinearRegression()
        lin_reg.fit(X_train, y_train)

        # predict on validation set
        y_pred = lin_reg.predict(X_val)

        # calculate metrics for this fold
        fold_result = {
            "fold": fold_idx + 1,
            "n_val": len(val_idx),
            "r_squared": float(r2_score(y_val, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_val, y_pred))),
            "mae": float(mean_absolute_error(y_val, y_pred)),
            "mse": float(mean_squared_error(y_val, y_pred)),
        }
        fold_results.append(fold_result)

    # aggregate metrics
    mean_metrics = summarize_fold_metrics(fold_results, ["r_squared", "rmse", "mae", "mse"])

    return {
        "fold_results": fold_results,
        "mean_metrics": mean_metrics,
    }


def _display_classification_baseline(results: dict, dataset_name: str) -> None:
    """display classification baseline results."""
    table = Table(title=f"{dataset_name.upper()} - ECFP4 Baseline (Logistic Regression)")
    table.add_column("Metric", justify="left", style="cyan")
    table.add_column("Value", justify="center", style="green")

    metrics = results["cross_validation"]["mean_metrics"]
    table.add_row("AUROC", f"{metrics['auroc']:.4f} ± {metrics['auroc_std']:.4f}")
    table.add_row("Accuracy", f"{metrics['accuracy']:.4f} ± {metrics['accuracy_std']:.4f}")
    table.add_row("Precision", f"{metrics['precision']:.4f} ± {metrics['precision_std']:.4f}")
    table.add_row("Recall", f"{metrics['recall']:.4f} ± {metrics['recall_std']:.4f}")
    table.add_row("F1 Score", f"{metrics['f1_score']:.4f} ± {metrics['f1_score_std']:.4f}")

    console.print(table)

    auroc = metrics["auroc"]
    logger.info(f"ECFP4 baseline AUROC: {auroc:.4f}")


def _display_regression_baseline(results: dict, dataset_name: str) -> None:
    """display regression baseline results."""
    table = Table(title=f"{dataset_name.upper()} - ECFP4 Baseline (Linear Regression)")
    table.add_column("Metric", justify="left", style="cyan")
    table.add_column("Value", justify="center", style="green")

    metrics = results["cross_validation"]["mean_metrics"]
    table.add_row("R²", f"{metrics['r_squared']:.4f} ± {metrics['r_squared_std']:.4f}")
    table.add_row("RMSE", f"{metrics['rmse']:.4f} ± {metrics['rmse_std']:.4f}")
    table.add_row("MAE", f"{metrics['mae']:.4f} ± {metrics['mae_std']:.4f}")
    table.add_row("MSE", f"{metrics['mse']:.4f} ± {metrics['mse_std']:.4f}")

    console.print(table)

    r2 = metrics["r_squared"]
    logger.info(f"ECFP4 baseline R²: {r2:.4f}")


def run_baseline(config: ProbingConfig, *, smiles_list: list[str], labels: np.ndarray) -> None:
    """
    run ECFP4 baseline evaluation.

    generates ECFP4 fingerprints and evaluates them using the same
    cross-validation protocol as model features.

    args:
        config: probing configuration
        smiles_list: list of SMILES strings
        labels: numpy array of labels
    """
    if not config.baseline.enabled:
        logger.info("Baseline evaluation disabled in config")
        return

    logger.info("Running ECFP4 baseline evaluation")
    logger.info(
        f"ECFP parameters: radius={config.baseline.ecfp_radius}, nBits={config.baseline.ecfp_nbits}, "
        f"useFeatures={config.baseline.use_features}"
    )

    # generate fingerprints
    fingerprints, valid_indices = _smiles_to_ecfp4(
        smiles_list,
        radius=config.baseline.ecfp_radius,
        n_bits=config.baseline.ecfp_nbits,
        use_features=config.baseline.use_features,
    )

    # filter labels to match valid molecules
    labels_valid = labels[valid_indices]

    logger.info(f"Dataset size: {len(labels_valid)} valid molecules")

    # evaluate based on task type
    if config.task_type == "classification":
        cv_results = _evaluate_classification(fingerprints, labels_valid, config)
    else:
        cv_results = _evaluate_regression(fingerprints, labels_valid, config)

    # display results
    if config.task_type == "classification":
        _display_classification_baseline({"cross_validation": cv_results}, config.dataset.name)
    else:
        _display_regression_baseline({"cross_validation": cv_results}, config.dataset.name)

    # save results
    config.baseline_dir.mkdir(parents=True, exist_ok=True)
    results_path = config.baseline_dir / "ecfp4_results.json"

    results = {
        "method": "ECFP4",
        "task_type": config.task_type,
        "dataset_name": config.dataset.name,
        "fingerprint_config": {
            "type": f"ECFP{2 * config.baseline.ecfp_radius}",
            "radius": config.baseline.ecfp_radius,
            "n_bits": config.baseline.ecfp_nbits,
            "use_features": config.baseline.use_features,
        },
        "cross_validation": cv_results,
        "n_molecules": len(labels_valid),
        "n_failed": len(smiles_list) - len(valid_indices),
    }

    logger.info(f"Saving baseline results to {results_path}")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Baseline evaluation complete")
