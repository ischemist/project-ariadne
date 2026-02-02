"""
correlation analysis for probing emergent properties.

analyzes correlations between extracted model features and molecular
properties using logistic/linear regression and MLPs.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import torch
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
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from tqdm import tqdm

from directmultistep.logging import logger
from directmultistep.probing.config import ProbingConfig

console = Console()


def _create_classifier(model_type: str, config: ProbingConfig, *, random_state: int = 42):
    """create classification model based on type."""
    if model_type == "logistic":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_type == "mlp":
        mlp_cfg = config.analysis.mlp_config
        return MLPClassifier(
            hidden_layer_sizes=tuple(mlp_cfg.hidden_layer_sizes),
            activation=mlp_cfg.activation,
            solver="adam",
            max_iter=mlp_cfg.max_iter,
            early_stopping=mlp_cfg.early_stopping,
            validation_fraction=mlp_cfg.validation_fraction,
            n_iter_no_change=mlp_cfg.n_iter_no_change,
            random_state=random_state,
            verbose=False,
        )
    else:
        raise ValueError(f"unknown model type: {model_type}")


def _create_regressor(model_type: str, config: ProbingConfig, *, random_state: int = 42):
    """create regression model based on type."""
    if model_type == "linear":
        return LinearRegression()
    elif model_type == "mlp":
        mlp_cfg = config.analysis.mlp_config
        return MLPRegressor(
            hidden_layer_sizes=tuple(mlp_cfg.hidden_layer_sizes),
            activation=mlp_cfg.activation,
            solver="adam",
            max_iter=mlp_cfg.max_iter,
            early_stopping=mlp_cfg.early_stopping,
            validation_fraction=mlp_cfg.validation_fraction,
            n_iter_no_change=mlp_cfg.n_iter_no_change,
            random_state=random_state,
            verbose=False,
        )
    else:
        raise ValueError(f"unknown model type: {model_type}")


def _analyze_classification_layer(
    features_np: np.ndarray,
    labels: np.ndarray,
    model_type: str,
    config: ProbingConfig,
) -> dict:
    """run k-fold CV for a single layer (classification)."""
    skf = StratifiedKFold(n_splits=config.analysis.cv_folds, shuffle=True, random_state=config.analysis.random_state)
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(features_np, labels)):
        X_train, X_val = features_np[train_idx], features_np[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        # create and fit model
        model = _create_classifier(model_type, config, random_state=config.analysis.random_state)
        model.fit(X_train, y_train)

        # predict on validation set
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        y_pred_class = model.predict(X_val)

        # calculate metrics for this fold
        fold_result = {
            "fold": fold_idx + 1,
            "auroc": float(roc_auc_score(y_val, y_pred_proba)),
            "accuracy": float(accuracy_score(y_val, y_pred_class)),
            "precision": float(precision_score(y_val, y_pred_class, zero_division=0)),
            "recall": float(recall_score(y_val, y_pred_class, zero_division=0)),
            "f1_score": float(f1_score(y_val, y_pred_class, zero_division=0)),
        }
        fold_results.append(fold_result)

    # aggregate metrics across folds
    mean_metrics = {
        "auroc": float(np.mean([r["auroc"] for r in fold_results])),
        "auroc_std": float(np.std([r["auroc"] for r in fold_results])),
        "accuracy": float(np.mean([r["accuracy"] for r in fold_results])),
        "accuracy_std": float(np.std([r["accuracy"] for r in fold_results])),
        "precision": float(np.mean([r["precision"] for r in fold_results])),
        "precision_std": float(np.std([r["precision"] for r in fold_results])),
        "recall": float(np.mean([r["recall"] for r in fold_results])),
        "recall_std": float(np.std([r["recall"] for r in fold_results])),
        "f1_score": float(np.mean([r["f1_score"] for r in fold_results])),
        "f1_score_std": float(np.std([r["f1_score"] for r in fold_results])),
    }

    return {
        "fold_results": fold_results,
        "mean_metrics": mean_metrics,
    }


def _analyze_regression_layer(
    features_np: np.ndarray,
    labels: np.ndarray,
    model_type: str,
    config: ProbingConfig,
) -> dict:
    """run k-fold CV for a single layer (regression)."""
    kf = KFold(n_splits=config.analysis.cv_folds, shuffle=True, random_state=config.analysis.random_state)
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(features_np)):
        X_train, X_val = features_np[train_idx], features_np[val_idx]
        y_train, y_val = labels[train_idx], labels[val_idx]

        # create and fit model
        model = _create_regressor(model_type, config, random_state=config.analysis.random_state)
        model.fit(X_train, y_train)

        # predict on validation set
        y_pred = model.predict(X_val)

        # calculate metrics for this fold
        fold_result = {
            "fold": fold_idx + 1,
            "r_squared": float(r2_score(y_val, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_val, y_pred))),
            "mae": float(mean_absolute_error(y_val, y_pred)),
            "mse": float(mean_squared_error(y_val, y_pred)),
        }
        fold_results.append(fold_result)

    # aggregate metrics across folds
    mean_metrics = {
        "r_squared": float(np.mean([r["r_squared"] for r in fold_results])),
        "r_squared_std": float(np.std([r["r_squared"] for r in fold_results])),
        "rmse": float(np.mean([r["rmse"] for r in fold_results])),
        "rmse_std": float(np.std([r["rmse"] for r in fold_results])),
        "mae": float(np.mean([r["mae"] for r in fold_results])),
        "mae_std": float(np.std([r["mae"] for r in fold_results])),
        "mse": float(np.mean([r["mse"] for r in fold_results])),
        "mse_std": float(np.std([r["mse"] for r in fold_results])),
    }

    return {
        "fold_results": fold_results,
        "mean_metrics": mean_metrics,
    }


def _display_classification_results(all_layer_results: list[dict], model_type: str, dataset_name: str) -> None:
    """display classification results in a rich table."""
    table = Table(title=f"{dataset_name.upper()} - {model_type.upper()} Classification Results")
    table.add_column("Layer", justify="center", style="cyan")
    table.add_column("AUROC", justify="center", style="green")
    table.add_column("Accuracy", justify="center", style="blue")
    table.add_column("Precision", justify="center", style="magenta")
    table.add_column("Recall", justify="center", style="yellow")
    table.add_column("F1 Score", justify="center", style="red")

    for result in all_layer_results:
        metrics = result["mean_metrics"]
        table.add_row(
            result["layer"],
            f"{metrics['auroc']:.4f} ± {metrics['auroc_std']:.4f}",
            f"{metrics['accuracy']:.4f} ± {metrics['accuracy_std']:.4f}",
            f"{metrics['precision']:.4f} ± {metrics['precision_std']:.4f}",
            f"{metrics['recall']:.4f} ± {metrics['recall_std']:.4f}",
            f"{metrics['f1_score']:.4f} ± {metrics['f1_score_std']:.4f}",
        )

    console.print(table)

    # print interpretation
    best_layer = max(all_layer_results, key=lambda x: x["mean_metrics"]["auroc"])
    best_auroc = best_layer["mean_metrics"]["auroc"]
    best_auroc_std = best_layer["mean_metrics"]["auroc_std"]

    logger.info("")
    logger.info("INTERPRETATION:")
    if best_auroc > 0.7:
        logger.info(
            f"Strong signal detected in layer {best_layer['layer']} (AUROC={best_auroc:.3f} ± {best_auroc_std:.3f})"
        )
        logger.info("The model has learned meaningful representations for this property.")
    elif best_auroc > 0.6:
        logger.info(
            f"Moderate signal detected in layer {best_layer['layer']} (AUROC={best_auroc:.3f} ± {best_auroc_std:.3f})"
        )
        logger.info("The model shows some emergent prediction capability.")
    elif best_auroc > 0.55:
        logger.info(
            f"Weak signal detected in layer {best_layer['layer']} (AUROC={best_auroc:.3f} ± {best_auroc_std:.3f})"
        )
        logger.info("There may be a slight correlation, but it's not strong.")
    else:
        logger.info(f"No clear signal (Best AUROC={best_auroc:.3f} ± {best_auroc_std:.3f})")
        logger.info("The model does not appear to have learned features for this property.")
    logger.info(f"Best performing layer: {best_layer['layer']}")


def _display_regression_results(all_layer_results: list[dict], model_type: str, dataset_name: str) -> None:
    """display regression results in a rich table."""
    table = Table(title=f"{dataset_name.upper()} - {model_type.upper()} Regression Results")
    table.add_column("Layer", justify="center", style="cyan")
    table.add_column("R²", justify="center", style="green")
    table.add_column("RMSE", justify="center", style="blue")
    table.add_column("MAE", justify="center", style="magenta")
    table.add_column("MSE", justify="center", style="yellow")

    for result in all_layer_results:
        metrics = result["mean_metrics"]
        table.add_row(
            result["layer"],
            f"{metrics['r_squared']:.4f} ± {metrics['r_squared_std']:.4f}",
            f"{metrics['rmse']:.4f} ± {metrics['rmse_std']:.4f}",
            f"{metrics['mae']:.4f} ± {metrics['mae_std']:.4f}",
            f"{metrics['mse']:.4f} ± {metrics['mse_std']:.4f}",
        )

    console.print(table)

    # print interpretation
    best_layer = max(all_layer_results, key=lambda x: x["mean_metrics"]["r_squared"])
    best_r2 = best_layer["mean_metrics"]["r_squared"]
    best_r2_std = best_layer["mean_metrics"]["r_squared_std"]

    logger.info("")
    logger.info("INTERPRETATION:")
    if best_r2 > 0.7:
        logger.info(f"Excellent predictive power in layer {best_layer['layer']} (R²={best_r2:.3f} ± {best_r2_std:.3f})")
        logger.info("The model has learned strong representations for this property.")
    elif best_r2 > 0.5:
        logger.info(f"Strong predictive power in layer {best_layer['layer']} (R²={best_r2:.3f} ± {best_r2_std:.3f})")
        logger.info("The model shows meaningful emergent prediction capability.")
    elif best_r2 > 0.3:
        logger.info(f"Moderate predictive power in layer {best_layer['layer']} (R²={best_r2:.3f} ± {best_r2_std:.3f})")
        logger.info("The model captures some features related to this property.")
    elif best_r2 > 0.1:
        logger.info(f"Weak predictive power in layer {best_layer['layer']} (R²={best_r2:.3f} ± {best_r2_std:.3f})")
        logger.info("There is a slight correlation with this property.")
    else:
        logger.info(f"No clear predictive power (Best R²={best_r2:.3f} ± {best_r2_std:.3f})")
        logger.info("The model does not appear to have learned features for this property.")
    logger.info(f"Best performing layer: {best_layer['layer']}")


def analyze_correlations(config: ProbingConfig, *, model_type: str) -> None:
    """
    analyze correlations between extracted features and labels.

    runs k-fold cross-validation for each layer using the specified
    model type (logistic/linear/mlp). displays results in rich tables
    and saves detailed JSON results.

    args:
        config: probing configuration
        model_type: 'logistic', 'mlp', or 'linear'
    """
    # validate model type for task
    if config.task_type == "classification" and model_type not in ["logistic", "mlp"]:
        raise ValueError(f"classification requires 'logistic' or 'mlp', got '{model_type}'")
    if config.task_type == "regression" and model_type not in ["linear", "mlp"]:
        raise ValueError(f"regression requires 'linear' or 'mlp', got '{model_type}'")

    # suppress sklearn convergence warnings for cleaner output
    warnings.filterwarnings("ignore", category=Warning, module="sklearn")

    # load metadata
    metadata_path = config.features_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata not found: {metadata_path}. Run feature extraction first.")

    with open(metadata_path) as f:
        metadata = json.load(f)

    labels = np.array(metadata["labels"])
    extraction_config = metadata["extraction_config"]
    layers_extracted = extraction_config["layers_extracted"]

    logger.info(
        f"Running {model_type.upper()} analysis: {len(labels)} molecules, "
        f"{len(layers_extracted)} layers, {config.analysis.cv_folds}-fold CV"
    )

    # discover all layer feature files
    layer_files = []
    for layer_name in layers_extracted:
        layer_path = config.features_dir / f"layer_{layer_name}.pt"
        if not layer_path.exists():
            logger.warning(f"Layer file missing: {layer_path}, skipping")
            continue
        layer_files.append((layer_name, layer_path))

    if not layer_files:
        raise FileNotFoundError(f"No layer feature files found in {config.features_dir}")

    # analyze each layer with progress bar
    all_layer_results = []
    for layer_name, layer_path in tqdm(layer_files, desc="Processing layers", unit="layer"):
        features_tensor = torch.load(layer_path, map_location="cpu")
        features_np = features_tensor.numpy()

        if config.task_type == "classification":
            layer_result = _analyze_classification_layer(features_np, labels, model_type, config)
        else:
            layer_result = _analyze_regression_layer(features_np, labels, model_type, config)

        all_layer_results.append(
            {
                "layer": layer_name,
                **layer_result,
            }
        )

    # display results
    if config.task_type == "classification":
        _display_classification_results(all_layer_results, model_type, config.dataset.name)
    else:
        _display_regression_results(all_layer_results, model_type, config.dataset.name)

    # save results
    model_dir = config.analysis_dir / model_type
    model_dir.mkdir(parents=True, exist_ok=True)
    results_path = model_dir / "all_layers_results.json"

    results = {
        "model_type": model_type,
        "task_type": config.task_type,
        "dataset_name": config.dataset.name,
        "cross_validation": {
            "n_folds": config.analysis.cv_folds,
            "random_state": config.analysis.random_state,
        },
        "layer_results": all_layer_results,
        "extraction_config": extraction_config,
    }

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # format output path
    try:
        output_path = model_dir.relative_to(Path.cwd())
    except ValueError:
        output_path = model_dir

    logger.info(f"Analysis complete, results saved to {output_path}")
