"""
analyze correlation between model embeddings and molecular properties.

usage:
    uv run --extra analysis scripts/analyze-correlations.py --config data/analysis/probing/dili-probe.yaml
    uv run --extra analysis scripts/analyze-correlations.py --config data/analysis/probing/dili-probe.yaml --model mlp

this script loads extracted features and fits classifiers/regressors to
test if the model has emergent properties for predicting molecular properties.
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.logging import configure_logging_for_cli, logger
from directmultistep.probing.analysis import analyze_correlations
from directmultistep.probing.config import ProbingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze correlations between features and molecular properties")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to probing config YAML file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model type to use (overrides config): logistic, linear, or mlp",
    )
    args = parser.parse_args()

    configure_logging_for_cli(use_rich=True, log_level="INFO")

    logger.info(f"Loading config from {args.config}")
    with open(args.config) as f:
        config_dict = yaml.safe_load(f)
    config = ProbingConfig.model_validate(config_dict)

    logger.info(f"Probing: {config.name} | Task: {config.task_type} | Dataset: {config.dataset.name}")

    # determine which models to run
    models_to_run = config.analysis.models
    if args.model is not None:
        logger.info(f"Overriding config models with: {args.model}")
        models_to_run = [args.model]

    # run analysis for each model type
    for model_type in models_to_run:
        analyze_correlations(config, model_type=model_type)
        if len(models_to_run) > 1:
            logger.info("")  # blank line between multiple models


if __name__ == "__main__":
    main()
