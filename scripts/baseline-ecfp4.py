"""
ECFP4 baseline comparison for molecular property prediction.

usage:
    uv run scripts/baseline-ecfp4.py --config data/analysis/probing/dili-probe.yaml

this script generates ECFP4 (Morgan) fingerprints and evaluates them using
the same cross-validation protocol as model features, enabling direct comparison.
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.logging import configure_logging_for_cli, logger
from directmultistep.probing.baseline import run_baseline
from directmultistep.probing.config import ProbingConfig
from directmultistep.probing.dataset import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ECFP4 baseline evaluation for comparison")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to probing config YAML file",
    )
    args = parser.parse_args()

    configure_logging_for_cli(use_rich=True, log_level="INFO")

    logger.info(f"Loading config from {args.config}")
    with open(args.config) as f:
        config_dict = yaml.safe_load(f)
    config = ProbingConfig.model_validate(config_dict)

    logger.info(f"Probing experiment: {config.name}")
    logger.info(f"Task type: {config.task_type}")
    logger.info(f"Dataset: {config.dataset.name}")

    # load dataset
    smiles_list, labels, drug_ids, dataset_info = load_dataset(
        config.dataset.path,
        task_type=config.task_type,
    )

    # run baseline
    run_baseline(
        config,
        smiles_list=smiles_list,
        labels=labels,
    )

    logger.info(f"Baseline results saved to {config.baseline_dir}")
    logger.info("Baseline evaluation complete")


if __name__ == "__main__":
    main()
