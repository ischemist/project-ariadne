"""
extract embeddings from directmultistep model for downstream analysis.

usage:
    uv run scripts/extract-features.py --config data/analysis/probing/dili-probe.yaml

this script extracts internal representations from a trained model for
molecular property datasets. features are cached using config hashing to
avoid redundant computation.
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.logging import configure_logging_for_cli, logger
from directmultistep.probing.config import ProbingConfig
from directmultistep.probing.dataset import load_dataset
from directmultistep.probing.extraction import extract_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract features from model checkpoint for probing analysis")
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

    logger.info(f"Probing: {config.name} | Task: {config.task_type} | Dataset: {config.dataset.name}")

    # load dataset
    smiles_list, labels, drug_ids, dataset_info = load_dataset(
        config.dataset.path,
        task_type=config.task_type,
    )

    # extract features
    extract_features(
        config,
        smiles_list=smiles_list,
        labels=labels.tolist(),
        drug_ids=drug_ids,
    )


if __name__ == "__main__":
    main()
