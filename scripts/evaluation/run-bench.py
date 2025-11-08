"""
Usage:
    uv run scripts/evaluation/run-bench.py 24x3-2x4-256-tls-adamw/evaluations/n1-50/eval_config.yaml

    python scripts/evaluation/run-bench.py r2-96x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/n1-50-TLSd/eval_config.yaml --device cuda:0
    python scripts/evaluation/run-bench.py r2-68x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/n1-50-TLSd/eval_config.yaml --device cuda:1
    python scripts/evaluation/run-bench.py r2-48x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/n1-50-TLSd/eval_config.yaml --device cuda:2
    python scripts/evaluation/run-bench.py r2-36x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/n1-50-TLSd/eval_config.yaml --device cuda:3

"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.runner import Evaluator
from directmultistep.logging import logger

base_dir = Path(__file__).resolve().parents[2]
logbook_dir = base_dir / "data" / "logbooks"

logger.setLevel(logging.ERROR)


def main() -> None:
    """
    main entry point for the benchmark evaluation script.
    """
    parser = argparse.ArgumentParser(description="run the benchmark evaluation pipeline from a config file.")
    parser.add_argument("config_path", type=Path, help="path to the evaluation config yaml file.")
    parser.add_argument("--device", type=str, default="cpu", help="device to run the evaluation on.")
    args = parser.parse_args()
    config_path: Path = logbook_dir / args.config_path

    logger.info(f"loading evaluation config from: {config_path}")
    if not config_path.exists():
        logger.error(f"config file not found: {config_path}")
        sys.exit(1)

    try:
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)

        config = EvalConfig.model_validate(config_dict)
        logger.info(f"successfully validated config for run: '{config.eval_name}'")
        logger.info(f"evaluating training run: {config.logbook_dir}")
        logger.info(f"saving results to: {config.output_dir}")

        checkpoints_to_run = config.resolve_checkpoints()
        logger.info(
            f"found {len(checkpoints_to_run)} checkpoint(s) to evaluate based on mode: '{config.checkpoints.mode}'"
        )

        for i, checkpoint_info in enumerate(checkpoints_to_run):
            logger.info("---")

            logger.info(
                f"starting evaluation ({i + 1}/{len(checkpoints_to_run)}) for checkpoint: {checkpoint_info.path.name}"
            )

            evaluator = Evaluator(
                config, checkpoint_path=checkpoint_info.path, token_count=checkpoint_info.tokens, device=args.device
            )
            evaluator.run_benchmark(show_target_pbar=False, recalculate=False)

        logger.info("benchmark run finished successfully.")

    except (ValidationError, yaml.YAMLError) as e:
        logger.error(f"error parsing or validating config file:\n{e}")
        sys.exit(1)
    except FileNotFoundError as e:
        logger.error(f"a required file was not found: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"an unexpected error occurred during the evaluation run: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
