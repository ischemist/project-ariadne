"""
generates training and evaluation sequences from a retrocast materialized dataset.

usage:
    uv run scripts/curation/3-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5
    uv run scripts/curation/3-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5 --train-vars TLSe TSe TL T

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.utils import (
    pre_generate_evaluation_sequences,
    pre_generate_training_sequences,
)
from directmultistep.data.io import stream_routes_from_sexpr
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY
from directmultistep.exceptions import FileIOError
from directmultistep.logging import configure_logging_for_cli, logger

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_VARS = ["T", "TL", "TLSe", "TSe"]
DEFAULT_EVAL_VARS = ["T", "TL", "TSd", "TLSd"]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def main() -> None:
    configure_logging_for_cli()
    parser = argparse.ArgumentParser(description="generate train/eval sequence folders from retrocast route files.")
    parser.add_argument("dataset_dir", help="dataset directory containing training.sexpr.gz and validation.sexpr.gz.")
    parser.add_argument(
        "--train-vars",
        nargs="*",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=DEFAULT_TRAIN_VARS,
        help="prompt variation keys to combine into the augmented training set.",
    )
    parser.add_argument(
        "--eval-vars",
        nargs="*",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=DEFAULT_EVAL_VARS,
        help="prompt variation keys to materialize as separate validation files.",
    )
    args = parser.parse_args()

    dataset_dir = _resolve_path(args.dataset_dir)
    training_path = dataset_dir / "training.sexpr.gz"
    validation_path = dataset_dir / "validation.sexpr.gz"

    if not training_path.exists():
        raise FileNotFoundError(f"training file not found: {training_path}")
    if not validation_path.exists():
        raise FileNotFoundError(f"validation file not found: {validation_path}")

    train_variations = [PROMPT_VARIATION_REGISTRY[key] for key in args.train_vars]
    eval_variations = [PROMPT_VARIATION_REGISTRY[key] for key in args.eval_vars]

    try:
        if train_variations:
            train_dir_name = "train-sequences-" + "-".join(sorted(args.train_vars))
            train_output_dir = dataset_dir / train_dir_name
            train_output_dir.mkdir(parents=True, exist_ok=True)
            train_output_path = train_output_dir / "train-augmented.sexpr.gz"
            pre_generate_training_sequences(
                routes=stream_routes_from_sexpr(training_path),
                variations=train_variations,
                output_path=train_output_path,
            )
            logger.info(f"training sequence generation complete: {train_output_path}")

        if eval_variations:
            eval_output_dir = dataset_dir / "eval-sequences"
            eval_output_dir.mkdir(parents=True, exist_ok=True)
            pre_generate_evaluation_sequences(
                input_routes_path=validation_path,
                output_dir=eval_output_dir,
                output_prefix="val",
                variations=eval_variations,
            )
            logger.info(f"evaluation sequence generation complete: {eval_output_dir}")
    except FileIOError as e:
        logger.error(f"failed to generate retrocast sequences: {e}")


if __name__ == "__main__":
    main()
