"""
generates canonical sequence files from a train/val split.

for evaluation (val.sexpr.gz): generates four non-augmented sequence files.
for training (train.sexpr.gz): generates one augmented sequence file with all permutations.

usage:
    uv run scripts/curation/3-prepare-train-eval-sequences.py split_2025-10-20-21-10_seed42 --eval-vars T TL TSd TLSd
    uv run scripts/curation/3-prepare-train-eval-sequences.py split_2025-10-20-21-10_seed42 --train-vars TLSe TSe TL T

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
from directmultistep.logging import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate canonical sequence files from a train/val split.")
    parser.add_argument(
        "split_dir",
        type=str,
        help="split directory name (e.g., split_2025-10-09-21-52_seed42).",
    )
    parser.add_argument(
        "--train-vars",
        nargs="+",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=[],
        help="keys for prompt variations to combine into the augmented training set.",
    )
    parser.add_argument(
        "--eval-vars",
        nargs="+",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=[],
        help="keys for prompt variations to generate as separate evaluation files.",
    )
    args = parser.parse_args()

    # --- 1. setup paths and parse variations ---
    base_dir = Path(__file__).resolve().parents[2]
    split_path = base_dir / "data" / "processed" / "paroutes" / "splits" / args.split_dir

    if not split_path.exists():
        logger.error(f"split directory not found: {split_path}")
        return

    try:
        train_variations = [PROMPT_VARIATION_REGISTRY[k] for k in args.train_vars]
        eval_variations = [PROMPT_VARIATION_REGISTRY[k] for k in args.eval_vars]
    except KeyError as e:
        logger.error(f"invalid variation key provided: {e}. available keys: {list(PROMPT_VARIATION_REGISTRY.keys())}")
        return

    train_path = split_path / "train.sexpr.gz"
    val_path = split_path / "val.sexpr.gz"

    if not train_path.exists():
        logger.error(f"train file not found: {train_path}")
        return

    if not val_path.exists():
        logger.error(f"val file not found: {val_path}")
        return

    # --- 2. execute generation ---
    try:
        if train_variations:
            train_vars_key = "-".join(sorted(args.train_vars))
            train_save_path = split_path / ("train-sequences-" + train_vars_key)
            train_save_path.mkdir(parents=True, exist_ok=True)
            train_output_path = train_save_path / "train-augmented.sexpr.gz"
            routes = stream_routes_from_sexpr(train_path)
            pre_generate_training_sequences(routes=routes, variations=train_variations, output_path=train_output_path)
            logger.info("training sequence generation complete.")

        if eval_variations:
            eval_save_path = split_path / "eval-sequences"
            eval_save_path.mkdir(parents=True, exist_ok=True)
            pre_generate_evaluation_sequences(
                input_routes_path=val_path,
                output_dir=eval_save_path,
                output_prefix="val",
                variations=eval_variations,
            )
            logger.info("evaluation sequence generation complete.")

    except FileIOError as e:
        logger.error(f"failed to generate sequences: {e}")


if __name__ == "__main__":
    main()
