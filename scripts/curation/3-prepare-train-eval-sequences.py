"""
generates canonical sequence files from a train/val split.

for evaluation (val.sexpr.gz): generates four non-augmented sequence files.
for training (train.sexpr.gz): generates one augmented sequence file with all permutations.

usage:
    uv run scripts/curation/3-prepare-train-eval-sequences.py split_2025-10-16-18-36_seed42 --variations target-length-sm
"""

import argparse
from pathlib import Path

from directmultistep.data.curation.utils import (
    pre_generate_evaluation_sequences,
    pre_generate_training_sequences,
)
from directmultistep.data.io import stream_routes_from_sexpr
from directmultistep.data.prompt import PromptVariation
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
        "--variations",
        nargs="+",
        type=PromptVariation,  # type:ignore
        choices=list(PromptVariation),
        default=list(PromptVariation),
        help=(
            "which prompt variations to use for the training set. "
            "provide one or more from the available choices. "
            "defaults to using all four."
        ),
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[2]
    split_path = base_dir / "data" / "processed" / "paroutes" / "splits" / args.split_dir
    var_suffix = "-" + "".join(sorted(v.short_key for v in args.variations))
    save_path = split_path / ("sequences" + var_suffix)
    save_path.mkdir(parents=True, exist_ok=True)

    if not split_path.exists():
        logger.error(f"split directory not found: {split_path}")
        return

    train_path = split_path / "train.sexpr.gz"
    val_path = split_path / "val.sexpr.gz"

    if not train_path.exists():
        logger.error(f"train file not found: {train_path}")
        return

    if not val_path.exists():
        logger.error(f"val file not found: {val_path}")
        return

    try:
        train_output_path = save_path / "train-augmented.sexpr.gz"
        routes = stream_routes_from_sexpr(train_path)
        pre_generate_training_sequences(routes=routes, variations=args.variations, output_path=train_output_path)
        logger.info("training sequence generation complete.")

        pre_generate_evaluation_sequences(
            input_routes_path=val_path,
            output_dir=save_path,
            output_prefix="val",
        )
        logger.info("evaluation sequence generation complete.")

    except FileIOError as e:
        logger.error(f"failed to generate sequences: {e}")


if __name__ == "__main__":
    main()
