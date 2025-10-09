"""
Usage:

    uv run scripts/curation/2-create-train-val-split.py all-routes-canon-filtered.sexpr.gz --train-frac 0.98 --seed 42

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.utils import create_train_val_split
from directmultistep.exceptions import FileIOError
from directmultistep.logging import logger

base_dir = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Split routes into train and validation sets")
    parser.add_argument(
        "input_file",
        type=str,
        help="Input file in data/processed/paroutes",
    )
    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.9,
        help="Fraction of data to use for training (default: 0.9)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        help="Parent directory for all versioned splits (default: data/processed/paroutes/splits)",
    )

    args = parser.parse_args()

    data_dir = base_dir / "data" / "processed" / "paroutes"
    input_path = data_dir / args.input_file

    if not input_path.exists():
        logger.error(f"Input file '{input_path}' does not exist")
        return

    if args.splits_dir:
        splits_root_dir = Path(args.splits_dir)
    else:
        splits_root_dir = data_dir / "splits"

    try:
        new_split_dir = create_train_val_split(
            input_path=input_path,
            splits_root_dir=splits_root_dir,
            train_frac=args.train_frac,
            seed=args.seed,
        )
        logger.info(f"Successfully created split: {new_split_dir}")

    except (FileIOError, ValueError) as e:
        logger.error(f"Failed to create split: {e}")


if __name__ == "__main__":
    main()
