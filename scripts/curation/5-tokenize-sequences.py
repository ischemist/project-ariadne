"""
script to tokenize retrocast-derived sequences and create vocabulary.

Usage:
    uv run scripts/curation/5-tokenize-sequences.py --dataset-dir data/processed/retrocast/paroutes/v2026-05-12/reaction-holdout-n1-n5 --output v5_sexp_dms_vocab.yaml --version 5.0

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.utils import create_vocabulary_from_sequences

base_dir = Path(__file__).resolve().parents[2]
default_test_seq_dir = base_dir / "data" / "processed" / "paroutes" / "test_sequences"


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return base_dir / path


def _resolve_train_seq_dir(dataset_dir: Path, requested_dir: str | None) -> Path:
    if requested_dir:
        return dataset_dir / requested_dir

    candidates = sorted(
        path for path in dataset_dir.iterdir() if path.is_dir() and path.name.startswith("train-sequences-")
    )
    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        f"could not infer a unique training sequence directory under '{dataset_dir}'. pass --train-seq-dir explicitly."
    )


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="tokenize retrocast sequences and create vocabulary")
    parser.add_argument("--dataset-dir", required=True, help="retrocast dataset directory with eval-sequences/")
    parser.add_argument("--train-seq-dir", help="training sequence directory name inside --dataset-dir")
    parser.add_argument(
        "--test-seq-dir",
        default=str(default_test_seq_dir),
        help="root directory of benchmark test sequences to include in vocabulary coverage.",
    )
    parser.add_argument("--output", "-o", required=True, help="Output vocabulary YAML file")
    parser.add_argument("--version", type=float, default=5.0, help="Vocabulary version (default: 5.0)")
    parser.add_argument(
        "--description",
        default="Vocabulary for retrocast reaction-holdout training set",
        help="Vocabulary description",
    )

    args = parser.parse_args()

    dataset_dir = _resolve_path(args.dataset_dir)
    train_seq_dir = _resolve_train_seq_dir(dataset_dir, args.train_seq_dir)
    test_seq_dir = _resolve_path(args.test_seq_dir)

    output_dir = base_dir / "src" / "directmultistep" / "assets" / "vocabulary"
    output_path = output_dir / args.output

    create_vocabulary_from_sequences(
        train_seq_folder=train_seq_dir,
        eval_seq_folder=dataset_dir / "eval-sequences",
        test_seq_folder=test_seq_dir,
        output_path=output_path,
        version=args.version,
        description=args.description,
    )


if __name__ == "__main__":
    main()
