"""
Script to tokenize processed paroutes and create vocabulary.

Usage:
    uv run scripts/curation/5-tokenize-sequences.py --split-folder split_2025-10-20-21-10_seed42 --seq-folder train-sequences-T-TL-TLSe-TSe --output v4_charwise_sexp_dms_vocab.yaml --version 4.0

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.utils import create_vocabulary_from_sequences

base_dir = Path(__file__).resolve().parents[2]
par_dir = base_dir / "data" / "processed" / "paroutes"


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Tokenize paroutes and create vocabulary")
    parser.add_argument("--split-folder", help="")
    parser.add_argument("--seq-folder", help="")
    parser.add_argument("--output", "-o", required=True, help="Output vocabulary YAML file")
    parser.add_argument("--version", type=float, default=2.0, help="Vocabulary version (default: 2.0)")
    parser.add_argument("--description", default="Vocabulary for paroutes dataset", help="Vocabulary description")

    args = parser.parse_args()

    output_dir = base_dir / "src" / "directmultistep" / "assets" / "vocabulary"
    output_path = output_dir / args.output

    create_vocabulary_from_sequences(
        train_seq_folder=par_dir / "splits" / args.split_folder / args.seq_folder,
        eval_seq_folder=par_dir / "splits" / args.split_folder / "eval-sequences",
        test_seq_folder=par_dir / "test_sequences",
        output_path=output_path,
        version=args.version,
        description=args.description,
    )


if __name__ == "__main__":
    main()
