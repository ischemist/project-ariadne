"""
Script to tokenize processed paroutes and create vocabulary.

Usage:
    uv run scripts/curation/paroutes/tokenize-paroutes.py <input_files> --output <output_vocab.yaml>

    uv run scripts/curation/paroutes/tokenize-paroutes.py all-routes.txt.gz n1-routes.txt.gz n5-routes.txt.gz --output v2_sexp_dms_vocab.yaml --description "Vocabulary for paroutes dataset represented by S-expressions"

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.paroutes import create_vocabulary_from_paroutes

base_dir = Path(__file__).resolve().parents[3]
processed_dir = base_dir / "data" / "processed" / "paroutes"


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Tokenize paroutes and create vocabulary")
    parser.add_argument(
        "input_files", nargs="+", help="Input processed paroutes files (filenames in data/processed/paroutes/)"
    )
    parser.add_argument("--output", "-o", required=True, help="Output vocabulary YAML file")
    parser.add_argument("--version", type=float, default=2.0, help="Vocabulary version (default: 2.0)")
    parser.add_argument(
        "--description",
        default="Vocabulary for paroutes dataset",
        help="Vocabulary description",
    )

    args = parser.parse_args()

    input_paths = [processed_dir / f for f in args.input_files]

    for input_path in input_paths:
        if not input_path.exists():
            print(f"Error: Input file '{input_path}' does not exist")
            return
    output_dir = base_dir / "src" / "directmultistep" / "assets" / "vocabulary"
    output_path = output_dir / args.output

    print(f"Processing {len(input_paths)} file(s) -> {output_path}")
    create_vocabulary_from_paroutes(
        input_files=input_paths,
        output_path=output_path,
        version=args.version,
        description=args.description,
    )


if __name__ == "__main__":
    main()
