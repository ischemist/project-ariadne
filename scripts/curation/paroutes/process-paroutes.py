"""
Script to process paroutes data files.

Usage:
    uv run scripts/curation/paroutes/process-paroutes.py <input_files> [--output-dir <output_dir>]

    uv run scripts/curation/paroutes/process-paroutes.py all-routes.json.gz

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.paroutes import process_paroutes_file
from directmultistep.logging import logger

base_dir = Path(__file__).resolve().parents[3]


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Process paroutes JSON files")
    parser.add_argument("input_files", nargs="+", help="Input JSON files to process (can be .gz compressed)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/paroutes"),
        help="Output directory for processed files (default: data/datasets/paroutes)",
    )

    args = parser.parse_args()

    # Ensure output directory exists
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_file in args.input_files:
        input_path = base_dir / "data" / "datasets" / "paroutes" / input_file

        if not input_path.exists():
            logger.error(f"Input file '{input_path}' does not exist")
            continue

        output_path = args.output_dir / (input_path.with_suffix("").stem + "-canon.sexpr.gz")

        logger.info(f"Processing {input_path} -> {output_path}")
        try:
            process_paroutes_file(input_path, output_path)
            logger.info(f"Successfully processed {input_path}")
        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")


if __name__ == "__main__":
    main()
