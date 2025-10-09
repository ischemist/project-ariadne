"""
Usage:

    uv run scripts/curation/1-exclude-evaluation-sets.py all-routes-canon.sexpr.gz --exclude n1-routes-canon.sexpr.gz n5-routes-canon.sexpr.gz

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.utils import exclude_routes
from directmultistep.logging import logger

base_dir = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Exclude evaluation routes from a main route file")
    parser.add_argument(
        "input_file",
        type=str,
        help="Main input file in data/processed/paroutes",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        required=True,
        help="Files to exclude (in data/processed/paroutes)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file name (default: <input>-filtered.sexpr.gz)",
    )

    args = parser.parse_args()

    data_dir = base_dir / "data" / "processed" / "paroutes"
    main_path = data_dir / args.input_file
    exclusion_paths = [data_dir / f for f in args.exclude]

    if not main_path.exists():
        logger.error(f"Input file '{main_path}' does not exist")
        return

    for path in exclusion_paths:
        if not path.exists():
            logger.error(f"Exclusion file '{path}' does not exist")
            return

    if args.output:
        output_path = data_dir / args.output
    else:
        output_path = data_dir / (main_path.stem.replace(".sexpr", "") + "-filtered.sexpr.gz")

    exclude_routes(
        main_routes_path=main_path,
        exclusion_paths=exclusion_paths,
        output_path=output_path,
    )

    logger.info("Done")


if __name__ == "__main__":
    main()
