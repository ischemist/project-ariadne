"""
Script to convert paroutes subset pickle files to canonical S-expressions.

Usage:
    uv run scripts/curation/paroutes/convert-subsets-to-sexpr.py [--output-dir <output_dir>]

"""

import argparse
import gzip
import pickle
from pathlib import Path

from tqdm import tqdm

from directmultistep.data.representation import RouteNode
from directmultistep.logging import logger

base_dir = Path(__file__).resolve().parents[3]

data_dir = base_dir / "data"

files = [
    ("n1_shuffled_seed42_n500.pkl", "n1-500"),
    ("n1_shuffled_seed42_n500_subset50_seed1337.pkl", "n1-50"),
    ("n5_shuffled_seed42_n500.pkl", "n5-500"),
    ("n5_shuffled_seed42_n500_subset50_seed42.pkl", "n5-50"),
]


def process_pickle_file(input_path: Path, output_path: Path) -> None:
    """
    Process a pickle file containing path_strings, convert to canonical S-expressions.

    Args:
        input_path: Path to input pickle file
        output_path: Path to output S-expression file (.gz)
    """
    try:
        with open(input_path, "rb") as f:
            data = pickle.load(f)
            path_strings = data[2]  # Assuming [2] contains path_strings

        processed_routes = []
        for path_string in tqdm(path_strings, desc=f"Processing {input_path.name}", unit="route"):
            try:
                route_dict = eval(path_string)
                route = RouteNode.from_dict(route_dict)
                canonical_route = route.canonicalize()
                sexpr = canonical_route.to_s_expr()
                processed_routes.append(sexpr)
            except Exception as e:
                logger.warning(f"Failed to process route: {e}")

        with gzip.open(output_path, "wt", encoding="utf-8") as f:
            for sexpr in processed_routes:
                f.write(sexpr + "\n")

        logger.info(f"Processed {len(processed_routes)} routes from {input_path} to {output_path}")

    except Exception as e:
        logger.error(f"Error processing {input_path}: {e}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Convert paroutes subset pickle files to S-expressions")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/paroutes"),
        help="Output directory for processed files (default: data/processed/paroutes)",
    )

    args = parser.parse_args()

    # Ensure output directory exists
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_file, output_prefix in files:
        input_path = data_dir / "datasets" / "paroutes" / input_file

        if not input_path.exists():
            logger.error(f"Input file '{input_path}' does not exist")
            continue

        output_path = args.output_dir / (output_prefix + "-routes-canon.sexpr.gz")

        logger.info(f"Processing {input_path} -> {output_path}")
        try:
            process_pickle_file(input_path, output_path)
            logger.info(f"Successfully processed {input_path}")
        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")


if __name__ == "__main__":
    main()
