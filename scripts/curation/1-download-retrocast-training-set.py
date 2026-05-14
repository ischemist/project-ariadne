"""
usage:

    uv run scripts/curation/1-download-retrocast-training-set.py
    uv run scripts/curation/1-download-retrocast-training-set.py --release v2026-05-12

"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from retrocast.datasets import (
    DEFAULT_TRAINING_SET_BASE_URL,
    download_training_set,
    resolve_latest_training_set_release,
    resolve_training_set_release,
)

from directmultistep.data.curation.utils import to_repo_relative_str
from directmultistep.logging import logger

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = BASE_DIR / "data" / "processed" / "retrocast"
DEFAULT_SPLITS = ["all", "training", "validation"]


def main() -> None:
    parser = argparse.ArgumentParser(description="download verified retrocast training-set artifacts.")
    parser.add_argument("--artifact", default="reaction-holdout-n1-n5", help="retrocast training-set artifact name.")
    parser.add_argument("--dataset", default="paroutes", help="retrocast dataset name.")
    parser.add_argument("--release", default="latest", help="release tag like latest or v2026-05-12.")
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="project-owned root directory under which the dataset-specific folder should be materialized.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["all", "training", "validation"],
        default=DEFAULT_SPLITS,
        help="artifact splits to download (default: all training validation).",
    )
    args = parser.parse_args()

    dataset_output_dir = Path(args.output_root) / args.dataset
    if args.release == "latest":
        resolved_release = resolve_latest_training_set_release(args.dataset, base_url=DEFAULT_TRAINING_SET_BASE_URL)
    else:
        resolved_release = resolve_training_set_release(
            dataset=args.dataset,
            release=args.release,
            base_url=DEFAULT_TRAINING_SET_BASE_URL,
        )

    downloaded_paths = {
        split: download_training_set(
            args.dataset,
            artifact=args.artifact,
            split=split,
            format="jsonl",
            output_dir=dataset_output_dir,
            release=resolved_release,
            show_progress=True,
        )
        for split in args.splits
    }

    dataset_dir = next(iter(downloaded_paths.values())).parent
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": args.dataset,
        "artifact": args.artifact,
        "release": resolved_release,
        "dataset_output_dir": to_repo_relative_str(dataset_output_dir),
        "files": {split: path.name for split, path in downloaded_paths.items()},
    }
    manifest_path = dataset_dir / "download.manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"downloaded retrocast training set into {dataset_dir}")
    logger.info(f"wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
