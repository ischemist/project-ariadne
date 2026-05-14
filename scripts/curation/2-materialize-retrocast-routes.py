"""
usage:

    uv run scripts/curation/2-materialize-retrocast-routes.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5

"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from directmultistep.data.curation.utils import convert_retrocast_route_records_to_sexpr, to_repo_relative_str
from directmultistep.logging import configure_logging_for_cli, logger

BASE_DIR = Path(__file__).resolve().parents[2]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def main() -> None:
    configure_logging_for_cli()
    parser = argparse.ArgumentParser(
        description="convert retrocast route records into canonical sexpr training/validation files."
    )
    parser.add_argument(
        "dataset_dir", help="retrocast dataset directory created by 1-download-retrocast-training-set.py"
    )
    args = parser.parse_args()

    dataset_dir = _resolve_path(args.dataset_dir)
    training_records_path = dataset_dir / "training.jsonl.gz"
    validation_records_path = dataset_dir / "validation.jsonl.gz"

    if not training_records_path.exists():
        raise FileNotFoundError(f"training file not found: {training_records_path}")
    if not validation_records_path.exists():
        raise FileNotFoundError(f"validation file not found: {validation_records_path}")

    training_manifest_path = convert_retrocast_route_records_to_sexpr(
        input_path=training_records_path,
        output_path=dataset_dir / "training.sexpr.gz",
    )
    validation_manifest_path = convert_retrocast_route_records_to_sexpr(
        input_path=validation_records_path,
        output_path=dataset_dir / "validation.sexpr.gz",
    )

    with training_manifest_path.open(encoding="utf-8") as f:
        training_manifest = json.load(f)
    with validation_manifest_path.open(encoding="utf-8") as f:
        validation_manifest = json.load(f)

    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "parameters": {
            "dataset_dir": to_repo_relative_str(dataset_dir),
            "training_records_file": training_records_path.name,
            "validation_records_file": validation_records_path.name,
        },
        "counts": {
            "training": training_manifest["counts"]["total"],
            "validation": validation_manifest["counts"]["total"],
            "total": training_manifest["counts"]["total"] + validation_manifest["counts"]["total"],
        },
        "outputs": {
            "training_file": "training.sexpr.gz",
            "validation_file": "validation.sexpr.gz",
        },
        "splits": {
            "training": training_manifest,
            "validation": validation_manifest,
        },
    }
    manifest_path = dataset_dir / "materialize.manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    for path in (
        training_manifest_path,
        validation_manifest_path,
        dataset_dir / "train.sexpr.gz",
        dataset_dir / "val.sexpr.gz",
        dataset_dir / "train.manifest.json",
        dataset_dir / "val.manifest.json",
    ):
        path.unlink(missing_ok=True)

    logger.info(f"materialized canonical training/validation route files in {dataset_dir}")
    logger.info(f"wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
