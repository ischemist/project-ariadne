"""
generates training and validation sequences directly from retrocast route-record artifacts.

usage:
    uv run scripts/curation/2-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5
    uv run scripts/curation/2-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5 --training-vars TLSe TSe TL T
    uv run scripts/curation/2-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/route-holdout-n1-n5 --training-source trainval --skip-validation --training-vars TLSe TSe TL T
    uv run scripts/curation/2-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5 --training-source trainval --skip-validation --training-vars TLSe TSe TL T

"""

import argparse
from pathlib import Path

from icariadne.data.curation.sequences import (
    AUGMENTATION_STRATEGIES,
    write_evaluation_sequences,
    write_training_sequences,
)
from icariadne.data.io import (
    build_file_info,
    stream_retrocast_training_route_records,
    stream_routes_from_retrocast_training_records,
    write_manifest,
)
from icariadne.data.prompt import PROMPT_VARIATION_REGISTRY
from icariadne.exceptions import FileIOError
from icariadne.logging import configure_logging_for_cli, logger

DEFAULT_TRAIN_VARS = ["T", "TL", "TLSe", "TSe"]
DEFAULT_EVAL_VARS = ["T", "TL", "TSd", "TLSd"]
ACTION = "scripts/curation/2-prepare-retrocast-sequences.py"


def main() -> None:
    configure_logging_for_cli()
    parser = argparse.ArgumentParser(
        description="generate training/validation sequence folders from retrocast route-record files."
    )
    parser.add_argument(
        "dataset_dir",
        help="dataset directory containing training.jsonl.gz, validation.jsonl.gz, and optionally all.jsonl.gz.",
    )
    parser.add_argument(
        "--training-source",
        choices=["training", "trainval"],
        default="training",
        help="source records for augmented training sequences. trainval reads all.jsonl.gz.",
    )
    parser.add_argument(
        "--training-vars",
        "--train-vars",
        dest="training_vars",
        nargs="*",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=DEFAULT_TRAIN_VARS,
        help="prompt variation keys to combine into the augmented training set.",
    )
    parser.add_argument(
        "--validation-vars",
        "--eval-vars",
        dest="validation_vars",
        nargs="*",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=DEFAULT_EVAL_VARS,
        help="prompt variation keys to materialize as separate validation files.",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip validation sequence generation.",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if args.training_source == "trainval":
        training_records_path = dataset_dir / "all.jsonl.gz"
        training_expected_split = None
        training_source_split = "training+validation"
        training_dir_prefix = "trainval-sequences"
    else:
        training_records_path = dataset_dir / "training.jsonl.gz"
        training_expected_split = "training"
        training_source_split = "training"
        training_dir_prefix = "training-sequences"
    validation_records_path = dataset_dir / "validation.jsonl.gz"

    if not training_records_path.exists():
        raise FileNotFoundError(f"training source file not found: {training_records_path}")

    training_variations = [PROMPT_VARIATION_REGISTRY[key] for key in args.training_vars]
    validation_variations = (
        [] if args.skip_validation else [PROMPT_VARIATION_REGISTRY[key] for key in args.validation_vars]
    )
    if validation_variations and not validation_records_path.exists():
        raise FileNotFoundError(f"validation file not found: {validation_records_path}")

    try:
        if training_variations:
            training_dir_name = training_dir_prefix + "-" + "-".join(sorted(args.training_vars))
            training_output_dir = dataset_dir / training_dir_name
            training_output_dir.mkdir(parents=True, exist_ok=True)
            training_output_path = training_output_dir / "training-augmented.sexpr.gz"
            training_manifest_path = training_output_path.with_suffix("").with_suffix(".manifest.json")
            training_summary = write_training_sequences(
                stream_routes_from_retrocast_training_records(
                    stream_retrocast_training_route_records(training_records_path),
                    expected_split=training_expected_split,
                ),
                variations=training_variations,
                output_path=training_output_path,
            )
            write_manifest(
                training_manifest_path,
                action=ACTION,
                source_files=[build_file_info(training_records_path, label="retrocast_route_records")],
                output_files={
                    key: build_file_info(file.path, label=key, content_sha256=file.content_sha256)
                    for key, file in sorted(training_summary.output_files.items())
                },
                parameters={
                    "source_format": "retrocast-route-records-jsonl-gz",
                    "source_split": training_source_split,
                    "training_source": args.training_source,
                    "permutation_strategies": [strategy.name for strategy in AUGMENTATION_STRATEGIES] + ["none"],
                    "variation_keys": [variation.key for variation in training_variations],
                    "use_augmentation": True,
                },
                statistics={
                    "source_route_count": training_summary.source_route_count,
                    "total_sequences": training_summary.total_sequences,
                },
            )
            logger.info(f"training sequence generation complete: {training_output_path}")

        if validation_variations:
            validation_output_dir = dataset_dir / "validation-sequences"
            validation_output_dir.mkdir(parents=True, exist_ok=True)
            validation_manifest_path = validation_output_dir / "validation.manifest.json"
            validation_summary = write_evaluation_sequences(
                stream_routes_from_retrocast_training_records(
                    stream_retrocast_training_route_records(validation_records_path),
                    expected_split="validation",
                ),
                output_dir=validation_output_dir,
                output_prefix="validation",
                variations=validation_variations,
            )
            write_manifest(
                validation_manifest_path,
                action=ACTION,
                source_files=[build_file_info(validation_records_path, label="retrocast_route_records")],
                output_files={
                    key: build_file_info(file.path, label=key, content_sha256=file.content_sha256)
                    for key, file in sorted(validation_summary.output_files.items())
                },
                parameters={
                    "source_format": "retrocast-route-records-jsonl-gz",
                    "source_split": "validation",
                    "output_prefix": "validation",
                    "variation_keys": [variation.key for variation in validation_variations],
                    "use_augmentation": False,
                },
                statistics={
                    "source_route_count": validation_summary.source_route_count,
                    "total_sequences": validation_summary.total_sequences,
                    "sequence_counts_by_variation": {
                        key: file.line_count for key, file in sorted(validation_summary.output_files.items())
                    },
                },
            )
            logger.info(f"validation sequence generation complete: {validation_output_dir}")
    except FileIOError as e:
        raise SystemExit(f"failed to generate retrocast sequences: {e}") from e


if __name__ == "__main__":
    main()
