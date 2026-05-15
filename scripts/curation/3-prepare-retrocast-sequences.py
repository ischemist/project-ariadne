"""
generates training and validation sequences directly from retrocast route-record artifacts.

usage:
    uv run scripts/curation/3-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5
    uv run scripts/curation/3-prepare-retrocast-sequences.py data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5 --training-vars TLSe TSe TL T

"""

import argparse
from pathlib import Path

from directmultistep.data.curation.sequences import (
    AUGMENTATION_STRATEGIES,
    SequenceGenerationSummary,
    write_retrocast_training_sequences,
    write_retrocast_validation_sequences,
)
from directmultistep.data.io import (
    FileInfo,
    build_file_info,
    iter_retrocast_training_route_records,
    sexpr_manifest_path,
    write_manifest,
)
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY
from directmultistep.exceptions import FileIOError
from directmultistep.logging import configure_logging_for_cli, logger

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_VARS = ["T", "TL", "TLSe", "TSe"]
DEFAULT_EVAL_VARS = ["T", "TL", "TSd", "TLSd"]
ACTION = "scripts/curation/3-prepare-retrocast-sequences.py"


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def _build_output_files(summary: SequenceGenerationSummary) -> dict[str, FileInfo]:
    return {
        key: build_file_info(file.path, label=key, content_sha256=file.content_sha256)
        for key, file in sorted(summary.output_files.items())
    }


def _sequence_count_by_variation(summary: SequenceGenerationSummary) -> dict[str, int]:
    return {key: file.line_count for key, file in sorted(summary.output_files.items())}


def main() -> None:
    configure_logging_for_cli()
    parser = argparse.ArgumentParser(
        description="generate training/validation sequence folders from retrocast route-record files."
    )
    parser.add_argument("dataset_dir", help="dataset directory containing training.jsonl.gz and validation.jsonl.gz.")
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
    args = parser.parse_args()

    dataset_dir = _resolve_path(args.dataset_dir)
    training_records_path = dataset_dir / "training.jsonl.gz"
    validation_records_path = dataset_dir / "validation.jsonl.gz"

    if not training_records_path.exists():
        raise FileNotFoundError(f"training file not found: {training_records_path}")
    if not validation_records_path.exists():
        raise FileNotFoundError(f"validation file not found: {validation_records_path}")

    training_variations = [PROMPT_VARIATION_REGISTRY[key] for key in args.training_vars]
    validation_variations = [PROMPT_VARIATION_REGISTRY[key] for key in args.validation_vars]

    try:
        if training_variations:
            training_dir_name = "training-sequences-" + "-".join(sorted(args.training_vars))
            training_output_dir = dataset_dir / training_dir_name
            training_output_dir.mkdir(parents=True, exist_ok=True)
            training_output_path = training_output_dir / "training-augmented.sexpr.gz"
            training_manifest_path = sexpr_manifest_path(training_output_path)
            training_summary = write_retrocast_training_sequences(
                iter_retrocast_training_route_records(training_records_path),
                variations=training_variations,
                output_path=training_output_path,
            )
            write_manifest(
                training_manifest_path,
                action=ACTION,
                source_files=[build_file_info(training_records_path, label="retrocast_route_records")],
                output_files=_build_output_files(training_summary),
                parameters={
                    "source_format": "retrocast-route-records-jsonl-gz",
                    "source_split": training_summary.source_split,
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
            validation_summary = write_retrocast_validation_sequences(
                iter_retrocast_training_route_records(validation_records_path),
                output_dir=validation_output_dir,
                output_prefix="validation",
                variations=validation_variations,
            )
            write_manifest(
                validation_manifest_path,
                action=ACTION,
                source_files=[build_file_info(validation_records_path, label="retrocast_route_records")],
                output_files=_build_output_files(validation_summary),
                parameters={
                    "source_format": "retrocast-route-records-jsonl-gz",
                    "source_split": validation_summary.source_split,
                    "output_prefix": "validation",
                    "variation_keys": [variation.key for variation in validation_variations],
                    "use_augmentation": False,
                },
                statistics={
                    "source_route_count": validation_summary.source_route_count,
                    "total_sequences": validation_summary.total_sequences,
                    "sequence_counts_by_variation": _sequence_count_by_variation(validation_summary),
                },
            )
            logger.info(f"validation sequence generation complete: {validation_output_dir}")
    except FileIOError as e:
        logger.error(f"failed to generate retrocast sequences: {e}")


if __name__ == "__main__":
    main()
