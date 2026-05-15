"""
downloads retrocast benchmarks and prepares primary-route evaluation sequences.

usage:
    uv run scripts/curation/4-prepare-retrocast-benchmarks.py
    uv run scripts/curation/4-prepare-retrocast-benchmarks.py --benchmarks mkt-cnv-160 mkt-lin-500 --prompt-modes T TL

"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from retrocast.datasets import download_benchmark
from retrocast.io import load_benchmark

from directmultistep.data.curation.analysis import scan_sequence_files
from directmultistep.data.curation.retrocast import write_benchmark_primary_routes_to_sexpr
from directmultistep.data.curation.sequences import SequenceGenerationSummary, write_evaluation_sequences
from directmultistep.data.io import (
    FileInfo,
    build_file_info,
    iter_routes_from_sexpr,
    load_json,
    save_json,
    sexpr_manifest_path,
    write_manifest,
)
from directmultistep.data.io.provenance import to_repo_relative_str
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY, PromptMode
from directmultistep.logging import logger

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = BASE_DIR / "data" / "processed" / "retrocast"
DEFAULT_BENCHMARKS = ["mkt-cnv-160", "mkt-lin-500"]
DEFAULT_PROMPT_MODES = ["T", "TL"]
ACTION = "scripts/curation/4-prepare-retrocast-benchmarks.py"


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def _benchmark_manifest_path(benchmark_path: Path) -> Path:
    return benchmark_path.parent / f"{benchmark_path.name.removesuffix('.json.gz')}.manifest.json"


def _build_output_files(summary: SequenceGenerationSummary) -> dict[str, FileInfo]:
    return {
        key: build_file_info(file.path, label=key, content_sha256=file.content_sha256)
        for key, file in sorted(summary.output_files.items())
    }


def _sequence_count_by_variation(summary: SequenceGenerationSummary) -> dict[str, int]:
    return {key: file.line_count for key, file in sorted(summary.output_files.items())}


def _prepare_benchmark(
    *,
    benchmark_name: str,
    output_root: Path,
    prompt_modes: list[PromptMode],
) -> None:
    benchmark_path = download_benchmark(benchmark_name, output_dir=output_root, include_manifest=True)
    benchmark_manifest_path = _benchmark_manifest_path(benchmark_path)

    benchmark_dir = output_root / "benchmarks" / benchmark_name
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    routes_output_path = benchmark_dir / "primary-routes.sexpr.gz"
    route_summary = write_benchmark_primary_routes_to_sexpr(
        load_benchmark(benchmark_path),
        output_path=routes_output_path,
    )
    route_manifest_path = sexpr_manifest_path(routes_output_path)
    write_manifest(
        route_manifest_path,
        action=ACTION,
        source_files=[build_file_info(benchmark_path, label="retrocast_benchmark")],
        output_files={
            "routes": build_file_info(
                route_summary.output_file.path,
                label="primary_routes",
                content_sha256=route_summary.output_file.content_sha256,
            )
        },
        parameters={
            "source_format": "retrocast-benchmark-json-gz",
            "benchmark_name": route_summary.benchmark_name,
            "stock_name": route_summary.stock_name,
        },
        statistics={
            "targets_total": route_summary.targets_total,
            "routes_written": route_summary.routes_written,
            "targets_skipped_without_primary_route": route_summary.targets_skipped_without_primary_route,
        },
    )

    variations = [PROMPT_VARIATION_REGISTRY[mode] for mode in prompt_modes]
    eval_output_dir = benchmark_dir / "eval-sequences"
    sequence_summary = write_evaluation_sequences(
        iter_routes_from_sexpr(routes_output_path),
        output_dir=eval_output_dir,
        output_prefix=benchmark_name,
        variations=variations,
    )
    sequence_manifest_path = eval_output_dir / f"{benchmark_name}.manifest.json"
    write_manifest(
        sequence_manifest_path,
        action=ACTION,
        source_files=[
            build_file_info(
                routes_output_path,
                label="primary_routes",
                content_sha256=route_summary.output_file.content_sha256,
            )
        ],
        output_files=_build_output_files(sequence_summary),
        parameters={
            "output_prefix": benchmark_name,
            "variation_keys": [variation.key for variation in variations],
            "use_augmentation": False,
        },
        statistics={
            "source_route_count": sequence_summary.source_route_count,
            "total_sequences": sequence_summary.total_sequences,
            "sequence_counts_by_variation": _sequence_count_by_variation(sequence_summary),
        },
    )
    scan_sequence_files(
        paths=sorted(eval_output_dir.glob("*.sexpr.gz")),
        write_lengths=True,
    )

    route_manifest = load_json(route_manifest_path)
    sequence_manifest = load_json(sequence_manifest_path)

    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "benchmark": benchmark_name,
        "prompt_modes": [mode.value for mode in prompt_modes],
        "sources": {
            "benchmark_file": to_repo_relative_str(benchmark_path),
            "benchmark_manifest_file": (
                to_repo_relative_str(benchmark_manifest_path) if benchmark_manifest_path.exists() else None
            ),
        },
        "outputs": {
            "routes_file": routes_output_path.name,
            "sequence_manifest_file": str(Path("eval-sequences") / sequence_manifest_path.name),
        },
        "routes": route_manifest,
        "sequences": sequence_manifest,
    }
    manifest_path = benchmark_dir / "manifest.json"
    save_json(manifest, manifest_path, indent=2)

    logger.info(f"prepared benchmark sequences for {benchmark_name} in {benchmark_dir}")
    logger.info(f"wrote manifest to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="download retrocast benchmarks and convert them into t/tl evaluation sequences."
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=DEFAULT_BENCHMARKS,
        help="retrocast benchmark names to process.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="project-owned root directory under which benchmark assets should be materialized.",
    )
    parser.add_argument(
        "--prompt-modes",
        nargs="+",
        choices=PROMPT_VARIATION_REGISTRY.keys(),
        default=DEFAULT_PROMPT_MODES,
        help="prompt modes to materialize as benchmark sequences.",
    )
    args = parser.parse_args()

    output_root = _resolve_path(args.output_root)
    prompt_modes = [PromptMode(mode) for mode in args.prompt_modes]

    for benchmark_name in args.benchmarks:
        _prepare_benchmark(
            benchmark_name=benchmark_name,
            output_root=output_root,
            prompt_modes=prompt_modes,
        )


if __name__ == "__main__":
    main()
