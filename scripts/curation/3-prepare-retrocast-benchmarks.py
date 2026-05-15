"""
downloads retrocast benchmarks and prepares evaluation sequences directly.

usage:
    uv run scripts/curation/3-prepare-retrocast-benchmarks.py
    uv run scripts/curation/3-prepare-retrocast-benchmarks.py --benchmarks mkt-cnv-160 mkt-lin-500 --prompt-modes T TL

"""

import argparse
from pathlib import Path

from retrocast.datasets import download_benchmark
from retrocast.io import load_benchmark

from directmultistep.data.curation.analysis import scan_sequence_files
from directmultistep.data.curation.retrocast import stream_primary_routes_from_benchmark
from directmultistep.data.curation.sequences import write_evaluation_sequences
from directmultistep.data.io import build_file_info, write_manifest
from directmultistep.data.io.provenance import to_repo_relative_str
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY, PromptMode
from directmultistep.logging import configure_logging_for_cli, logger

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = BASE_DIR / "data" / "retrocast"
DEFAULT_BENCHMARKS = ["mkt-cnv-160", "mkt-lin-500"]
DEFAULT_PROMPT_MODES = ["T", "TL"]
ACTION = "scripts/curation/3-prepare-retrocast-benchmarks.py"


def _prepare_benchmark(
    *,
    benchmark_name: str,
    output_root: Path,
    prompt_modes: list[PromptMode],
) -> None:
    benchmark_path = download_benchmark(benchmark_name, output_dir=output_root, include_manifest=True)
    benchmark_manifest_path = benchmark_path.parent / f"{benchmark_path.name.removesuffix('.json.gz')}.manifest.json"
    benchmark = load_benchmark(benchmark_path)
    targets_total = len(benchmark.targets)
    skipped_without_primary_route = sum(target.primary_route is None for target in benchmark.targets.values())

    benchmark_dir = output_root / "1-benchmarks" / benchmark_name
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    variations = [PROMPT_VARIATION_REGISTRY[mode] for mode in prompt_modes]
    eval_output_dir = benchmark_dir / "eval-sequences"
    sequence_summary = write_evaluation_sequences(
        stream_primary_routes_from_benchmark(benchmark),
        output_dir=eval_output_dir,
        output_prefix=benchmark_name,
        variations=variations,
    )
    sequence_manifest_path = eval_output_dir / f"{benchmark_name}.manifest.json"
    write_manifest(
        sequence_manifest_path,
        action=ACTION,
        source_files=[build_file_info(benchmark_path, label="retrocast_benchmark")],
        output_files={
            key: build_file_info(file.path, label=key, content_sha256=file.content_sha256)
            for key, file in sorted(sequence_summary.output_files.items())
        },
        parameters={
            "source_format": "retrocast-benchmark-json-gz",
            "benchmark_name": benchmark.name,
            "stock_name": benchmark.stock_name,
            "prompt_modes": [mode.value for mode in prompt_modes],
            "source_benchmark_file": to_repo_relative_str(benchmark_path),
            "source_benchmark_manifest_file": (
                to_repo_relative_str(benchmark_manifest_path) if benchmark_manifest_path.exists() else None
            ),
            "output_prefix": benchmark_name,
            "variation_keys": [variation.key for variation in variations],
            "use_augmentation": False,
        },
        statistics={
            "targets_total": targets_total,
            "source_route_count": sequence_summary.source_route_count,
            "targets_skipped_without_primary_route": skipped_without_primary_route,
            "total_sequences": sequence_summary.total_sequences,
            "sequence_counts_by_variation": {
                key: file.line_count for key, file in sorted(sequence_summary.output_files.items())
            },
        },
    )
    scan_sequence_files(
        paths=sorted(eval_output_dir.glob("*.sexpr.gz")),
        write_lengths=True,
    )

    logger.info(f"prepared benchmark sequences for {benchmark_name} in {benchmark_dir}")
    logger.info(f"wrote manifest to {sequence_manifest_path}")


def main() -> None:
    configure_logging_for_cli()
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

    output_root = Path(args.output_root)
    prompt_modes = [PromptMode(mode) for mode in args.prompt_modes]

    for benchmark_name in args.benchmarks:
        _prepare_benchmark(
            benchmark_name=benchmark_name,
            output_root=output_root,
            prompt_modes=prompt_modes,
        )


if __name__ == "__main__":
    main()
