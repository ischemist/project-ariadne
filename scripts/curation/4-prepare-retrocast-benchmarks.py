"""
downloads retrocast benchmarks and prepares primary-route evaluation sequences.

usage:
    uv run scripts/curation/4-prepare-retrocast-benchmarks.py
    uv run scripts/curation/4-prepare-retrocast-benchmarks.py --benchmarks mkt-cnv-160 mkt-lin-500 --prompt-modes T TL

"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from retrocast.datasets import download_benchmark

from directmultistep.data.curation.utils import (
    convert_retrocast_benchmark_primary_routes_to_sexpr,
    pre_generate_evaluation_sequences,
    scan_sequence_files,
    to_repo_relative_str,
)
from directmultistep.data.prompt import PROMPT_VARIATION_REGISTRY, PromptMode
from directmultistep.logging import logger

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = BASE_DIR / "data" / "processed" / "retrocast"
DEFAULT_BENCHMARKS = ["mkt-cnv-160", "mkt-lin-500"]
DEFAULT_PROMPT_MODES = ["T", "TL"]


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def _benchmark_manifest_path(benchmark_path: Path) -> Path:
    return benchmark_path.parent / f"{benchmark_path.name.removesuffix('.json.gz')}.manifest.json"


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
    route_manifest_path = convert_retrocast_benchmark_primary_routes_to_sexpr(
        input_path=benchmark_path,
        output_path=routes_output_path,
    )

    variations = [PROMPT_VARIATION_REGISTRY[mode] for mode in prompt_modes]
    eval_output_dir = benchmark_dir / "eval-sequences"
    pre_generate_evaluation_sequences(
        input_routes_path=routes_output_path,
        output_dir=eval_output_dir,
        output_prefix=benchmark_name,
        variations=variations,
    )
    scan_sequence_files(
        paths=sorted(eval_output_dir.glob("*.sexpr.gz")),
        write_lengths=True,
    )

    sequence_manifest_path = eval_output_dir / f"{benchmark_name}.manifest.json"
    with route_manifest_path.open(encoding="utf-8") as f:
        route_manifest = json.load(f)
    with sequence_manifest_path.open(encoding="utf-8") as f:
        sequence_manifest = json.load(f)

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
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    route_manifest_path.unlink(missing_ok=True)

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
        choices=[mode.value for mode in PROMPT_VARIATION_REGISTRY],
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
