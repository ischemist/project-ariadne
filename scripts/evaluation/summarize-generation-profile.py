"""
summarize `generation_profile.jsonl` files emitted by run-bench profiling.

example:
    uv run scripts/evaluation/summarize-generation-profile.py \
        data/logbooks/RUN/evaluations/retrocast_export/2-raw/MODEL/BENCH/generation_profile.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="summarize ariadne generation profile jsonl artifacts")
    parser.add_argument("profile_paths", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="emit machine-readable json")
    args = parser.parse_args()

    summaries = [summarize_profile(path) for path in args.profile_paths]
    if args.json:
        print(json.dumps(summaries, indent=2))
        return

    for summary in summaries:
        print(summary["path"])
        print(f"  batches:        {summary['n_batches']}")
        print(f"  targets:        {summary['n_targets']}")
        print(f"  search:         {summary['initial_beam_size']} -> {summary['final_beam_size']}")
        print(f"  total wall:     {summary['total_batch_wall_time_s']:.2f}s")
        print(f"  mean/target:    {summary['mean_wall_time_per_target_s']:.3f}s")
        print(f"  batch p50/p90:  {summary['batch_wall_time_p50_s']:.2f}s / {summary['batch_wall_time_p90_s']:.2f}s")
        print(f"  cuda peak alloc:{_format_optional_mb(summary['max_cuda_peak_allocated_mb'])}")
        print(f"  cuda peak rsvd: {_format_optional_mb(summary['max_cuda_peak_reserved_mb'])}")


def summarize_profile(path: Path) -> dict[str, Any]:
    rows = list(_read_jsonl(path))
    if not rows:
        raise ValueError(f"empty generation profile: {path}")
    batch_wall_times = [float(row.get("batch_wall_time_s", row["wall_time_s"])) for row in rows]
    target_counts = [int(row.get("target_count", row["batch_size"])) for row in rows]
    total_targets = sum(target_counts)
    return {
        "path": str(path),
        "n_batches": len(rows),
        "n_targets": total_targets,
        "initial_beam_size": rows[0].get("initial_beam_size"),
        "final_beam_size": rows[0].get("final_beam_size"),
        "total_batch_wall_time_s": sum(batch_wall_times),
        "mean_wall_time_per_target_s": sum(batch_wall_times) / max(total_targets, 1),
        "batch_wall_time_p50_s": statistics.median(batch_wall_times),
        "batch_wall_time_p90_s": _quantile(batch_wall_times, 0.9),
        "max_cuda_peak_allocated_mb": _max_optional(row.get("cuda_peak_allocated_mb") for row in rows),
        "max_cuda_peak_reserved_mb": _max_optional(row.get("cuda_peak_reserved_mb") for row in rows),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _quantile(values: list[float], q: float) -> float:
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    idx = min(int(round(q * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[idx]


def _max_optional(values: Any) -> float | None:
    present = [float(value) for value in values if value is not None]
    return max(present) if present else None


def _format_optional_mb(value: float | None) -> str:
    if value is None:
        return " n/a"
    return f" {value:.1f} mb"


if __name__ == "__main__":
    main()
