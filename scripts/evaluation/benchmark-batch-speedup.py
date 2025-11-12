"""
benchmarks the speedup achieved by batched inference vs sequential inference.

this script measures wall-clock time and throughput for various batch sizes,
helping quantify the performance benefits of the batch_predict() method.

Usage:
    uv run scripts/evaluation/benchmark-batch-speedup.py
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from directmultistep.data.io import stream_sequence_from_sexpr
from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
from directmultistep.evaluation.utils import create_balanced_batches
from directmultistep.model.config import ModelConfig
from directmultistep.planner import SynthesisPlanner

# configuration
BASE_DIR = Path(__file__).resolve().parent.parent.parent
LOGBOOK_DIR = BASE_DIR / "data" / "logbooks" / "r2-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3"
CHECKPOINT_TOKENS = "18400300614"
TEST_DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "paroutes"
    / "test_sequences"
    / "n1-50"
    / "n1-50-target-length-sm-deepest.sexpr.gz"
)
OUTPUT_DIR = BASE_DIR / "data" / "analysis"

# benchmark parameters
BATCH_SIZES = [1, 2, 4, 8, 16]
BEAM_SIZE = 10
MAX_NEW_TOKENS = 1024
LENGTH_PENALTY = 0.5


def load_planner() -> SynthesisPlanner:
    """loads the trained model and creates a planner."""
    checkpoint_path = LOGBOOK_DIR / "training" / "checkpoints" / f"tokens_{CHECKPOINT_TOKENS}"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint_path}\nensure the training run exists at {LOGBOOK_DIR}"
        )

    config_path = LOGBOOK_DIR / "config.yaml"
    with open(config_path) as f:
        train_config_dict = yaml.safe_load(f)
    model_config = ModelConfig.model_validate(train_config_dict["model"])

    print(f"loading checkpoint: {checkpoint_path.name}")
    planner = SynthesisPlanner(
        checkpoint_path=checkpoint_path,
        model_config=model_config,
        vocab_version="v2_sexp_dms",
        device="cuda:0",
    )
    print("planner loaded successfully.\n")
    return planner


def load_benchmark_specs() -> list[SynthesisSpec]:
    """loads benchmark specs from the n1-50 test set."""
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(f"test data not found: {TEST_DATA_PATH}\nensure the processed test data exists.")

    print(f"loading specs from: {TEST_DATA_PATH.relative_to(BASE_DIR)}")

    specs = []
    for sequence in stream_sequence_from_sexpr(TEST_DATA_PATH):
        try:
            result = parse_synthesis_generation(sequence)
            specs.append(result.spec)
        except Exception as e:
            print(f"warning: failed to parse sequence: {e}")
            continue

    print(f"loaded {len(specs)} specs for benchmarking\n")
    return specs


def benchmark_sequential(*, planner: SynthesisPlanner, specs: list[SynthesisSpec]) -> float:
    """
    benchmarks sequential inference (one spec at a time).

    returns:
        total time in seconds
    """
    start = time.perf_counter()
    for spec in tqdm(specs, desc="sequential", unit="spec"):
        _ = planner.predict(
            specification=spec,
            beam_size=BEAM_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            length_penalty=LENGTH_PENALTY,
        )
    return time.perf_counter() - start


def benchmark_batched(*, planner: SynthesisPlanner, batches: list[list[SynthesisSpec]]) -> float:
    """
    benchmarks batched inference.

    returns:
        total time in seconds
    """
    start = time.perf_counter()
    for batch in tqdm(batches, desc="batched", unit="batch"):
        _ = planner.batch_predict(
            specifications=batch,
            beam_size=BEAM_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            length_penalty=LENGTH_PENALTY,
        )
    return time.perf_counter() - start


def save_results(results: list[dict[str, Any]], *, n_specs: int) -> Path:
    """saves benchmark results to a JSON file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"batch_benchmark_{timestamp}.json"

    output_data = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "checkpoint": f"tokens_{CHECKPOINT_TOKENS}",
            "test_data": str(TEST_DATA_PATH.relative_to(BASE_DIR)),
            "n_specs": n_specs,
        },
        "config": {
            "batch_sizes": BATCH_SIZES,
            "beam_size": BEAM_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "length_penalty": LENGTH_PENALTY,
        },
        "results": results,
    }

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    return output_file


def main() -> None:
    """main benchmark function."""
    print("=" * 80)
    print("batch inference speedup benchmark")
    print("=" * 80)
    print()
    print("configuration:")
    print(f"  batch sizes: {BATCH_SIZES}")
    print(f"  beam size: {BEAM_SIZE}")
    print(f"  max new tokens: {MAX_NEW_TOKENS}")
    print(f"  length penalty: {LENGTH_PENALTY}")
    print()

    # load planner and specs
    planner = load_planner()
    all_specs = load_benchmark_specs()

    print(f"benchmarking on {len(all_specs)} specs from n1-50 test set")
    print()

    # run sequential benchmark once (same for all batch sizes)
    print("=" * 80)
    print("running sequential baseline...")
    print("=" * 80)
    print()

    seq_time = benchmark_sequential(planner=planner, specs=all_specs)
    print(f"sequential time: {seq_time:.2f}s ({len(all_specs) / seq_time:.2f} specs/s)")
    print()

    # run batched benchmarks for each batch size
    print("=" * 80)
    print("running batched benchmarks...")
    print("=" * 80)
    print()

    results = []

    for batch_size in BATCH_SIZES:
        print(f"batch size: {batch_size}")
        print("-" * 40)

        # create balanced batches
        batches = create_balanced_batches(all_specs, batch_size)
        print(f"  created {len(batches)} balanced batches")

        # benchmark batched
        batch_time = benchmark_batched(planner=planner, batches=batches)
        speedup = seq_time / batch_time if batch_time > 0 else 0
        throughput_batch = len(all_specs) / batch_time if batch_time > 0 else 0

        print(f"  batched time: {batch_time:.2f}s")
        print(f"  speedup: {speedup:.2f}x")
        print(f"  throughput: {throughput_batch:.2f} specs/s")
        print()

        results.append(
            {
                "batch_size": batch_size,
                "n_batches": len(batches),
                "batched_time": batch_time,
                "speedup": speedup,
                "throughput_batched": throughput_batch,
            }
        )

    # summary table
    print("=" * 80)
    print("summary")
    print("=" * 80)
    print()
    print(f"sequential baseline: {seq_time:.2f}s ({len(all_specs)} specs)")
    print()
    print(f"{'Batch Size':<12} {'Batches':<10} {'Time (s)':<12} {'Speedup':<10} {'Throughput (specs/s)':<22}")
    print("-" * 80)

    for r in results:
        print(
            f"{r['batch_size']:<12} {r['n_batches']:<10} {r['batched_time']:<12.2f} "
            f"{r['speedup']:<10.2f}x {r['throughput_batched']:<22.2f}"
        )

    print()

    # save results
    output_file = save_results(results, n_specs=len(all_specs))
    print(f"results saved to: {output_file.relative_to(BASE_DIR)}")
    print()

    # analysis
    avg_speedup = sum(r["speedup"] for r in results) / len(results)
    max_result = max(results, key=lambda r: r["speedup"])

    print("=" * 80)
    print("key findings")
    print("=" * 80)
    print(f"  average speedup: {avg_speedup:.2f}x")
    print(f"  max speedup: {max_result['speedup']:.2f}x (batch_size={max_result['batch_size']})")
    print()


if __name__ == "__main__":
    main()
