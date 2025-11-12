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

from directmultistep.data.io import stream_sequence_from_sexpr
from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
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
N_WARMUP = 2  # warmup iterations to stabilize timing
N_TRIALS = 3  # number of timing trials for averaging
BEAM_SIZE = 10
MAX_NEW_TOKENS = 256
LENGTH_PENALTY = 0.5
MAX_TEST_SPECS = 50  # use first N specs from test set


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
        device="cpu",  # use CPU for fair comparison (GPU would require more careful timing)
    )
    print("planner loaded successfully.\n")
    return planner


def get_benchmark_specs() -> list[SynthesisSpec]:
    """
    loads benchmark specs from the n1-50 test set.
    returns up to MAX_TEST_SPECS specs for benchmarking.
    """
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(f"test data not found: {TEST_DATA_PATH}\nensure the processed test data exists.")

    print(f"loading specs from: {TEST_DATA_PATH.relative_to(BASE_DIR)}")

    specs = []
    for i, sequence in enumerate(stream_sequence_from_sexpr(TEST_DATA_PATH)):
        if i >= MAX_TEST_SPECS:
            break

        # parse the sequence to extract the spec
        try:
            result = parse_synthesis_generation(sequence)
            specs.append(result.spec)
        except Exception as e:
            print(f"warning: failed to parse sequence {i}: {e}")
            continue

    print(f"loaded {len(specs)} specs for benchmarking\n")
    return specs


def benchmark_sequential(planner: SynthesisPlanner, specs: list[SynthesisSpec], n_specs: int) -> float:
    """
    benchmark sequential inference (one spec at a time).
    returns average time per iteration in seconds.
    """
    test_specs = specs[:n_specs]
    times = []

    # warmup
    for _ in range(N_WARMUP):
        for spec in test_specs:
            _ = planner.predict(
                specification=spec,
                beam_size=BEAM_SIZE,
                max_new_tokens=MAX_NEW_TOKENS,
                length_penalty=LENGTH_PENALTY,
            )

    # actual timing
    for _ in range(N_TRIALS):
        start = time.perf_counter()
        for spec in test_specs:
            _ = planner.predict(
                specification=spec,
                beam_size=BEAM_SIZE,
                max_new_tokens=MAX_NEW_TOKENS,
                length_penalty=LENGTH_PENALTY,
            )
        end = time.perf_counter()
        times.append(end - start)

    return sum(times) / len(times)


def benchmark_batched(planner: SynthesisPlanner, specs: list[SynthesisSpec], n_specs: int) -> float:
    """
    benchmark batched inference (all specs at once).
    returns average time per iteration in seconds.
    """
    test_specs = specs[:n_specs]
    times = []

    # warmup
    for _ in range(N_WARMUP):
        _ = planner.batch_predict(
            specifications=test_specs,
            beam_size=BEAM_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            length_penalty=LENGTH_PENALTY,
        )

    # actual timing
    for _ in range(N_TRIALS):
        start = time.perf_counter()
        _ = planner.batch_predict(
            specifications=test_specs,
            beam_size=BEAM_SIZE,
            max_new_tokens=MAX_NEW_TOKENS,
            length_penalty=LENGTH_PENALTY,
        )
        end = time.perf_counter()
        times.append(end - start)

    return sum(times) / len(times)


def save_results(results: list[dict[str, Any]], config: dict[str, Any]) -> Path:
    """saves benchmark results to a JSON file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"batch_benchmark_{timestamp}.json"

    output_data = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "checkpoint": f"tokens_{CHECKPOINT_TOKENS}",
            "test_data": str(TEST_DATA_PATH.relative_to(BASE_DIR)),
        },
        "config": config,
        "results": results,
        "summary": {
            "avg_speedup": sum(r["speedup"] for r in results) / len(results) if results else 0,
            "max_speedup": max(r["speedup"] for r in results) if results else 0,
            "max_speedup_batch_size": max(results, key=lambda r: r["speedup"])["batch_size"] if results else 0,
        },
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
    print(f"  warmup iterations: {N_WARMUP}")
    print(f"  timing trials: {N_TRIALS}")
    print(f"  beam size: {BEAM_SIZE}")
    print(f"  max new tokens: {MAX_NEW_TOKENS}")
    print(f"  length penalty: {LENGTH_PENALTY}")
    print(f"  max test specs: {MAX_TEST_SPECS}")
    print()

    # load planner
    planner = load_planner()

    # get specs
    all_specs = get_benchmark_specs()
    max_batch_size = max(BATCH_SIZES)

    if len(all_specs) < max_batch_size:
        print(f"warning: only {len(all_specs)} specs available, max batch size is {max_batch_size}")
        print("some batch sizes will be skipped.")
        print()

    # run benchmarks
    print("=" * 80)
    print("running benchmarks...")
    print("=" * 80)
    print()

    results = []

    for batch_size in BATCH_SIZES:
        if batch_size > len(all_specs):
            print(f"skipping batch_size={batch_size} (not enough specs)")
            continue

        print(f"batch size: {batch_size}")
        print("-" * 40)

        # sequential
        print("  running sequential...")
        seq_time = benchmark_sequential(planner, all_specs, batch_size)
        print(f"    average time: {seq_time:.3f}s")

        # batched
        print("  running batched...")
        batch_time = benchmark_batched(planner, all_specs, batch_size)
        print(f"    average time: {batch_time:.3f}s")

        # calculate speedup
        speedup = seq_time / batch_time if batch_time > 0 else 0
        throughput_seq = batch_size / seq_time if seq_time > 0 else 0
        throughput_batch = batch_size / batch_time if batch_time > 0 else 0

        print(f"    speedup: {speedup:.2f}x")
        print(f"    throughput: {throughput_seq:.2f} -> {throughput_batch:.2f} specs/s")
        print()

        results.append(
            {
                "batch_size": batch_size,
                "sequential_time": seq_time,
                "batched_time": batch_time,
                "speedup": speedup,
                "throughput_sequential": throughput_seq,
                "throughput_batched": throughput_batch,
            }
        )

    # summary table
    print("=" * 80)
    print("summary")
    print("=" * 80)
    print()
    print(f"{'Batch':<8} {'Sequential (s)':<15} {'Batched (s)':<15} {'Speedup':<10} {'Throughput (specs/s)':<25}")
    print("-" * 80)

    for result in results:
        print(
            f"{result['batch_size']:<8} "
            f"{result['sequential_time']:<15.3f} "
            f"{result['batched_time']:<15.3f} "
            f"{result['speedup']:<10.2f}x "
            f"{result['throughput_sequential']:.2f} -> {result['throughput_batched']:.2f}"
        )

    print()

    # save results
    config = {
        "batch_sizes": BATCH_SIZES,
        "n_warmup": N_WARMUP,
        "n_trials": N_TRIALS,
        "beam_size": BEAM_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "length_penalty": LENGTH_PENALTY,
        "max_test_specs": MAX_TEST_SPECS,
    }

    output_file = save_results(results, config)
    print(f"results saved to: {output_file.relative_to(BASE_DIR)}")
    print()

    print("=" * 80)
    print("benchmark complete!")
    print("=" * 80)

    # analysis
    if results:
        avg_speedup = sum(r["speedup"] for r in results) / len(results)
        max_speedup = max(r["speedup"] for r in results)
        max_speedup_batch = max(results, key=lambda r: r["speedup"])["batch_size"]

        print()
        print("key findings:")
        print(f"  - average speedup: {avg_speedup:.2f}x")
        print(f"  - maximum speedup: {max_speedup:.2f}x (at batch_size={max_speedup_batch})")
        print()

        if avg_speedup > 1.5:
            print("✓ batching provides significant speedup!")
        elif avg_speedup > 1.1:
            print("~ batching provides moderate speedup.")
        else:
            print("! batching overhead may be limiting speedup (consider GPU for better gains).")


if __name__ == "__main__":
    main()
