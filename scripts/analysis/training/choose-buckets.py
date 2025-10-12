"""
usage:
    uv run scripts/analysis/training/choose-buckets.py --lengths-file data/processed/paroutes/splits/split_2025-10-09-21-52_seed42/sequences/train-seq-lens.pt --num-head-buckets 8 --num-tail-buckets 4 --tail-split-percentile 95
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def choose_bucket_boundaries(lengths: np.ndarray, num_buckets: int) -> list[int]:
    """chooses optimal bucket boundaries based on quantiles for a given set of lengths."""
    if len(lengths) == 0:
        return []
    quantiles = np.linspace(0, 1, num_buckets + 1)
    boundaries = np.quantile(lengths, quantiles, method="higher").astype(int)
    return [int(b) for b in np.unique(boundaries)]


def align_to_multiple(n: int, m: int = 8) -> int:
    """rounds up n to the nearest multiple of m."""
    return ((n + m - 1) // m) * m


def main() -> None:
    parser = argparse.ArgumentParser(description="choose optimal bucket boundaries.")
    parser.add_argument("--lengths-file", type=Path, required=True, help="path to the .lengths.pt file.")
    parser.add_argument("--num-head-buckets", type=int, default=8, help="buckets for the main data distribution.")
    parser.add_argument("--num-tail-buckets", type=int, default=4, help="extra buckets for the long tail.")
    parser.add_argument(
        "--tail-split-percentile", type=float, default=95.0, help="percentile to define the 'long tail'."
    )
    args = parser.parse_args()

    print(f"loading lengths from {args.lengths_file}...")
    lengths_tensor = torch.load(args.lengths_file)
    lengths_np = lengths_tensor.numpy()
    total_sequences = len(lengths_np)
    print(f"loaded {len(lengths_np)} sequence lengths.")

    # 1. split data into 'head' and 'tail'
    tail_start_length = int(np.percentile(lengths_np, args.tail_split_percentile))
    head_lengths = lengths_np[lengths_np < tail_start_length]
    tail_lengths = lengths_np[lengths_np >= tail_start_length]

    print(f"\nsplitting data at the {args.tail_split_percentile:.0f}th percentile (length >= {tail_start_length})")
    print(f"  head: {len(head_lengths)} samples (< {tail_start_length})")
    print(f"  tail: {len(tail_lengths)} samples (>= {tail_start_length})")

    # 2. create boundaries for each part
    head_boundaries = choose_bucket_boundaries(head_lengths, args.num_head_buckets)
    tail_boundaries = choose_bucket_boundaries(tail_lengths, args.num_tail_buckets)

    # 3. combine, clean, and align
    combined_boundaries = sorted(list(set(head_boundaries + tail_boundaries)))

    # align all boundaries up to the nearest multiple of 8 for tensor core perf
    aligned_boundaries = [align_to_multiple(b) for b in combined_boundaries]
    final_boundaries = sorted(list(set(aligned_boundaries)))  # remove duplicates from alignment

    # --- start of the analysis block ---
    counts: Counter[int] = Counter()
    for length in lengths_np:
        for boundary in final_boundaries:
            if length <= boundary:
                counts[boundary] += 1
                break

    print("\n--- bucket distribution analysis ---")
    print(f"{'aligned max len':<15} | {'# samples':>12} | {'% of total':>12}")
    print("-" * 45)

    cumulative_samples = 0
    for boundary in final_boundaries:
        count = counts[boundary]
        percentage = (count / total_sequences) * 100
        cumulative_samples += count
        print(f"{boundary:<15} | {count:>12} | {percentage:>11.2f}%")

    print("-" * 45)
    print(f"{'total':<15} | {cumulative_samples:>12} | {100.0:>11.2f}%")
    # --- end of the analysis block ---

    print("\n--- suggested bucket boundaries (copy this) ---")
    print(f"bucket_boundaries = {final_boundaries}")
    print("\n")


if __name__ == "__main__":
    main()
