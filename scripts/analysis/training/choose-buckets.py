"""
usage:
    uv run scripts/analysis/training/choose-buckets.py --lengths-file data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/trainval-sequences-T-TL-TLSe-TSe-n5-ss-tl-control/training-augmented.lengths.pt --num-head-buckets 8 --num-tail-buckets 4 --tail-split-percentile 95

    uv run scripts/analysis/training/choose-buckets.py --lengths-file data/retrocast/training/paroutes/v2026-05-12/route-holdout-n1-n5/trainval-sequences-T-TL-TLSe-TSe/training-augmented.lengths.pt --num-head-buckets 8 --num-tail-buckets 4 --tail-split-percentile 95

    uv run scripts/analysis/training/choose-buckets.py --lengths-file data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5/training-sequences-TLSe/training-augmented.lengths.pt --num-head-buckets 8 --num-tail-buckets 4 --tail-split-percentile 95
"""

import argparse
from pathlib import Path

from icariadne.data.curation.analysis import create_bucket_boundaries


def main() -> None:
    parser = argparse.ArgumentParser(description="choose optimal bucket boundaries.")
    parser.add_argument("--lengths-file", type=Path, required=True, help="path to the .lengths.pt file.")
    parser.add_argument("--num-head-buckets", type=int, default=8, help="buckets for the main data distribution.")
    parser.add_argument("--num-tail-buckets", type=int, default=4, help="extra buckets for the long tail.")
    parser.add_argument(
        "--tail-split-percentile", type=float, default=95.0, help="percentile to define the 'long tail'."
    )
    args = parser.parse_args()

    create_bucket_boundaries(
        lengths_file=args.lengths_file,
        num_head_buckets=args.num_head_buckets,
        num_tail_buckets=args.num_tail_buckets,
        tail_split_percentile=args.tail_split_percentile,
    )


if __name__ == "__main__":
    main()
