"""
usage:
    uv run --extra viz scripts/analysis/training/lr-finder.py --run-folder 6x3-0x0-256
"""

import argparse
from pathlib import Path

from directmultistep.analysis.training import plot_lr_finder

base_dir = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(description="generate and save the lr finder plot.")
    parser.add_argument(
        "--run-folder",
        type=Path,
        required=True,
        help="path to the run folder containing the metrics.",
    )
    args = parser.parse_args()

    logbook_dir = base_dir / "data" / "logbooks" / "training"
    run_dir = logbook_dir / args.run_folder

    # define paths
    csv_path = run_dir / "metrics" / "lr_finder_results.csv"
    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"reading from: {csv_path}")

    # generate the plot
    fig = plot_lr_finder(csv_path)

    # save outputs
    html_path = plot_dir / "lr_finder.html"
    jpg_path = plot_dir / "lr_finder.jpg"

    fig.write_html(str(html_path), include_plotlyjs="cdn")
    # requires kaleido to be installed
    fig.write_image(str(jpg_path), scale=2)

    print(f"plots saved to: {plot_dir.relative_to(base_dir)}")


if __name__ == "__main__":
    main()
