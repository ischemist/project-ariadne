"""
usage:
    uv run --extra viz scripts/analysis/training/plot-loss-curves.py
"""

from pathlib import Path

from directmultistep.analysis.training import plot_loss_curves

base_dir = Path(__file__).resolve().parents[3]


def main() -> None:
    runs: list[str] = ["6x3-0x0-256"]

    data_dir = base_dir / "data"
    logbook_dir = data_dir / "logbooks" / "training"
    metrics_dirs = [logbook_dir / run / "metrics" for run in runs]

    plot_dir = data_dir / "analysis" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig = plot_loss_curves(runs, metrics_dirs)

    html_path = plot_dir / "loss-curves.html"

    fig.write_html(str(html_path), include_plotlyjs="cdn")


if __name__ == "__main__":
    main()
