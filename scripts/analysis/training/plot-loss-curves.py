"""
usage:
    uv run --extra viz scripts/analysis/training/plot-loss-curves.py --config loss-detailed
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.analysis.training import plot_loss_curves

base_dir = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="loss-detailed")
    args = parser.parse_args()

    data_dir = base_dir / "data"
    logbook_dir = data_dir / "logbooks" / "training"
    plot_dir = data_dir / "analysis" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    config_path = data_dir / "analysis" / f"{args.config}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    for plot_config in config.get("plots", []):
        print(f"generating plot: {plot_config['output_filename']}")
        fig = plot_loss_curves(plot_config, logbook_dir)

        html_path = plot_dir / plot_config["output_filename"]
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        print(f"  -> saved to {html_path}")


if __name__ == "__main__":
    main()
