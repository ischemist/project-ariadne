"""
usage:
    uv run --extra viz scripts/analysis/evaluation/plot-top-k-curves.py --config 02-eval-topk-TLSe-runs
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.analysis.evaluation import generate_summary_tables, plot_evaluation_curves

base_dir = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=str, required=True, help="name of the analysis config yaml file (without extension)"
    )
    args = parser.parse_args()

    data_dir = base_dir / "data"
    logbook_dir = data_dir / "logbooks"
    analysis_dir = data_dir / "analysis"
    plot_dir = analysis_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    config_path = analysis_dir / f"{args.config}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    for plot_config in config.get("plots", []):
        filename_base = plot_config["output_filename"].removesuffix(".html")
        print(f"processing plot config: {filename_base}")

        # 1. generate and save the plot
        fig, runs_data = plot_evaluation_curves(plot_config, logbook_dir)
        html_path = plot_dir / f"{filename_base}.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        print(f"  -> saved plot to {html_path}")

        # 2. generate and save summary tables, if configured
        summary_config = plot_config.get("summary")
        if not summary_config:
            print("  (info) no 'summary' configuration found. skipping table generation.")
            continue

        milestones_b = summary_config.get("milestones_b")
        top_k_to_report = summary_config.get("top_k_to_report")

        if not milestones_b or not top_k_to_report:
            print("  (warning) 'milestones_b' or 'top_k_to_report' missing in summary config. skipping tables.")
            continue

        print("  generating summary tables...")
        csv_string, md_string = generate_summary_tables(runs_data, milestones_b, top_k_to_report)

        # save csv summary
        csv_path = plot_dir / f"{filename_base}_summary.csv"
        with open(csv_path, "w", newline="") as f:
            f.write(csv_string)
        print(f"  -> saved csv summary to {csv_path}")

        # save markdown summary
        md_path = plot_dir / f"{filename_base}_summary.md"
        with open(md_path, "w") as f:
            f.write(md_string)
        print(f"  -> saved markdown summary to {md_path}")


if __name__ == "__main__":
    main()
