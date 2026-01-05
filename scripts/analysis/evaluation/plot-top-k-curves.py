"""
usage:
    uv run --extra viz scripts/analysis/evaluation/plot-top-k-curves.py --config 02-eval-topk-TLSe-runs
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.analysis.evaluation import (
    generate_summary_table,
    load_all_evaluation_data,
    plot_evaluation_curves,
)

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

    # 1. Load all evaluation data once upfront
    print("loading all evaluation data...")
    runs_data = load_all_evaluation_data(config.get("runs", []), logbook_dir)

    if not runs_data:
        print("  (error) no run data loaded. exiting.")
        return

    print(f"  loaded {len(runs_data)} run/eval combinations")

    # 2. Generate plots from pre-loaded data
    for plot_config in config.get("plots", []):
        filename_base = plot_config["output_filename"]
        metric_type = plot_config.get("metric_type", "top_k")

        # skip unsupported metrics from old configs
        if metric_type not in ["top_k", "solvability"]:
            print(f"skipping unsupported metric type '{metric_type}' in {filename_base}")
            continue

        print(f"processing plot config: {filename_base}")

        fig = plot_evaluation_curves(runs_data, plot_config)

        html_path = plot_dir / f"{filename_base}.html"
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        print(f"  -> saved plot to {html_path}")

    # 3. Generate summary tables from the complete dataset
    summary_config = config.get("summary")
    if not summary_config:
        print("  (info) no 'summary' configuration found. skipping table generation.")
        return

    milestones_b = summary_config.get("milestones_b")
    top_k_to_report = summary_config.get("top_k_to_report")

    if not milestones_b or not top_k_to_report:
        print("  (warning) 'milestones_b' or 'top_k_to_report' missing. skipping tables.")
        return

    print("  generating summary tables...")
    summary_outputs = generate_summary_table(runs_data, milestones_b, top_k_to_report)

    for table_name, md_string in summary_outputs.items():
        suffix = f"_summary_{table_name}"
        md_path = plot_dir / f"{args.config}{suffix}.md"  # save with config name prefix
        with open(md_path, "w") as f:
            f.write(md_string)
        print(f"  -> saved markdown summary to {md_path}")


if __name__ == "__main__":
    main()
