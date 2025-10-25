"""
usage:
    uv run --extra viz scripts/analysis/evaluation/plot-top-k-curves.py --config 02-eval-topk-TLSe-runs
"""

import argparse
import csv
from pathlib import Path

import yaml

from directmultistep.analysis.evaluation import plot_evaluation_curves

base_dir = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="eval-curves")
    args = parser.parse_args()

    data_dir = base_dir / "data"
    logbook_dir = data_dir / "logbooks"
    plot_dir = data_dir / "analysis" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    config_path = data_dir / "analysis" / f"{args.config}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    for plot_config in config.get("plots", []):
        print(f"generating plot: {plot_config['output_filename']}")
        fig, csv_data = plot_evaluation_curves(plot_config, logbook_dir)

        html_path = plot_dir / plot_config["output_filename"]
        fig.write_html(str(html_path), include_plotlyjs="cdn")
        print(f"  -> saved to {html_path}")

        csv_filename = plot_config["output_filename"].replace(".html", ".csv")
        csv_path = plot_dir / csv_filename

        top_k_metrics = plot_config.get("top_k_metrics", [1, 10])

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)

            header = ["tokens_processed"]
            for run in csv_data["runs"]:
                col_name = f"{run['name']}_{run['eval_name']}"
                for k in top_k_metrics:
                    header.append(f"{col_name}_top{k}")
            writer.writerow(header)

            tokens_to_data: dict[int, dict[str, dict[str, float]]] = {}
            for run in csv_data["runs"]:
                run_key = f"{run['name']}_{run['eval_name']}"
                for token, top_1, top_10 in zip(run["tokens"], run["top_1"], run["top_10"], strict=True):
                    rounded_token = round(token / 100_000_000) * 100_000_000
                    if rounded_token not in tokens_to_data:
                        tokens_to_data[rounded_token] = {}
                    tokens_to_data[rounded_token][run_key] = {"top_1": top_1, "top_10": top_10}

            sorted_tokens = sorted(tokens_to_data.keys())
            for token in sorted_tokens:
                row: list[str | float] = [token]
                for run in csv_data["runs"]:
                    run_key = f"{run['name']}_{run['eval_name']}"
                    run_data = tokens_to_data[token].get(run_key, {})
                    for k in top_k_metrics:
                        data_key = f"top_{k}"
                        row.append(run_data.get(data_key, ""))
                writer.writerow(row)

        print(f"  -> saved csv to {csv_path}")


if __name__ == "__main__":
    main()
