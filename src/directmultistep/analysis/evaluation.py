import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import qualitative_light
from ischemist.style.plotly import Styler


def _load_evaluation_data(run_dir: Path, eval_name: str) -> dict[str, Any]:
    """loads all top-k accuracy metrics from a run's evaluation directory.

    this function is agnostic to which 'k' values are present, parsing all 'top_k'
    entries it finds in the json files. it's designed to be robust against missing
    or malformed files within a sequence of evaluations.
    """
    eval_dir = run_dir / "evaluations" / eval_name
    if not eval_dir.exists():
        raise FileNotFoundError(f"evaluation directory not found: {eval_dir}")

    metric_files = sorted(list(eval_dir.glob("metrics_tokens_*.json")))
    if not metric_files:
        raise FileNotFoundError(f"no metric files ('metrics_tokens_*.json') found in: {eval_dir}")

    # use a temporary dict to collect data before sorting
    # format: {token: {k: accuracy}}
    raw_data: dict[int, dict[int, float]] = defaultdict(dict)

    for metric_file in metric_files:
        match = re.search(r"tokens_(\d+)", metric_file.name)
        if not match:
            continue
        try:
            tokens = int(match.group(1))
            with open(metric_file) as f:
                data = json.load(f)

            top_k_data = data.get("top_k_accuracy", {})
            if not isinstance(top_k_data, dict):
                continue

            for key, value in top_k_data.items():
                k_match = re.search(r"top_(\d+)", key)
                if k_match:
                    k = int(k_match.group(1))
                    raw_data[tokens][k] = float(value)

        except (KeyError, json.JSONDecodeError, ValueError) as e:
            print(f"  (warning) could not parse {metric_file.name}: {e}. skipping.")
            continue

    if not raw_data:
        raise ValueError(f"no valid metric data could be parsed from {eval_dir}")

    # sort by token count and unpack into the final structure
    sorted_tokens = sorted(raw_data.keys())

    # create a structure to hold unpacked, sorted data
    # format: {k: [acc_t1, acc_t2, ...]}
    accuracies: dict[int, list[float]] = defaultdict(list)

    # get all unique k values found across all time steps
    all_k = sorted({k for token_data in raw_data.values() for k in token_data})

    for t in sorted_tokens:
        for k in all_k:
            # append value if it exists for this token, otherwise append nan
            # to maintain alignment between token and accuracy lists
            accuracies[k].append(raw_data[t].get(k, np.nan))

    return {"tokens": sorted_tokens, "accuracies": accuracies}


HOVER_TEMPLATE = (
    "<b>%{fullData.name}</b><br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Accuracy</b>: %{customdata[1]:.2%}<extra></extra>"
)
MARKER_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down", "star"]
DASH_STYLES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def plot_evaluation_curves(plot_config: dict[str, Any], logbook_dir: Path) -> tuple[go.Figure, list[dict[str, Any]]]:
    """generates evaluation accuracy plots from a configuration dictionary.

    returns:
        a tuple containing the plotly Figure object and the raw, unprocessed
        data for all runs, which can be used for subsequent analysis like
        generating summary tables.
    """
    fig = go.Figure()
    top_k_to_plot = plot_config.get("top_k_metrics", [1, 10])
    all_runs_data = []

    for i, run_config in enumerate(plot_config["runs"]):
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        eval_names = run_config.get("eval_names", [])

        if not eval_names:
            print(f"  (warning) no eval_names specified for run '{run_name}'")
            continue

        base_color = qualitative_light[i % len(qualitative_light)]
        run_dir = logbook_dir / run_name

        for eval_idx, eval_name in enumerate(eval_names):
            try:
                eval_data = _load_evaluation_data(run_dir, eval_name)
                # store raw data for summarization
                all_runs_data.append(
                    {
                        "name": display_name,
                        "eval_name": eval_name,
                        "data": eval_data,
                    }
                )
            except (FileNotFoundError, ValueError) as e:
                print(f"  (warning) could not load data for run '{run_name}' with eval_name '{eval_name}': {e}")
                continue

            marker_symbol = MARKER_SYMBOLS[eval_idx % len(MARKER_SYMBOLS)]
            dash_style = DASH_STYLES[eval_idx % len(DASH_STYLES)]

            for k in top_k_to_plot:
                if k not in eval_data["accuracies"]:
                    print(f"  (info) top_{k} metric not found for {run_name}/{eval_name}. skipping plot trace.")
                    continue

                tokens = np.array(eval_data["tokens"])
                accuracy_data = np.array(eval_data["accuracies"][k])

                # filter out nans for plotting
                valid_indices = ~np.isnan(accuracy_data)
                if not np.any(valid_indices):
                    continue

                custom_data = np.stack([tokens[valid_indices], accuracy_data[valid_indices]], axis=-1)

                fig.add_trace(
                    go.Scatter(
                        x=tokens[valid_indices],
                        y=accuracy_data[valid_indices],
                        mode="lines+markers",
                        name=f"{display_name} - {eval_name} - Top {k}",
                        line=dict(color=base_color.hex_code, width=2, dash=dash_style),
                        marker=dict(symbol=marker_symbol, size=5),
                        legendgroup=display_name,
                        customdata=custom_data,
                        hovertemplate=HOVER_TEMPLATE,
                    )
                )

    x_axis_type = plot_config.get("x_axis_scale", "log")
    if x_axis_type not in ["linear", "log"]:
        x_axis_type = "log"

    fig.update_layout(
        title_text=plot_config.get("title", "Evaluation Accuracy"),
        xaxis_title="Tokens Trained",
        yaxis_title="Top-k Accuracy",
        xaxis_type=x_axis_type,
        yaxis=dict(tickformat=".0%"),
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(orientation="h", y=-0.21),
        hovermode="closest",
        height=1000,
    )

    Styler(dark_mode=True).apply_style(fig)
    return fig, all_runs_data


def generate_summary_tables(
    runs_data: list[dict[str, Any]],
    milestones_b: list[int | str],
    top_k_to_report: list[int],
) -> tuple[str, str]:
    """creates summary tables in csv and markdown format.

    this function distills training runs into a compact table showing peak
    performance at given token milestones (e.g., 5b, 10b) and the absolute
    best performance, enabling quick, high-level comparisons.
    """
    headers = ["run", "eval_name"]
    for m in milestones_b:
        for k in top_k_to_report:
            headers.append(f"top{k} @ {m}B" if isinstance(m, int) else f"top{k} @ best")

    summary_data = []
    for run in runs_data:
        row = {"run": run["name"], "eval_name": run["eval_name"]}
        tokens = np.array(run["data"]["tokens"])

        for k in top_k_to_report:
            accuracies = np.array(run["data"]["accuracies"].get(k, []))
            if accuracies.size == 0:
                for m in milestones_b:
                    key = f"top{k} @ {m}B" if isinstance(m, int) else f"top{k} @ best"
                    row[key] = "N/A"
                continue

            for m in milestones_b:
                key = f"top{k} @ {m}B" if isinstance(m, int) else f"top{k} @ best"

                if m == "best":
                    peak_acc = np.nanmax(accuracies) if not np.all(np.isnan(accuracies)) else "N/A"
                else:
                    milestone_tokens = cast(int, m) * 1_000_000_000
                    # find peak performance *up to* the milestone
                    indices = np.where(tokens <= milestone_tokens)[0]
                    if indices.size == 0:
                        peak_acc = "N/A"
                    else:
                        relevant_acc = accuracies[indices]
                        if np.all(np.isnan(relevant_acc)):
                            peak_acc = "N/A"
                        else:
                            peak_acc = np.nanmax(relevant_acc)

                row[key] = peak_acc
        summary_data.append(row)

    # generate csv string
    with io.StringIO() as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in summary_data:
            # format for csv (raw numbers)
            csv_row = {h: f"{v:.4f}" if isinstance(v, (float, np.floating)) else v for h, v in row.items()}
            writer.writerow(csv_row)
        csv_string = f.getvalue()

    # generate markdown string
    md_header = f"| {' | '.join(headers)} |"
    md_separator = f"| {'| '.join(['--- '] * len(headers))}|"
    md_rows = [md_header, md_separator]
    for row in summary_data:
        md_row_values = [
            str(v) if isinstance(v, str) else f"{v:.1%}" if isinstance(v, (float, np.floating)) else str(v)
            for h, v in row.items()
        ]
        md_rows.append(f"| {' | '.join(md_row_values)} |")
    md_string = "\n".join(md_rows)

    return csv_string, md_string
