import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import qualitative_light
from ischemist.style.plotly import Styler
from pydantic import BaseModel, Field


class TopK(BaseModel):
    k: int
    accuracy: float


class SolvedCount(BaseModel):
    n_valid: int
    count: int


class EvalResult(BaseModel):
    eval_name: str
    tokens: int
    top_k: list[TopK] = Field(default_factory=list)
    targets_with_at_least: list[SolvedCount] = Field(default_factory=list)
    avg_routes_per_target: float | None = None


def _parse_top_k_from_dict(top_k_dict: dict[str, float]) -> list[TopK]:
    """extracts TopK objects from top_k_accuracy dict."""
    top_k_list = []
    for key, value in top_k_dict.items():
        k_match = re.search(r"top_(\d+)", key)
        if k_match:
            k = int(k_match.group(1))
            top_k_list.append(TopK(k=k, accuracy=float(value)))
    return sorted(top_k_list, key=lambda x: x.k)


def _parse_solved_counts_from_dict(targets_dict: dict[str, int]) -> list[SolvedCount]:
    """extracts SolvedCount objects from targets_with_at_least dict."""
    solved_list = []
    for key, count in targets_dict.items():
        n_match = re.search(r"(\d+)_routes", key)
        if n_match:
            n_valid = int(n_match.group(1))
            solved_list.append(SolvedCount(n_valid=n_valid, count=int(count)))
    return sorted(solved_list, key=lambda x: x.n_valid)


def _load_evaluation_data(run_dir: Path, eval_name: str) -> list[EvalResult]:
    """loads all evaluation results from a run's evaluation directory.

    returns one EvalResult per checkpoint, sorted by token count. designed to be
    robust against missing or malformed files within a sequence of evaluations.
    """
    eval_dir = run_dir / "evaluations" / eval_name
    if not eval_dir.exists():
        raise FileNotFoundError(f"evaluation directory not found: {eval_dir}")

    metric_files = sorted(list(eval_dir.glob("metrics_tokens_*.json")))
    if not metric_files:
        raise FileNotFoundError(f"no metric files ('metrics_tokens_*.json') found in: {eval_dir}")

    results: list[EvalResult] = []

    for metric_file in metric_files:
        match = re.search(r"tokens_(\d+)", metric_file.name)
        if not match:
            continue
        try:
            tokens = int(match.group(1))
            with open(metric_file) as f:
                data = json.load(f)

            # parse top-k accuracy metrics
            top_k_list = _parse_top_k_from_dict(data.get("top_k_accuracy", {}))
            if not top_k_list:
                continue

            # parse targets_with_at_least metrics (may not exist in older files)
            targets_list = _parse_solved_counts_from_dict(data.get("targets_with_at_least", {}))

            # parse avg_routes_per_target (may not exist in older files)
            avg_routes = data.get("avg_routes_per_target")

            results.append(
                EvalResult(
                    eval_name=eval_name,
                    tokens=tokens,
                    top_k=top_k_list,
                    targets_with_at_least=targets_list,
                    avg_routes_per_target=avg_routes,
                )
            )

        except (KeyError, json.JSONDecodeError, ValueError) as e:
            print(f"  (warning) could not parse {metric_file.name}: {e}. skipping.")
            continue

    if not results:
        raise ValueError(f"no valid metric data could be parsed from {eval_dir}")

    # sort by token count
    return sorted(results, key=lambda x: x.tokens)


HOVER_TEMPLATE = (
    "<b>%{fullData.name}</b><br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Accuracy</b>: %{customdata[1]:.2%}<extra></extra>"
)
MARKER_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down", "star"]
DASH_STYLES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def plot_evaluation_curves(
    runs: list[dict[str, Any]], plot_config: dict[str, Any], logbook_dir: Path
) -> tuple[go.Figure, list[dict[str, Any]]]:
    """generates evaluation accuracy plots from a configuration dictionary.

    returns:
        a tuple containing the plotly Figure object and the raw, unprocessed
        data for all runs, which can be used for subsequent analysis like
        generating summary tables.
    """
    fig = go.Figure()
    top_k_to_plot = plot_config.get("top_k_metrics", [1, 10])
    all_runs_data = []

    for i, run_config in enumerate(runs):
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


def _calculate_milestone_performance(
    run_data: dict[str, Any], milestones_b: list[int | str], top_k_to_report: list[int]
) -> dict[str, Any]:
    """calculates performance for a single run against a set of milestones.

    for a given milestone (e.g., 5b tokens), this function finds the first
    evaluation checkpoint at or after that point and reports its value. this avoids
    interpolation and reports what was actually measured near the milestone.
    """
    result_row = {"run": run_data["name"], "eval_name": run_data["eval_name"]}
    tokens = np.array(run_data["data"]["tokens"])

    for m in milestones_b:
        for k in top_k_to_report:
            header_key = f"top{k} @ {m}B" if isinstance(m, int | float) else f"top{k} @ best"
            accuracies = np.array(run_data["data"]["accuracies"].get(k, []))

            # if metric doesn't exist for this run at all, it's n/a everywhere.
            if accuracies.size == 0 or np.all(np.isnan(accuracies)):
                result_row[header_key] = "N/A"
                continue

            if m == "best":
                # "best" is the only case where we look backwards via nanmax.
                value = np.nanmax(accuracies)
            else:
                milestone_tokens = m * 1_000_000_000
                idx = np.searchsorted(tokens, milestone_tokens)

                # if idx is out of bounds, no checkpoint exists after the milestone.
                if idx >= len(tokens):
                    value = "N/A"
                else:
                    # report the value at that specific checkpoint.
                    acc = accuracies[idx]
                    value = "N/A" if np.isnan(acc) else acc

            result_row[header_key] = value

    return result_row


def _format_as_markdown(headers: list[str], data_rows: list[dict[str, Any]]) -> str:
    """formats summary data into a github-flavored markdown table string."""
    md_header = f"| {' | '.join(headers)} |"
    md_separator = f"|{'|'.join(['---'] * len(headers))}|"
    md_rows = [md_header, md_separator]
    for row in data_rows:
        row_values = [row.get(h, "") for h in headers]
        formatted_values = [
            str(v) if isinstance(v, str) else f"{v:.1%}" if isinstance(v, (float, np.floating)) else str(v)
            for v in row_values
        ]
        md_rows.append(f"| {' | '.join(formatted_values)} |")
    return "\n".join(md_rows)


def generate_summary_table(
    runs_data: list[dict[str, Any]],
    milestones_b: list[int | str],
    top_k_to_report: list[int],
    mode: str = "wide",
) -> dict[str, str]:
    """creates summary tables by orchestrating calculation and formatting.

    supports two modes:
    - "wide": a single table with metrics interleaved as columns.
    - "split": one table per top-k metric, for easier comparison on that metric.
    """
    # this part is the same: calculate a full dataset containing all possible values.
    # each dict in summary_data contains all metrics for one run.
    summary_data = [_calculate_milestone_performance(run, milestones_b, top_k_to_report) for run in runs_data]

    # this is the new part: dispatch to different formatting logic based on mode.
    if mode == "split":
        outputs = {}
        for k in top_k_to_report:
            # for each metric, define the headers for its dedicated table.
            split_headers = ["run", "eval_name"]
            for m in milestones_b:
                header = f"top{k} @ {m}B" if isinstance(m, int | float) else f"top{k} @ best"
                split_headers.append(header)

            # the formatting functions will correctly pick out the needed keys
            # from the comprehensive `summary_data` dicts.
            md_string = _format_as_markdown(split_headers, summary_data)
            outputs[f"top_{k}"] = md_string
        return outputs

    # default "wide" mode
    else:
        wide_headers = ["run", "eval_name"]
        for m in milestones_b:
            for k in top_k_to_report:
                wide_headers.append(f"top{k} @ {m}B" if isinstance(m, int | float) else f"top{k} @ best")

        md_string = _format_as_markdown(wide_headers, summary_data)
        return {"wide": (md_string)}
