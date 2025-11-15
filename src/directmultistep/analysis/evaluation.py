from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import qualitative_light
from ischemist.style.plotly import Styler

from directmultistep.analysis.utils import (
    EvalResult,
    extract_avg_routes_per_target,
    extract_metric_arrays,
    extract_targets_with_n_routes,
    load_evaluation_data,
)

HOVER_TEMPLATE_ACCURACY = (
    "<b>%{fullData.name}</b><br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Accuracy</b>: %{customdata[1]:.2%}<extra></extra>"
)

HOVER_TEMPLATE_AVG_ROUTES = (
    "<b>%{fullData.name}</b><br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Avg Routes</b>: %{customdata[1]:.2f}<extra></extra>"
)

HOVER_TEMPLATE_TARGETS_SOLVED = (
    "<b>%{fullData.name}</b><br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Targets</b>: %{customdata[1]:.0f}<extra></extra>"
)

MARKER_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down", "star"]
DASH_STYLES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def plot_evaluation_curves(
    runs: list[dict[str, Any]], plot_config: dict[str, Any], logbook_dir: Path
) -> tuple[go.Figure, list[dict[str, Any]]]:
    """generates evaluation plots from a configuration dictionary.

    supports multiple metric types:
    - top_k_metrics: plots top-k accuracy curves
    - avg_routes_per_target: plots average routes per target
    - targets_with_n_routes: plots number of targets with at least n routes

    returns:
        a tuple containing the plotly Figure object and the evaluation data
        for all runs (as list[EvalResult]), which can be used for subsequent
        analysis like generating summary tables.
    """
    fig = go.Figure()

    # determine metric type from config
    metric_type = plot_config.get("metric_type", "top_k")
    top_k_to_plot = plot_config.get("top_k_metrics", [1, 10])
    n_routes_threshold = plot_config.get("n_routes_threshold", 1)

    all_runs_data: list[dict[str, Any]] = []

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
                eval_results = load_evaluation_data(run_dir, eval_name)
                # store eval results for summarization (only once per eval)
                if i == 0 or not any(d["name"] == display_name and d["eval_name"] == eval_name for d in all_runs_data):
                    all_runs_data.append(
                        {
                            "name": display_name,
                            "eval_name": eval_name,
                            "results": eval_results,
                        }
                    )
            except (FileNotFoundError, ValueError) as e:
                print(f"  (warning) could not load data for run '{run_name}' with eval_name '{eval_name}': {e}")
                continue

            marker_symbol = MARKER_SYMBOLS[eval_idx % len(MARKER_SYMBOLS)]
            dash_style = DASH_STYLES[eval_idx % len(DASH_STYLES)]

            # plot based on metric type
            if metric_type == "avg_routes":
                tokens, avg_routes = extract_avg_routes_per_target(eval_results)

                if len(tokens) == 0:
                    print(f"  (info) avg_routes_per_target not found for {run_name}/{eval_name}. skipping.")
                    continue

                custom_data = np.stack([tokens, avg_routes], axis=-1)

                fig.add_trace(
                    go.Scatter(
                        x=tokens,
                        y=avg_routes,
                        mode="lines+markers",
                        name=f"{display_name} - {eval_name}",
                        line=dict(color=base_color.hex_code, width=2, dash=dash_style),
                        marker=dict(symbol=marker_symbol, size=5),
                        legendgroup=display_name,
                        customdata=custom_data,
                        hovertemplate=HOVER_TEMPLATE_AVG_ROUTES,
                    )
                )

            elif metric_type == "targets_solved":
                tokens, count = extract_targets_with_n_routes(eval_results, n_routes_threshold)

                if len(tokens) == 0:
                    print(
                        f"  (info) targets_with_{n_routes_threshold}_routes not found for {run_name}/{eval_name}. skipping."
                    )
                    continue

                custom_data = np.stack([tokens, count], axis=-1)

                fig.add_trace(
                    go.Scatter(
                        x=tokens,
                        y=count,
                        mode="lines+markers",
                        name=f"{display_name} - {eval_name}",
                        line=dict(color=base_color.hex_code, width=2, dash=dash_style),
                        marker=dict(symbol=marker_symbol, size=5),
                        legendgroup=display_name,
                        customdata=custom_data,
                        hovertemplate=HOVER_TEMPLATE_TARGETS_SOLVED,
                    )
                )

            else:  # default to top_k
                for k in top_k_to_plot:
                    tokens, accuracies = extract_metric_arrays(eval_results, k)

                    if len(tokens) == 0:
                        print(f"  (info) top_{k} metric not found for {run_name}/{eval_name}. skipping plot trace.")
                        continue

                    custom_data = np.stack([tokens, accuracies], axis=-1)

                    fig.add_trace(
                        go.Scatter(
                            x=tokens,
                            y=accuracies,
                            mode="lines+markers",
                            name=f"{display_name} - {eval_name} - Top {k}",
                            line=dict(color=base_color.hex_code, width=2, dash=dash_style),
                            marker=dict(symbol=marker_symbol, size=5),
                            legendgroup=display_name,
                            customdata=custom_data,
                            hovertemplate=HOVER_TEMPLATE_ACCURACY,
                        )
                    )

    # configure axes based on metric type
    x_axis_type = plot_config.get("x_axis_scale", "log")
    if x_axis_type not in ["linear", "log"]:
        x_axis_type = "log"

    if metric_type == "avg_routes":
        yaxis_config = dict(title="Avg Routes per Target")
    elif metric_type == "targets_solved":
        yaxis_config = dict(title=f"Targets with ≥{n_routes_threshold} Route(s)")
    else:
        yaxis_config = dict(title="Top-k Accuracy", tickformat=".0%")

    fig.update_layout(
        title_text=plot_config.get("title", "Evaluation Metrics"),
        xaxis_title="Tokens Trained",
        xaxis_type=x_axis_type,
        yaxis=yaxis_config,
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(orientation="h", y=-0.21),
        hovermode="closest",
        height=1000,
    )

    Styler(dark_mode=True).apply_style(fig)
    return fig, all_runs_data


def _find_metric_at_milestone(results: list[EvalResult], k: int, milestone_tokens: int | str) -> float | str:
    """finds the metric value at or after a milestone token count."""
    tokens, accuracies = extract_metric_arrays(results, k)

    if len(tokens) == 0:
        return "N/A"

    if milestone_tokens == "best":
        return float(np.max(accuracies))

    milestone_count = milestone_tokens * 1_000_000_000
    idx = np.searchsorted(tokens, milestone_count)

    if idx >= len(tokens):
        return "N/A"

    return float(accuracies[idx])


def _calculate_milestone_performance(
    run_data: dict[str, Any], milestones_b: list[int | str], top_k_to_report: list[int]
) -> dict[str, Any]:
    """calculates performance for a single run against a set of milestones.

    for a given milestone (e.g., 5b tokens), this function finds the first
    evaluation checkpoint at or after that point and reports its value. this avoids
    interpolation and reports what was actually measured near the milestone.
    """
    result_row = {"run": run_data["name"], "eval_name": run_data["eval_name"]}
    results = run_data["results"]

    for m in milestones_b:
        for k in top_k_to_report:
            header_key = f"top{k} @ {m}B" if isinstance(m, int | float) else f"top{k} @ best"
            result_row[header_key] = _find_metric_at_milestone(results, k, m)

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
        return {"wide": md_string}
