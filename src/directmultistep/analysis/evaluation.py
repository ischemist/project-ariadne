from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import qualitative_light
from ischemist.style.plotly import Styler

from directmultistep.analysis.utils import (
    EvalSnapshot,
    extract_metric_series,
    load_evaluation_snapshots,
)

MARKER_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up"]
DASH_STYLES = ["solid", "dash", "dot", "dashdot"]

HOVER_TEMPLATE = (
    "<b>%{fullData.name}</b><br>"
    "<b>Display Name</b>: %{customdata[4]}<br>"
    "<b>Eval</b>: %{customdata[5]}<br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Value</b>: %{customdata[1]:.2%}<br>"
    "<b>95% CI</b>: [%{customdata[2]:.2%}, %{customdata[3]:.2%}]<extra></extra>"
)


def plot_evaluation_curves(
    runs: list[dict[str, Any]], plot_config: dict[str, Any], logbook_dir: Path
) -> tuple[go.Figure, list[dict[str, Any]]]:
    """
    generates evaluation plots with confidence intervals.
    returns figure and raw snapshot data for table generation.
    """
    fig = go.Figure()

    metric_type = plot_config.get("metric_type", "top_k")
    # determine what parameters to plot based on type
    params = []
    if metric_type == "top_k":
        params = plot_config.get("top_k_metrics", [1, 10])
    elif metric_type == "solvability":
        # support plotting specific 'n_routes' thresholds if mapped in solvability groups
        # defaults to [1] which maps to overall solvability
        params = [plot_config.get("n_routes_threshold", 1)]

    all_runs_data: list[dict[str, Any]] = []

    for i, run_config in enumerate(runs):
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        eval_names = run_config.get("eval_names", [])

        base_color = qualitative_light[i % len(qualitative_light)]
        run_dir = logbook_dir / run_name

        for eval_idx, eval_name in enumerate(eval_names):
            try:
                snapshots = load_evaluation_snapshots(run_dir, eval_name)

                # cache for summary tables
                if i == 0 or not any(d["name"] == display_name and d["eval_name"] == eval_name for d in all_runs_data):
                    all_runs_data.append({"name": display_name, "eval_name": eval_name, "snapshots": snapshots})

            except (FileNotFoundError, ValueError) as e:
                print(f"  (warning) could not load {run_name}/{eval_name}: {e}")
                continue

            # visual style cycling
            symbol = MARKER_SYMBOLS[eval_idx % len(MARKER_SYMBOLS)]
            dash = DASH_STYLES[eval_idx % len(DASH_STYLES)]

            # use model_name_prefix from first snapshot as trace name base
            model_prefix = snapshots[0].model_name_prefix if snapshots else display_name

            for param in params:
                ts = extract_metric_series(snapshots, metric_type, param)

                if len(ts.tokens) == 0:
                    continue

                # trace name uses model_name_prefix
                if metric_type == "top_k":
                    trace_name = f"{model_prefix} Top-{param}"
                else:
                    trace_name = f"{model_prefix} Solved>={param}"

                # 1. Plot the Confidence Interval Band (transparent, no legend)
                # we do this by plotting upper bound (invisible) then lower bound (filled to next)
                fig.add_trace(
                    go.Scatter(
                        x=ts.tokens,
                        y=ts.ci_upper,
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=trace_name,
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=ts.tokens,
                        y=ts.ci_lower,
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor=base_color.to_rgba_str(0.15),  # 15% opacity
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=trace_name,
                    )
                )

                # 2. Plot the Main Line
                # customdata: [tokens, values, ci_lower, ci_upper, display_name, eval_name]
                n_points = len(ts.tokens)
                custom_data = np.column_stack(
                    [
                        ts.tokens,
                        ts.values,
                        ts.ci_lower,
                        ts.ci_upper,
                        np.full(n_points, display_name, dtype=object),
                        np.full(n_points, eval_name, dtype=object),
                    ]
                )
                fig.add_trace(
                    go.Scatter(
                        x=ts.tokens,
                        y=ts.values,
                        mode="lines+markers",
                        name=trace_name,
                        line=dict(color=base_color.hex_code, width=2, dash=dash),
                        marker=dict(symbol=symbol, size=6),
                        legendgroup=trace_name,
                        customdata=custom_data,
                        hovertemplate=HOVER_TEMPLATE,
                    )
                )

    # Layout config
    x_axis_type = plot_config.get("x_axis_scale", "log")

    if metric_type == "solvability":
        y_title = "Solvability"
    else:
        y_title = "Top-K Accuracy"

    fig.update_layout(
        title_text=plot_config.get("title", "Evaluation Metrics"),
        xaxis_title="Tokens Trained",
        xaxis_type=x_axis_type,
        yaxis_title=y_title,
        yaxis_tickformat=".0%",
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(orientation="h", y=-0.2),
        hovermode="closest",
        height=800,
    )
    Styler(dark_mode=True).apply_style(fig)
    return fig, all_runs_data


def _find_metric_at_milestone(snapshots: list[EvalSnapshot], k: int, milestone_tokens: int | str) -> str:
    """finds metric value near milestone. returns formatted string with CI."""
    ts = extract_metric_series(snapshots, "top_k", k)

    if len(ts.tokens) == 0:
        return "-"

    idx = -1
    if milestone_tokens == "best":
        idx = int(np.argmax(ts.values))
    else:
        target = milestone_tokens * 1_000_000_000
        # find first checkpoint >= target
        candidates = np.where(ts.tokens >= target)[0]
        if len(candidates) > 0:
            idx = candidates[0]

    if idx == -1:
        return "-"

    val = ts.values[idx]
    # optional: include CI in table? probably too messy. just value for now.
    return f"{val:.1%}"


def generate_summary_table(
    runs_data: list[dict[str, Any]],
    milestones_b: list[int | str],
    top_k_to_report: list[int],
    mode: str = "wide",
) -> dict[str, str]:
    """generates markdown summary tables."""

    rows = []
    for run in runs_data:
        base_row = {"run": run["name"], "eval_name": run["eval_name"]}
        snapshots = run["snapshots"]

        for k in top_k_to_report:
            for m in milestones_b:
                col_key = f"top{k}_{m}B" if isinstance(m, (int, float)) else f"top{k}_best"
                base_row[col_key] = _find_metric_at_milestone(snapshots, k, m)
        rows.append(base_row)

    # formatter helper
    def make_md(headers: list[str], keys: list[str]) -> str:
        lines = [f"| {' | '.join(headers)} |", f"|{'|'.join(['---'] * len(headers))}|"]
        for r in rows:
            vals = [r.get(k, "") for k in keys]
            lines.append(f"| {' | '.join(vals)} |")
        return "\n".join(lines)

    outputs = {}
    if mode == "split":
        for k in top_k_to_report:
            headers = ["Run", "Eval"]
            keys = ["run", "eval_name"]
            for m in milestones_b:
                label = f"{m}B" if isinstance(m, (int, float)) else "Best"
                headers.append(f"Top-{k} @ {label}")
                keys.append(f"top{k}_{m}B" if isinstance(m, (int, float)) else f"top{k}_best")
            outputs[f"top_{k}"] = make_md(headers, keys)
    else:
        # wide mode logic... (omitted for brevity, similar structure)
        pass  # implement if you actually use wide mode often

    return outputs
