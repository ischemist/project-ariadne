from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import qualitative_light
from ischemist.style.plotly import Styler

from icariadne.analysis.utils import (
    EvalSnapshot,
    extract_metric_series,
    load_evaluation_snapshots,
)
from icariadne.exceptions import FileFormatError, FileIOError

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


def _format_eval_label(eval_name: str) -> str:
    """return the compact eval part worth showing in legends."""
    prompt_marker = "-prompt="
    if prompt_marker in eval_name:
        return f"p={eval_name.rsplit(prompt_marker, maxsplit=1)[1]}"

    return eval_name


def _eval_family_name(eval_name: str) -> str:
    """remove prompt-only suffixes so prompt variants share a color."""
    return eval_name.rsplit("-prompt=", maxsplit=1)[0]


def load_all_evaluation_data(runs: list[dict[str, Any]], logbook_dir: Path) -> list[dict[str, Any]]:
    """
    Load all evaluation snapshots for all runs upfront.

    Iterates over each run configuration and loads evaluation data for all
    specified eval_names. This decouples data loading from plotting, ensuring
    data is loaded once and reused for both plotting and summary generation.

    Args:
        runs: list of run configurations, each with 'name', optional 'display_name',
              and 'eval_names' list
        logbook_dir: base directory containing run logbooks

    Returns:
        list of dicts with keys: 'name' (display name), 'eval_name', 'snapshots'
    """
    all_runs_data: list[dict[str, Any]] = []

    for run_config in runs:
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        run_dir = logbook_dir / run_name

        for eval_name in run_config.get("eval_names", []):
            try:
                beam = int(run_config.get("beam", 50))
                snapshots = load_evaluation_snapshots(run_dir, eval_name, beam)
                all_runs_data.append(
                    {
                        "name": display_name,
                        "eval_name": eval_name,
                        "beam_size": beam,
                        "snapshots": snapshots,
                    }
                )
            except (FileIOError, FileFormatError) as e:
                print(f"  (warning) could not load {run_name}/{eval_name}: {e}")

    return all_runs_data


def plot_evaluation_curves(runs_data: list[dict[str, Any]], plot_config: dict[str, Any]) -> go.Figure:
    """
    Generate evaluation plots with confidence intervals from pre-loaded data.

    Args:
        runs_data: list of dicts with keys 'name', 'eval_name', 'snapshots'
                   (as returned by load_all_evaluation_data)
        plot_config: plot configuration dict with metric_type, top_k_metrics, etc.

    Returns:
        plotly Figure with the evaluation curves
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

    # group runs by model and eval family so prompt variants share color.
    color_keys: list[tuple[str, str]] = []
    for run in runs_data:
        key = (run["name"], _eval_family_name(run["eval_name"]))
        if key not in color_keys:
            color_keys.append(key)

    for run in runs_data:
        display_name = run["name"]
        eval_name = run["eval_name"]
        eval_label = _format_eval_label(eval_name)
        eval_family = _eval_family_name(eval_name)
        beam_size = run["beam_size"]
        snapshots = run["snapshots"]

        # assign color based on model + eval family order
        color_idx = color_keys.index((display_name, eval_family))
        base_color = qualitative_light[color_idx % len(qualitative_light)]

        # assign style based on prompt variant within the same model + eval family
        evals_for_name = [
            r["eval_name"]
            for r in runs_data
            if r["name"] == display_name and _eval_family_name(r["eval_name"]) == eval_family
        ]
        eval_idx = evals_for_name.index(eval_name)
        symbol = MARKER_SYMBOLS[eval_idx % len(MARKER_SYMBOLS)]
        dash = DASH_STYLES[eval_idx % len(DASH_STYLES)]

        # use model_name_prefix from first snapshot as trace name base
        model_prefix = snapshots[0].model_name_prefix if snapshots else display_name

        for param in params:
            ts = extract_metric_series(snapshots, metric_type, param)

            if len(ts.tokens) == 0:
                continue

            metric_label = ""
            if metric_type == "top_k" and len(params) > 1:
                metric_label = f" Top-{param}"
            elif metric_type == "solvability":
                metric_label = f" Solved>={param}"

            # trace name uses model_name_prefix, compact eval label, and beam size
            if metric_type == "top_k":
                trace_name = f"{model_prefix} {eval_label}{metric_label} b={beam_size}"
            else:
                trace_name = f"{model_prefix} {eval_label}{metric_label} b={beam_size}"
            legend_group = f"{model_prefix}|{eval_family}|{metric_type}|{param}|b={beam_size}"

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
                    legendgroup=legend_group,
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
                    legendgroup=legend_group,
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
                    legendgroup=legend_group,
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
    return fig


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
) -> dict[str, str]:
    """
    Generate markdown summary tables for evaluation metrics.

    Creates one table per top-k value, showing metrics at specified token milestones.

    Args:
        runs_data: list of dicts with keys 'name', 'eval_name', 'snapshots'
        milestones_b: token counts in billions (e.g., [0.5, 1, 2]) or "best"
        top_k_to_report: which k values to include (e.g., [1, 10])

    Returns:
        dict mapping table names (e.g., "top_1") to markdown table strings
    """
    rows = []
    for run in runs_data:
        base_row = {"run": run["name"], "eval_name": run["eval_name"]}
        snapshots = run["snapshots"]

        for k in top_k_to_report:
            for m in milestones_b:
                col_key = f"top{k}_{m}B" if isinstance(m, (int, float)) else f"top{k}_best"
                base_row[col_key] = _find_metric_at_milestone(snapshots, k, m)
        rows.append(base_row)

    def make_md(headers: list[str], keys: list[str]) -> str:
        lines = [f"| {' | '.join(headers)} |", f"|{'|'.join(['---'] * len(headers))}|"]
        for r in rows:
            vals = [r.get(k, "") for k in keys]
            lines.append(f"| {' | '.join(vals)} |")
        return "\n".join(lines)

    outputs = {}
    for k in top_k_to_report:
        headers = ["Run", "Eval"]
        keys = ["run", "eval_name"]
        for m in milestones_b:
            label = f"{m}B" if isinstance(m, (int, float)) else "Best"
            headers.append(f"Top-{k} @ {label}")
            keys.append(f"top{k}_{m}B" if isinstance(m, (int, float)) else f"top{k}_best")
        outputs[f"top_{k}"] = make_md(headers, keys)

    return outputs
