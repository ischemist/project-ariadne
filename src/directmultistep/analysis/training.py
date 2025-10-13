import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import blue_4, qualitative_dark, qualitative_light
from ischemist.style.plotly import Styler


def plot_lr_finder(csv_path: Path) -> go.Figure:
    """
    reads lr finder results and generates a plotly figure.
    finds the point of steepest loss descent on a log-log scale.
    """
    # 1. arrange: load and clean data using the standard library
    if not csv_path.exists():
        raise FileNotFoundError(f"lr finder results not found at: {csv_path}")

    lrs: list[float] = []
    losses: list[float] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                lr = float(row["lr"])
                loss = float(row["smoothed_loss"])
                if math.isfinite(lr) and math.isfinite(loss):
                    lrs.append(lr)
                    losses.append(loss)
            except (ValueError, KeyError):
                # ignore malformed rows
                continue

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=lrs,
            y=losses,  # plot the original smoothed data, not the savgol-filtered data
            mode="lines",
            name="loss",
            line=dict(color=blue_4[1].hex_code),
        )
    )

    fig.update_layout(
        xaxis_title="learning rate (log scale)",
        yaxis_title="smoothed loss (log scale)",
        xaxis_type="log",
        yaxis_type="log",
        margin=dict(l=50, r=50, t=50, b=50),
    )
    Styler(dark_mode=True).apply_style(fig)

    return fig


def _load_run_data(metrics_dir: Path) -> dict[str, list[Any]]:
    """loads all csv data for a run into a dictionary."""
    log_files = sorted(list(metrics_dir.glob("iter_*.csv")))
    if not log_files:
        raise FileNotFoundError(f"no log files ('iter_*.csv') found in: {metrics_dir}")

    data: dict[str, list[Any]] = defaultdict(list)
    # create dedicated x-axis and metadata for each potential y-axis
    routes_processed_map: dict[str, list[int]] = defaultdict(list)
    steps_map: dict[str, list[int]] = defaultdict(list)

    for log_file in log_files:
        with open(log_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    routes = int(row["routes_processed"])
                    step = int(row["step"])
                    for key, value in row.items():
                        if value:
                            if key == "lr":
                                data["lr"].append(float(value))
                                routes_processed_map["lr"].append(routes)
                                steps_map["lr"].append(step)
                            elif "loss" in key:
                                data[key].append(float(value))
                                routes_processed_map[key].append(routes)
                                steps_map[key].append(step)

                except (ValueError, KeyError, TypeError):
                    continue

    # merge the routes and steps maps back into the main data dict
    for key, routes_list in routes_processed_map.items():
        data[f"{key}_routes"] = routes_list
    for key, steps_list in steps_map.items():
        data[f"{key}_steps"] = steps_list

    return data


def plot_loss_curves(plot_config: dict[str, Any], logbook_dir: Path) -> go.Figure:
    """
    generates loss curve plots from a configuration dictionary.
    """
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, subplot_titles=("Loss", "Learning Rate"), vertical_spacing=0.15)
    color_map = {
        "train": qualitative_light,
        "total_val": qualitative_light,
        "semantic_val": qualitative_dark,
    }

    for i, run_config in enumerate(plot_config["runs"]):
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        metrics_dir = logbook_dir / run_name / "metrics"
        run_data = _load_run_data(metrics_dir)

        # plot loss metrics
        for metric_config in run_config.get("metrics", []):
            csv_column = metric_config["csv_column"]
            if csv_column not in run_data:
                print(f"  (warning) metric '{csv_column}' not found for run '{run_name}'. skipping.")
                continue

            # arrange custom data for hover
            custom_data = np.stack(
                [
                    run_data[f"{csv_column}_steps"],
                    run_data[f"{csv_column}_routes"],
                    run_data[csv_column],
                ],
                axis=-1,
            )
            hovertemplate = (
                "<b>%{fullData.name}</b><br>"
                "----------------<br>"
                "<b>Step</b>: %{customdata[0]:,}<br>"
                "<b>Routes</b>: %{customdata[1]:,}<br>"
                "<b>Loss</b>: %{customdata[2]:.4f}<extra></extra>"
            )

            style = metric_config.get("style", {})
            color_group = style.get("color_group", "train")
            palette = color_map.get(color_group, qualitative_light)
            color = palette[i % len(palette)]
            line_color = color.to_rgba_str(style["opacity"]) if "opacity" in style else color.hex_code

            fig.add_trace(
                go.Scatter(
                    x=run_data[f"{csv_column}_routes"],
                    y=run_data[csv_column],
                    mode=style.get("mode", "lines"),
                    name=f"{display_name} - {metric_config['display_name']}",
                    line=dict(
                        color=line_color,
                        width=style.get("width", 1.5),
                        dash=style.get("line_style", "solid"),
                    ),
                    marker=dict(symbol=style.get("marker_symbol", "circle"), size=8),
                    legendgroup=display_name,
                    customdata=custom_data,  # <-- new
                    hovertemplate=hovertemplate,  # <-- new
                ),
                row=1,
                col=1,
            )

        # plot learning rate
        if "lr" in run_data:
            lr_color = color_map["train"][i % len(color_map["train"])]
            lr_custom_data = np.stack([run_data["lr_steps"], run_data["lr_routes"], run_data["lr"]], axis=-1)
            lr_hovertemplate = (
                "<b>%{fullData.name}</b><br>"
                "----------------<br>"
                "<b>Step</b>: %{customdata[0]:,}<br>"
                "<b>Routes</b>: %{customdata[1]:,}<br>"
                "<b>LR</b>: %{customdata[2]:.3e}<extra></extra>"
            )

            fig.add_trace(
                go.Scatter(
                    x=run_data["lr_routes"],
                    y=run_data["lr"],
                    mode="lines",
                    name=f"{display_name} - LR",
                    line=dict(color=lr_color.hex_code),
                    legendgroup=display_name,
                    showlegend=False,
                    customdata=lr_custom_data,  # <-- new
                    hovertemplate=lr_hovertemplate,  # <-- new
                ),
                row=2,
                col=1,
            )

    # final styling
    fig.update_layout(
        title_text=plot_config.get("title", "Loss Curves"),
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        hovermode="x unified",  # <-- makes hover experience nicer
    )
    fig.update_yaxes(title_text="Loss (log scale)", type="log", row=1, col=1, autorange=True)
    fig.update_yaxes(title_text="Learning Rate", row=2, col=1, autorange=True)
    fig.update_xaxes(title_text="Routes Processed", type="log", row=1, col=1, autorange=True)
    fig.update_xaxes(title_text="Routes Processed", type="log", row=2, col=1, autorange=True)

    Styler(dark_mode=True).apply_style(fig)

    return fig
