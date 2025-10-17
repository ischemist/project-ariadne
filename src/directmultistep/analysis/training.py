import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import blue_4, qualitative_dark, qualitative_light
from ischemist.style.plotly import Styler
from plotly.subplots import make_subplots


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
    routes_map: dict[str, list[int]] = defaultdict(list)
    steps_map: dict[str, list[int]] = defaultdict(list)
    tokens_map: dict[str, list[int]] = defaultdict(list)
    flops_map: dict[str, list[int]] = defaultdict(list)

    for log_file in log_files:
        with open(log_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    routes = int(row["routes_processed"])
                    step = int(row["step"])
                    tokens = int(row["tokens_processed"])
                    flops = int(row["flops"])
                    for key, value in row.items():
                        if value:
                            if key == "lr":
                                data["lr"].append(float(value))
                                routes_map["lr"].append(routes)
                                steps_map["lr"].append(step)
                                tokens_map["lr"].append(tokens)
                                flops_map["lr"].append(flops)
                            elif "loss" in key:
                                data[key].append(float(value))
                                routes_map[key].append(routes)
                                steps_map[key].append(step)
                                tokens_map[key].append(tokens)
                                flops_map[key].append(flops)

                except (ValueError, KeyError, TypeError):
                    continue

    # merge the metadata maps back into the main data dict
    for key, val_list in routes_map.items():
        data[f"{key}_routes"] = val_list
    for key, val_list in steps_map.items():
        data[f"{key}_steps"] = val_list
    for key, val_list in tokens_map.items():
        data[f"{key}_tokens"] = val_list
    for key, val_list in flops_map.items():
        data[f"{key}_flops"] = val_list

    return data


# --- constants for styling and configuration ---

COLOR_MAP = {
    "train": qualitative_light,
    "total_val": qualitative_light,
    "semantic_val": qualitative_dark,
}

# default styles can be overridden by the yaml config
DEFAULT_BASE_STYLE = {
    "mode": "lines",
    "width": 1.5,
    "line_style": "solid",
    "opacity": 1.0,
}
DEFAULT_DETAILED_STYLE = {
    "mode": "lines+markers",
    "marker_symbol": "circle",
    "marker_size": 4,  # <-- smaller markers for detail plots
    "width": 1.0,
}

# templates for expanding metric groups from the yaml config
METRIC_GROUP_DEFS = {
    "train": {
        "csv_column": "train_loss",
        "display_name": "Train",
        "style": {"color_group": "train", "opacity": 0.5, "width": 2},
    },
    "total_val": {
        "base_csv": "val_loss_total/target",
        "base_display": "Total",
        "style": {"color_group": "total_val"},
        "base_view_style_override": {
            "mode": "lines+markers",
            "marker_symbol": "star",
        },
    },
    "semantic_val": {
        "base_csv": "val_loss_semantic/target",
        "base_display": "Semantic",
        "style": {"color_group": "semantic_val"},
    },
}

SUFFIX_MAP = {
    "T": {"csv": "", "display": "T", "style": {"line_style": "solid"}},
    "TL": {"csv": "-length", "display": "TL", "style": {"line_style": "dash"}},
    "TS": {"csv": "-sm", "display": "TS", "style": {"line_style": "dot"}},
    "TLS": {"csv": "-length-sm", "display": "TLS", "style": {"line_style": "dashdot"}},
}

HOVER_LOSS = (
    "<b>%{fullData.name}</b><br>"
    # "----------------<br>"
    # "<b>Step</b>: %{customdata[0]:,}<br>"
    # "<b>Routes</b>: %{customdata[1]:,}<br>"
    # "<b>Tokens</b>: %{customdata[2]:,}<br>"
    # "<b>FLOPS</b>: %{customdata[3]:.3e}<br>"
    # "<b>Loss</b>: %{customdata[4]:.4f}<extra></extra>"
    "Loss: %{y:.4f}<br>"
    "Step: %{customdata[0]:,}<br>"
    "Routes: %{customdata[1]:,}<br>"
    "Tokens: %{customdata[2]:,}<br>"
    "FLOPs: %{customdata[3]:.3e}"
    "<extra></extra>"
)

HOVER_LR = (
    "<b>%{fullData.name}</b><br>"
    "----------------<br>"
    "<b>Step</b>: %{customdata[0]:,}<br>"
    "<b>Routes</b>: %{customdata[1]:,}<br>"
    "<b>Tokens</b>: %{customdata[2]:,}<br>"
    "<b>FLOPS</b>: %{customdata[3]:.3e}<br>"
    "<b>LR</b>: %{customdata[4]:.3e}<extra></extra>"
)


def _expand_metric_config(run_config: dict[str, Any], detailed_view: bool) -> list[dict[str, Any]]:
    """expands concise metric groups from yaml into a full list of plottable metrics."""
    expanded_metrics = []
    default_style = DEFAULT_DETAILED_STYLE if detailed_view else DEFAULT_BASE_STYLE

    for group_key, suffixes in run_config.get("metrics", {}).items():
        if not suffixes:
            continue

        group_def = METRIC_GROUP_DEFS.get(group_key)
        if not group_def:
            print(f"  (warning) unknown metric group '{group_key}'. skipping.")
            continue

        # check for and apply the non-detailed view specific style
        style_overrides: dict[str, Any] = {}
        if not detailed_view and "base_view_style_override" in group_def:
            style_overrides = group_def["base_view_style_override"]  # type: ignore

        # handle simple cases like `train: true`
        if "csv_column" in group_def:
            metric = {
                "csv_column": group_def["csv_column"],
                "display_name": group_def["display_name"],
                "style": default_style | group_def.get("style", {}) | style_overrides,  # type:ignore
            }
            expanded_metrics.append(metric)
            continue

        # handle complex cases with suffixes like `total_val: ["T", "TL"]`
        for suffix_key in suffixes:
            suffix_def = SUFFIX_MAP.get(suffix_key)
            if not suffix_def:
                print(f"  (warning) unknown suffix '{suffix_key}' in group '{group_key}'. skipping.")
                continue

            metric = {
                "csv_column": f"{group_def['base_csv']}{suffix_def['csv']}",
                "display_name": f"{group_def['base_display']} - {suffix_def['display']}",
                "style": default_style | group_def.get("style", {}) | suffix_def.get("style", {}) | style_overrides,  # type: ignore
            }
            expanded_metrics.append(metric)

    return expanded_metrics


def plot_loss_curves(plot_config: dict[str, Any], logbook_dir: Path) -> go.Figure:
    """generates loss curve plots from a configuration dictionary."""
    fig = make_subplots(rows=2, cols=1, subplot_titles=("Loss", "Learning Rate"), vertical_spacing=0.15)
    is_detailed_plot = plot_config.get("style", "") == "detailed"

    # --- x-axis configuration ---
    x_axis_metric = plot_config.get("x_axis_metric", "flops")
    x_axis_map = {
        "routes": ("routes", "Routes Processed"),
        "tokens": ("tokens", "Tokens Processed"),
        "flops": ("flops", "FLOPs"),
    }
    if x_axis_metric not in x_axis_map:
        print(f"  (warning) invalid x_axis_metric '{x_axis_metric}'. defaulting to 'flops'.")
        x_axis_metric = "flops"
    data_key_suffix, x_axis_title = x_axis_map[x_axis_metric]

    for i, run_config in enumerate(plot_config["runs"]):
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        metrics_dir = logbook_dir / run_name / "training" / "metrics"
        try:
            run_data = _load_run_data(metrics_dir)
        except FileNotFoundError as e:
            print(f"  (warning) could not load data for run '{run_name}': {e}")
            continue

        # expand the concise metric config into a full list of traces to plot
        metrics_to_plot = _expand_metric_config(run_config, is_detailed_plot)

        # plot loss metrics
        for metric_config in metrics_to_plot:
            csv_column = metric_config["csv_column"]
            if csv_column not in run_data:
                print(f"  (warning) metric '{csv_column}' not found for run '{run_name}'. skipping.")
                continue

            x_data_key = f"{csv_column}_{data_key_suffix}"
            if x_data_key not in run_data:
                print(f"  (warning) x-axis data '{x_data_key}' not found for run '{run_name}'. skipping.")
                continue

            # 1. arrange
            style = metric_config.get("style", {})
            color_group = style.get("color_group", "train")
            palette = COLOR_MAP.get(color_group, qualitative_light)
            color = palette[i % len(palette)]
            line_color = color.to_rgba_str(style["opacity"]) if "opacity" in style else color.hex_code
            custom_data = np.stack(
                [
                    run_data[f"{csv_column}_steps"],
                    run_data[f"{csv_column}_routes"],
                    run_data[f"{csv_column}_tokens"],
                    run_data[f"{csv_column}_flops"],
                    run_data[csv_column],  # the loss value
                ],
                axis=-1,
            )

            # 2. act
            fig.add_trace(
                go.Scatter(
                    x=run_data[x_data_key],
                    y=run_data[csv_column],
                    mode=style.get("mode"),
                    name=f"{display_name} - {metric_config['display_name']}",
                    line=dict(
                        color=line_color,
                        width=style.get("width"),
                        dash=style.get("line_style"),
                    ),
                    marker=dict(symbol=style.get("marker_symbol"), size=style.get("marker_size", 8)),
                    legendgroup=display_name,
                    customdata=custom_data,
                    hovertemplate=HOVER_LOSS,
                ),
                row=1,
                col=1,
            )

        # plot learning rate
        if "lr" in run_data:
            lr_x_data_key = f"lr_{data_key_suffix}"
            lr_color = COLOR_MAP["train"][i % len(COLOR_MAP["train"])]
            lr_custom_data = np.stack(
                [
                    run_data["lr_steps"],
                    run_data["lr_routes"],
                    run_data["lr_tokens"],
                    run_data["lr_flops"],
                    run_data["lr"],
                ],
                axis=-1,
            )
            fig.add_trace(
                go.Scatter(
                    x=run_data[lr_x_data_key],
                    y=run_data["lr"],
                    mode="lines",
                    name=f"{display_name} - LR",
                    line=dict(color=lr_color.hex_code),
                    legendgroup=display_name,
                    showlegend=False,
                    customdata=lr_custom_data,
                    hovertemplate=HOVER_LR,
                ),
                row=2,
                col=1,
            )

    # 3. assert (well, style)
    x_axis_type = plot_config.get("x_axis_scale", "log")
    if x_axis_type not in ["linear", "log"]:
        print(f"  (warning) invalid x_axis_scale '{x_axis_type}'. defaulting to 'log'.")
        x_axis_type = "log"

    y_axis_type_loss = plot_config.get("y_scale_loss", "log")
    if y_axis_type_loss not in ["linear", "log"]:
        print(f"  (warning) invalid y_scale_loss '{y_axis_type_loss}'. defaulting to 'log'.")
        y_axis_type_loss = "log"

    fig.update_layout(
        title_text=plot_config.get("title", "Loss Curves"),
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
        hovermode="x unified",
    )
    # the y-axis for loss is now configurable
    fig.update_yaxes(
        title_text=f"Loss ({y_axis_type_loss} scale)",
        type=y_axis_type_loss,
        row=1,
        col=1,
        autorange=True,
    )
    # lr y-axis remains linear
    fig.update_yaxes(title_text="Learning Rate", row=2, col=1, autorange=True)

    # the x-axis for both plots is configurable
    fig.update_xaxes(title_text=x_axis_title, type=x_axis_type, row=1, col=1, autorange=True)
    fig.update_xaxes(title_text=x_axis_title, type=x_axis_type, row=2, col=1, autorange=True)

    Styler(dark_mode=True).apply_style(fig)

    return fig
