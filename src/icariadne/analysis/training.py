import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import blue_4, qualitative_dark, qualitative_light
from ischemist.style.plotly import Styler
from plotly.subplots import make_subplots

from icariadne.analysis.utils import compute_ema, compute_sma, load_rl_metrics, load_training_metrics
from icariadne.exceptions import FileIOError


def plot_lr_finder(csv_path: Path) -> go.Figure:
    """
    reads lr finder results and generates a plotly figure.
    finds the point of steepest loss descent on a log-log scale.
    """
    # 1. arrange: load and clean data using the standard library
    if not csv_path.exists():
        raise FileIOError(
            f"lr finder results not found at: {csv_path}",
            code="io.lr_finder_results_not_found",
            context={"path": str(csv_path)},
        )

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


# --- constants for styling and configuration ---

COLOR_MAP = {
    "train": qualitative_light,
    "total_val": qualitative_light,
    "semantic_val": qualitative_dark,
    "total_test": qualitative_dark,
    "semantic_test": qualitative_dark,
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
    "train-aux": {
        "csv_column": "train_aux_loss",
        "display_name": "Train Aux",
        "style": {"color_group": "total_val", "opacity": 0.5, "width": 2},
    },
    "total_val": {
        "base_csv": "val_loss_total/query",
        "base_display": "Total",
        "style": {"color_group": "total_val"},
        "base_view_style_override": {
            "mode": "lines+markers",
            "marker_symbol": "star",
        },
    },
    "semantic_val": {
        "base_csv": "val_loss_semantic/query",
        "base_display": "Semantic",
        "style": {"color_group": "semantic_val"},
    },
    "total_test": {
        "base_csv": "test_loss_total/query",
        "base_display": "Test Total",
        "style": {"color_group": "total_test"},
    },
    "semantic_test": {
        "base_csv": "test_loss_semantic/query",
        "base_display": "Test Semantic",
        "style": {"color_group": "semantic_test"},
    },
}

SUFFIX_MAP = {
    "T": {"csv": "", "display": "T", "style": {"line_style": "solid"}},
    "TL": {"csv": "-depth", "display": "TL", "style": {"line_style": "dash"}},
    "TS": {"csv": "-leaves-deepest", "display": "TS", "style": {"line_style": "dot"}},
    "TLS": {"csv": "-depth-leaves-deepest", "display": "TLS", "style": {"line_style": "dashdot"}},
}

HOVER_LOSS = (
    "<b>%{fullData.name}</b><br>"
    "<b>Step</b>: %{customdata[0]:,}<br>"
    "<b>Routes</b>: %{customdata[1]:,}<br>"
    "<b>Tokens</b>: %{customdata[2]:,}<br>"
    "<b>FLOPS</b>: %{customdata[3]:.3e}<br>"
    "<b>Loss</b>: %{customdata[4]:.4f}<extra></extra>"
)

HOVER_LR = (
    "<b>%{fullData.name}</b><br>"
    "<b>Step</b>: %{customdata[0]:,}<br>"
    "<b>Routes</b>: %{customdata[1]:,}<br>"
    "<b>Tokens</b>: %{customdata[2]:,}<br>"
    "<b>FLOPS</b>: %{customdata[3]:.3e}<br>"
    "<b>LR</b>: %{customdata[4]:.3e}"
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
            run_data = load_training_metrics(metrics_dir)
        except FileIOError as e:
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
            is_train = "train" in csv_column.lower()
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
                    customdata=custom_data,
                    hovertemplate=HOVER_LOSS if not is_train else None,
                    hoverinfo="skip" if is_train else "all",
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

    y_axis_type_loss = plot_config.get("y_axis_scale", "log")
    if y_axis_type_loss not in ["linear", "log"]:
        print(f"  (warning) invalid y_axis_scale '{y_axis_type_loss}'. defaulting to 'log'.")
        y_axis_type_loss = "log"

    fig.update_layout(
        title_text=plot_config.get("title", "Loss Curves"),
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(orientation="v"),
        hovermode="closest",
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


HOVER_RL = (
    "<b>%{fullData.name}</b><br><b>Step</b>: %{customdata[0]:,}<br><b>Value</b>: %{customdata[1]:.4f}<extra></extra>"
)


def plot_rl_metrics(plot_config: dict[str, Any], logbook_dir: Path) -> go.Figure:
    """generates rl metrics plots from a configuration dictionary."""
    fig = make_subplots(
        rows=4,
        cols=1,
        subplot_titles=("KL Divergence", "Reward", "Loss Components", "Learning Rate"),
        vertical_spacing=0.10,
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
    )

    for i, run_config in enumerate(plot_config["runs"]):
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        grpo_metrics_dir = logbook_dir / run_name / "training" / "metrics"

        try:
            run_data = load_rl_metrics(grpo_metrics_dir)
        except FileIOError as e:
            print(f"  (warning) could not load data for run '{run_name}': {e}")
            continue

        # color for this run
        palette = qualitative_light
        color = palette[i % len(palette)]

        # --- subplot 1: kl divergence ---
        kl_metric = "kl/mean_kl_per_token"
        if kl_metric in run_data:
            # get smoothing config (default to no smoothing if not specified)
            kl_smoothing_config = plot_config.get("kl_smoothing", {})
            kl_smoothing_enabled = kl_smoothing_config.get("enabled", False)

            if kl_smoothing_enabled:
                hide_raw = kl_smoothing_config.get("hide_raw", True)

                # plot raw KL with lower opacity (only if not hiding)
                if not hide_raw:
                    custom_data_raw = np.stack(
                        [
                            run_data[f"{kl_metric}_steps"],
                            run_data[kl_metric],
                        ],
                        axis=-1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{kl_metric}_steps"],
                            y=run_data[kl_metric],
                            mode="lines",
                            name=f"{display_name} - KL (raw)",
                            line=dict(color=color.to_rgba_str(0.2), width=1),
                            customdata=custom_data_raw,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_kl",
                            showlegend=True,
                        ),
                        row=1,
                        col=1,
                    )

                # plot smoothed KL
                smoothing_type = kl_smoothing_config.get("type", "ema")
                windows = kl_smoothing_config.get("windows", [50])

                for window_idx, window in enumerate(windows):
                    # compute smoothed values
                    if smoothing_type == "ema":
                        smoothed_values = compute_ema(run_data[kl_metric], window)
                        smooth_label = f"EMA-{window}"
                    elif smoothing_type == "sma":
                        smoothed_values = compute_sma(run_data[kl_metric], window)
                        smooth_label = f"SMA-{window}"
                    else:
                        print(f"  (warning) unknown smoothing type '{smoothing_type}'. skipping.")
                        continue

                    custom_data_smooth = np.stack(
                        [
                            run_data[f"{kl_metric}_steps"],
                            smoothed_values,
                        ],
                        axis=-1,
                    )

                    # use different line styles for multiple windows
                    line_styles = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
                    line_style = line_styles[window_idx % len(line_styles)]
                    line_width = 2.5 if window_idx == 0 else 2.0

                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{kl_metric}_steps"],
                            y=smoothed_values,
                            mode="lines",
                            name=f"{display_name} - KL ({smooth_label})",
                            line=dict(color=color.hex_code, width=line_width, dash=line_style),
                            customdata=custom_data_smooth,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_kl",
                            showlegend=True,
                        ),
                        row=1,
                        col=1,
                    )
            else:
                # plot raw KL without smoothing (original behavior)
                custom_data = np.stack(
                    [
                        run_data[f"{kl_metric}_steps"],
                        run_data[kl_metric],
                    ],
                    axis=-1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=run_data[f"{kl_metric}_steps"],
                        y=run_data[kl_metric],
                        mode="lines",
                        name=f"{display_name} - KL",
                        line=dict(color=color.hex_code, width=2),
                        customdata=custom_data,
                        hovertemplate=HOVER_RL,
                        legendgroup=f"run_{i}_kl",
                    ),
                    row=1,
                    col=1,
                )

        # --- subplot 2: reward ---
        reward_metric = "reward/mean"
        if reward_metric in run_data:
            # get smoothing config (default to no smoothing if not specified)
            smoothing_config = plot_config.get("reward_smoothing", {})
            smoothing_enabled = smoothing_config.get("enabled", False)

            if smoothing_enabled:
                hide_raw = smoothing_config.get("hide_raw", True)

                # plot raw reward with lower opacity (only if not hiding)
                if not hide_raw:
                    custom_data_raw = np.stack(
                        [
                            run_data[f"{reward_metric}_steps"],
                            run_data[reward_metric],
                        ],
                        axis=-1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{reward_metric}_steps"],
                            y=run_data[reward_metric],
                            mode="lines",
                            name=f"{display_name} - Reward (raw)",
                            line=dict(color=color.to_rgba_str(0.2), width=1),
                            customdata=custom_data_raw,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_reward",
                            showlegend=True,
                        ),
                        row=2,
                        col=1,
                    )

                # plot smoothed reward(s)
                smoothing_type = smoothing_config.get("type", "ema")
                windows = smoothing_config.get("windows", [50])

                for window_idx, window in enumerate(windows):
                    # compute smoothed values
                    if smoothing_type == "ema":
                        smoothed_values = compute_ema(run_data[reward_metric], window)
                        smooth_label = f"EMA-{window}"
                    elif smoothing_type == "sma":
                        smoothed_values = compute_sma(run_data[reward_metric], window)
                        smooth_label = f"SMA-{window}"
                    else:
                        print(f"  (warning) unknown smoothing type '{smoothing_type}'. skipping.")
                        continue

                    custom_data_smooth = np.stack(
                        [
                            run_data[f"{reward_metric}_steps"],
                            smoothed_values,
                        ],
                        axis=-1,
                    )

                    # use different line styles for multiple windows
                    line_styles = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
                    line_style = line_styles[window_idx % len(line_styles)]
                    line_width = 2.5 if window_idx == 0 else 2.0

                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{reward_metric}_steps"],
                            y=smoothed_values,
                            mode="lines",
                            name=f"{display_name} - Reward ({smooth_label})",
                            line=dict(color=color.hex_code, width=line_width, dash=line_style),
                            customdata=custom_data_smooth,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_reward",
                            showlegend=True,
                        ),
                        row=2,
                        col=1,
                    )
            else:
                # plot raw reward without smoothing (original behavior)
                custom_data = np.stack(
                    [
                        run_data[f"{reward_metric}_steps"],
                        run_data[reward_metric],
                    ],
                    axis=-1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=run_data[f"{reward_metric}_steps"],
                        y=run_data[reward_metric],
                        mode="lines",
                        name=f"{display_name} - Reward",
                        line=dict(color=color.hex_code, width=2),
                        customdata=custom_data,
                        hovertemplate=HOVER_RL,
                        legendgroup=f"run_{i}_reward",
                    ),
                    row=2,
                    col=1,
                )

        # --- subplot 3: loss components (dual y-axis) ---
        ppo_metric = "loss/ppo_objective"
        kl_penalty_metric = "loss/kl_penalty"

        # use different color shades for the two loss components
        color_dark = qualitative_dark[i % len(qualitative_dark)]

        # get smoothing config for loss components
        loss_smoothing_config = plot_config.get("loss_smoothing", {})
        loss_smoothing_enabled = loss_smoothing_config.get("enabled", False)

        if ppo_metric in run_data:
            if loss_smoothing_enabled:
                hide_raw = loss_smoothing_config.get("hide_raw", True)

                # plot raw PPO with lower opacity (only if not hiding)
                if not hide_raw:
                    custom_data_raw = np.stack(
                        [
                            run_data[f"{ppo_metric}_steps"],
                            run_data[ppo_metric],
                        ],
                        axis=-1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{ppo_metric}_steps"],
                            y=run_data[ppo_metric],
                            mode="lines",
                            name=f"{display_name} - PPO (raw)",
                            line=dict(color=color.to_rgba_str(0.2), width=1),
                            customdata=custom_data_raw,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_ppo",
                            showlegend=True,
                            yaxis="y5",
                        ),
                        row=3,
                        col=1,
                    )

                # plot smoothed PPO
                smoothing_type = loss_smoothing_config.get("type", "ema")
                windows = loss_smoothing_config.get("windows", [50])

                for window_idx, window in enumerate(windows):
                    if smoothing_type == "ema":
                        smoothed_values = compute_ema(run_data[ppo_metric], window)
                        smooth_label = f"EMA-{window}"
                    elif smoothing_type == "sma":
                        smoothed_values = compute_sma(run_data[ppo_metric], window)
                        smooth_label = f"SMA-{window}"
                    else:
                        print(f"  (warning) unknown smoothing type '{smoothing_type}'. skipping.")
                        continue

                    custom_data_smooth = np.stack(
                        [
                            run_data[f"{ppo_metric}_steps"],
                            smoothed_values,
                        ],
                        axis=-1,
                    )

                    line_styles = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
                    line_style = line_styles[window_idx % len(line_styles)]
                    line_width = 2.5 if window_idx == 0 else 2.0

                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{ppo_metric}_steps"],
                            y=smoothed_values,
                            mode="lines",
                            name=f"{display_name} - PPO ({smooth_label})",
                            line=dict(color=color.hex_code, width=line_width, dash=line_style),
                            customdata=custom_data_smooth,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_ppo",
                            showlegend=True,
                            yaxis="y5",
                        ),
                        row=3,
                        col=1,
                    )
            else:
                custom_data = np.stack(
                    [
                        run_data[f"{ppo_metric}_steps"],
                        run_data[ppo_metric],
                    ],
                    axis=-1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=run_data[f"{ppo_metric}_steps"],
                        y=run_data[ppo_metric],
                        mode="lines",
                        name=f"{display_name} - PPO",
                        line=dict(color=color.hex_code, width=2, dash="solid"),
                        customdata=custom_data,
                        hovertemplate=HOVER_RL,
                        legendgroup=f"run_{i}_ppo",
                        yaxis="y5",
                    ),
                    row=3,
                    col=1,
                )

        if kl_penalty_metric in run_data:
            if loss_smoothing_enabled:
                hide_raw = loss_smoothing_config.get("hide_raw", True)

                # plot raw KL penalty with lower opacity (only if not hiding)
                if not hide_raw:
                    custom_data_raw = np.stack(
                        [
                            run_data[f"{kl_penalty_metric}_steps"],
                            run_data[kl_penalty_metric],
                        ],
                        axis=-1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{kl_penalty_metric}_steps"],
                            y=run_data[kl_penalty_metric],
                            mode="lines",
                            name=f"{display_name} - KL Penalty (raw)",
                            line=dict(color=color_dark.to_rgba_str(0.2), width=1, dash="dash"),
                            customdata=custom_data_raw,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_kl_penalty",
                            showlegend=True,
                            yaxis="y6",
                        ),
                        secondary_y=True,
                        row=3,
                        col=1,
                    )

                # plot smoothed KL penalty
                smoothing_type = loss_smoothing_config.get("type", "ema")
                windows = loss_smoothing_config.get("windows", [50])

                for window_idx, window in enumerate(windows):
                    if smoothing_type == "ema":
                        smoothed_values = compute_ema(run_data[kl_penalty_metric], window)
                        smooth_label = f"EMA-{window}"
                    elif smoothing_type == "sma":
                        smoothed_values = compute_sma(run_data[kl_penalty_metric], window)
                        smooth_label = f"SMA-{window}"
                    else:
                        print(f"  (warning) unknown smoothing type '{smoothing_type}'. skipping.")
                        continue

                    custom_data_smooth = np.stack(
                        [
                            run_data[f"{kl_penalty_metric}_steps"],
                            smoothed_values,
                        ],
                        axis=-1,
                    )

                    line_styles = ["dash", "dot", "dashdot", "longdash", "longdashdot"]
                    line_style = line_styles[window_idx % len(line_styles)]
                    line_width = 2.5 if window_idx == 0 else 2.0

                    fig.add_trace(
                        go.Scatter(
                            x=run_data[f"{kl_penalty_metric}_steps"],
                            y=smoothed_values,
                            mode="lines",
                            name=f"{display_name} - KL Penalty ({smooth_label})",
                            line=dict(color=color_dark.hex_code, width=line_width, dash=line_style),
                            customdata=custom_data_smooth,
                            hovertemplate=HOVER_RL,
                            legendgroup=f"run_{i}_kl_penalty",
                            showlegend=True,
                            yaxis="y6",
                        ),
                        secondary_y=True,
                        row=3,
                        col=1,
                    )
            else:
                custom_data = np.stack(
                    [
                        run_data[f"{kl_penalty_metric}_steps"],
                        run_data[kl_penalty_metric],
                    ],
                    axis=-1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=run_data[f"{kl_penalty_metric}_steps"],
                        y=run_data[kl_penalty_metric],
                        mode="lines",
                        name=f"{display_name} - KL Penalty",
                        line=dict(color=color_dark.hex_code, width=2, dash="dash"),
                        customdata=custom_data,
                        hovertemplate=HOVER_RL,
                        legendgroup=f"run_{i}_kl_penalty",
                        showlegend=True,
                        yaxis="y6",
                    ),
                    secondary_y=True,
                    row=3,
                    col=1,
                )

        # --- subplot 4: learning rate ---
        lr_metric = "lr"
        if lr_metric in run_data:
            custom_data = np.stack(
                [
                    run_data[f"{lr_metric}_steps"],
                    run_data[lr_metric],
                ],
                axis=-1,
            )
            fig.add_trace(
                go.Scatter(
                    x=run_data[f"{lr_metric}_steps"],
                    y=run_data[lr_metric],
                    mode="lines",
                    name=f"{display_name} - LR",
                    line=dict(color=color.hex_code, width=2),
                    customdata=custom_data,
                    hovertemplate=HOVER_RL,
                    legendgroup=f"run_{i}_lr",
                ),
                row=4,
                col=1,
            )

    # layout and styling
    fig.update_layout(
        title_text=plot_config.get("title", "RL Training Metrics"),
        margin=dict(l=50, r=50, t=80, b=50),
        legend=dict(orientation="v"),
        hovermode="closest",
    )

    # y-axis labels for subplots 1 and 2
    fig.update_yaxes(title_text="KL per Token", row=1, col=1)
    fig.update_yaxes(title_text="Mean Reward", row=2, col=1)

    # dual y-axes for subplot 3
    fig.update_yaxes(title_text="PPO Objective", row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="KL Penalty", row=3, col=1, secondary_y=True)

    # y-axis label for subplot 4
    fig.update_yaxes(title_text="Learning Rate", row=4, col=1)

    # x-axis labels
    fig.update_xaxes(title_text="Step", row=1, col=1)
    fig.update_xaxes(title_text="Step", row=2, col=1)
    fig.update_xaxes(title_text="Step", row=3, col=1)
    fig.update_xaxes(title_text="Step", row=4, col=1)

    Styler(dark_mode=True).apply_style(fig)

    return fig
