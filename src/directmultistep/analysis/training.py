import csv
import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from ischemist.style.plotly import Styler
from scipy.signal import savgol_filter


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

    if len(lrs) < 5:
        fig = go.Figure()
        fig.update_layout(title_text="not enough valid data for lr plot")
        return fig

    # 2. act: find the steepest point
    smooth_loss = savgol_filter(losses, window_length=5, polyorder=2)
    grads = np.gradient(np.log10(smooth_loss), np.log10(lrs))
    steepest_idx = np.argmin(grads)
    optimal_lr = lrs[steepest_idx]
    suggested_lr = optimal_lr / 10

    # 3. assert (build): create the plot
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=lrs,
            y=losses,  # plot the original smoothed data, not the savgol-filtered data
            mode="lines",
            name="loss",
            line=dict(color="blue"),
        )
    )

    fig.add_vline(
        x=suggested_lr,
        line_width=2,
        line_dash="dash",
        line_color="red",
        annotation_text=f"suggested lr: {suggested_lr:.2e}",
        annotation_position="top left",
    )

    fig.update_layout(
        title="learning rate finder",
        xaxis_title="learning rate (log scale)",
        yaxis_title="smoothed loss (log scale)",
        xaxis_type="log",
        yaxis_type="log",
    )
    Styler(dark_mode=True).apply_style(fig)

    return fig
