import csv
import math
from pathlib import Path

import plotly.graph_objects as go
from ischemist.style.colors import blue_4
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
