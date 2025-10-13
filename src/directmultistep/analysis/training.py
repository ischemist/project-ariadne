import csv
import math
from pathlib import Path

import plotly.graph_objects as go
from ischemist.style.colors import blue_4, qualitative_light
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


def plot_loss_curves(run_names: list[str], metrics_dirs: list[Path]) -> go.Figure:
    """
    finds all training runs in a metrics directory and plots their loss curves.
    """
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, subplot_titles=("Loss", "Learning Rate"), vertical_spacing=0.12)

    for run_name, metrics_dir in zip(run_names, metrics_dirs, strict=True):
        # 1. Arrange: find all log files and initialize the figure
        log_files = sorted(list(metrics_dir.glob("iter_*.csv")))
        if not log_files:
            raise FileNotFoundError(f"no log files ('iter_*.csv') found in: {metrics_dir}")

        # 2. Act: iterate through each run and plot its data
        for i, log_file in enumerate(log_files):
            train_routes: list[int] = []
            train_losses: list[float] = []
            val_routes: list[int] = []
            val_losses: list[float] = []
            lr_routes: list[int] = []
            lrs: list[float] = []

            with open(log_file, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        # check for non-empty train_loss
                        if row.get("train_loss") and row["train_loss"]:
                            routes_processed = int(row["routes_processed"])
                            train_losses.append(float(row["train_loss"]))
                            train_routes.append(routes_processed)
                        # check for non-empty val_loss
                        if row.get("val_loss") and row["val_loss"]:
                            val_losses.append(float(row["val_loss"]))
                            val_routes.append(routes_processed)
                        # check for non-empty lr
                        if row.get("lr") and row["lr"]:
                            lrs.append(float(row["lr"]))
                            lr_routes.append(routes_processed)
                    except (ValueError, KeyError, TypeError):
                        continue  # skip malformed or incomplete rows

            # select a color for this run, cycling through the palette
            color = qualitative_light[i % len(qualitative_light)]

            # add training loss trace (semi-transparent) to first subplot
            if train_routes:
                fig.add_trace(
                    go.Scatter(
                        x=train_routes,
                        y=train_losses,
                        mode="lines",
                        name=f"{run_name} (train)",
                        line=dict(color=color.to_rgba_str(0.5), width=1),
                        # marker=dict(color=color, opacity=0.1, size=1),
                        legendgroup=run_name,
                    ),
                    row=1,
                    col=1,
                )
            print(f"{len(val_routes)=}")
            # add validation loss trace (opaque, distinct marker) to first subplot
            if val_routes:
                fig.add_trace(
                    go.Scatter(
                        x=val_routes,
                        y=val_losses,
                        mode="lines+markers",
                        name=f"{run_name} (val)",
                        marker=dict(color=color.hex_code, size=8, symbol="star"),
                        # legendgroup=run_name,
                        showlegend=True,
                    ),
                    row=1,
                    col=1,
                )

            # add learning rate trace to second subplot
            if lr_routes:
                fig.add_trace(
                    go.Scatter(
                        x=lr_routes,
                        y=lrs,
                        mode="lines",
                        name=f"{run_name} (lr)",
                        marker=dict(color=color.hex_code, size=5),
                        # legendgroup=run_name,
                        showlegend=True,
                    ),
                    row=2,
                    col=1,
                )

    # 3. Assert (style): update layout and apply style
    fig.update_layout(
        margin=dict(l=50, r=50, t=50, b=50),
    )

    # Update y-axis for loss subplot (log scale)
    fig.update_yaxes(title_text="Loss (log scale)", type="log", row=1, col=1)

    # Update y-axis for learning rate subplot (linear scale)
    fig.update_yaxes(title_text="Learning Rate", row=2, col=1)

    # Update x-axis titles
    fig.update_xaxes(title_text="Routes Processed", type="log", row=1, col=1)
    fig.update_xaxes(title_text="Routes Processed", row=2, col=1)

    Styler(dark_mode=True).apply_style(fig)

    return fig
