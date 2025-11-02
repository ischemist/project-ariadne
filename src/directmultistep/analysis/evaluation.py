import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from ischemist.style.colors import qualitative_light
from ischemist.style.plotly import Styler


def _load_evaluation_data(run_dir: Path, eval_name: str) -> dict[str, list[Any]]:
    """loads all evaluation metric json files for a given run and eval name."""
    eval_dir = run_dir / "evaluations" / eval_name
    if not eval_dir.exists():
        raise FileNotFoundError(f"evaluation directory not found: {eval_dir}")

    metric_files = sorted(list(eval_dir.glob("metrics_tokens_*.json")))
    if not metric_files:
        raise FileNotFoundError(f"no metric files ('metrics_tokens_*.json') found in: {eval_dir}")

    # collect tuples and sort by tokens before unpacking
    collected_data = []
    for metric_file in metric_files:
        match = re.search(r"tokens_(\d+)", metric_file.name)
        if not match:
            continue
        try:
            tokens = int(match.group(1))
            with open(metric_file) as f:
                data = json.load(f)
            top_1 = data["top_k_accuracy"]["top_1"]
            top_10 = data["top_k_accuracy"]["top_10"]
            top_50 = data["top_k_accuracy"]["top_50"]
            collected_data.append((tokens, top_1, top_10, top_50))
        except (KeyError, json.JSONDecodeError, ValueError) as e:
            print(f"  (warning) could not parse {metric_file.name}: {e}. skipping.")
            continue

    if not collected_data:
        # this happens if all files were malformed
        raise ValueError(f"no valid metric data could be parsed from {eval_dir}")

    # sort by token count to ensure lines are drawn correctly
    collected_data.sort(key=lambda x: x[0])

    # unpack sorted data into lists
    tokens_list, top_1_list, top_10_list, top_50_list = zip(*collected_data, strict=False)

    return {
        "tokens": list(tokens_list),
        "top_1": list(top_1_list),
        "top_10": list(top_10_list),
        "top_50": list(top_50_list),
    }


HOVER_TEMPLATE = (
    "<b>%{fullData.name}</b><br>"
    "<b>Tokens</b>: %{customdata[0]:,}<br>"
    "<b>Accuracy</b>: %{customdata[1]:.2%}<extra></extra>"
)


MARKER_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down", "star"]
DASH_STYLES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]


def plot_evaluation_curves(plot_config: dict[str, Any], logbook_dir: Path) -> tuple[go.Figure, dict[str, Any]]:
    """generates evaluation accuracy plots from a configuration dictionary.

    returns:
        tuple of (figure, csv_data) where csv_data contains:
            - tokens: sorted list of token counts
            - runs: list of dicts with 'name' and 'top_1' accuracy values
    """
    fig = go.Figure()
    top_k_metrics = plot_config.get("top_k_metrics", [1, 10])

    all_tokens = set()
    runs_data = []

    for i, run_config in enumerate(plot_config["runs"]):
        run_name = run_config["name"]
        display_name = run_config.get("display_name", run_name)
        eval_names = run_config.get("eval_names", [])

        if not eval_names:
            print(f"  (warning) no eval_names specified for run '{run_name}'")
            continue

        base_color = qualitative_light[i % len(qualitative_light)]
        run_dir = logbook_dir / run_name

        metrics_config = {
            1: {"data_key": "top_1", "width": 2, "size": 5},
            10: {"data_key": "top_10", "width": 2, "size": 5},
            50: {"data_key": "top_50", "width": 2, "size": 5},
        }

        for eval_idx, eval_name in enumerate(eval_names):
            marker_symbol = MARKER_SYMBOLS[eval_idx % len(MARKER_SYMBOLS)]
            dash_style = DASH_STYLES[eval_idx % len(DASH_STYLES)]

            try:
                eval_data = _load_evaluation_data(run_dir, eval_name)
            except (FileNotFoundError, ValueError) as e:
                print(f"  (warning) could not load data for run '{run_name}' with eval_name '{eval_name}': {e}")
                continue

            all_tokens.update(eval_data["tokens"])
            runs_data.append(
                {
                    "name": display_name,
                    "eval_name": eval_name,
                    "tokens": eval_data["tokens"],
                    "top_1": eval_data["top_1"],
                    "top_10": eval_data["top_10"],
                }
            )

            for k in top_k_metrics:
                if k not in metrics_config:
                    print(f"  (warning) unsupported top_k metric: {k}. skipping.")
                    continue

                config = metrics_config[k]
                data_key = str(config["data_key"])
                accuracy_data = eval_data[data_key]

                custom_data = np.stack([eval_data["tokens"], accuracy_data], axis=-1)
                fig.add_trace(
                    go.Scatter(
                        x=eval_data["tokens"],
                        y=accuracy_data,
                        mode="lines+markers",
                        name=f"{display_name} - {eval_name} - Top {k}",
                        line=dict(
                            color=base_color.hex_code,
                            width=config["width"],
                            dash=dash_style,
                        ),
                        marker=dict(symbol=marker_symbol, size=config["size"]),
                        legendgroup=display_name,
                        customdata=custom_data,
                        hovertemplate=HOVER_TEMPLATE,
                    )
                )

    x_axis_type = plot_config.get("x_axis_scale", "log")
    if x_axis_type not in ["linear", "log"]:
        print(f"  (warning) invalid x_axis_scale '{x_axis_type}'. defaulting to 'log'.")
        x_axis_type = "log"

    fig.update_layout(
        title_text=plot_config.get("title", f"Evaluation Accuracy on '{eval_name}'"),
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

    csv_data = {
        "tokens": sorted(all_tokens),
        "runs": runs_data,
    }

    return fig, csv_data
