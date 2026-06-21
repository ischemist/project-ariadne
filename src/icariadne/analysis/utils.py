"""utility functions for analysis operations.

provides pure, testable functions for data processing and transformation,
separated from plotting code. follows project philosophy: explicit, minimal,
no magic.
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import retrocast.io
from pydantic import BaseModel, ValidationError
from retrocast import AnalysisReport

from icariadne.exceptions import FileFormatError, FileIOError

# --- data models ---


class EvalSnapshot(BaseModel):
    """container for a single point in time evaluation."""

    # from dms_metadata.json
    token_count: int
    checkpoint_path: str
    model_name_prefix: str
    beam_size: int
    task_label: str = "task"

    # from analysis.json.gz
    stats: AnalysisReport


class TimeSeriesData(NamedTuple):
    """aligned arrays for plotting."""

    tokens: np.ndarray
    values: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray


RECONSTRUCTION_LABEL_RE = re.compile(r"^acceptable_reconstruction_top_\d+\[(?P<label>.+)\]$")


# --- signal processing functions ---


def compute_ema(values: list[float], window: int) -> list[float]:
    """
    compute exponential moving average with given window size.

    EMA gives more weight to recent observations while considering history,
    making it ideal for smoothing noisy time series data like RL rewards.

    uses the standard EMA formula: alpha = 2/(window + 1)

    args:
        values: list of floats to smooth
        window: number of periods for the moving average (must be >= 1)

    returns:
        list of smoothed values, same length as input

    raises:
        ValueError: if window < 1

    example:
        >>> values = [1.0, 2.0, 3.0, 4.0, 5.0]
        >>> smoothed = compute_ema(values, window=3)
        >>> # recent values have more weight than older ones
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    if not values:
        return values

    alpha = 2.0 / (window + 1)
    ema = [values[0]]  # initialize with first value
    for value in values[1:]:
        ema.append(alpha * value + (1 - alpha) * ema[-1])
    return ema


def compute_sma(values: list[float], window: int) -> list[float]:
    """
    compute simple moving average with given window size.

    SMA uses a centered window where possible, providing balanced smoothing
    by averaging points before and after the current position. at edges,
    uses all available data within the window.

    args:
        values: list of floats to smooth
        window: number of periods for the moving average (must be >= 1)

    returns:
        list of smoothed values, same length as input

    raises:
        ValueError: if window < 1

    example:
        >>> values = [1.0, 2.0, 3.0, 4.0, 5.0]
        >>> smoothed = compute_sma(values, window=3)
        >>> # each point is average of itself and neighbors
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    if not values:
        return values

    sma = []
    for i in range(len(values)):
        # use a window centered at i, but adjust at edges
        start = max(0, i - window // 2)
        end = min(len(values), i + window // 2 + 1)
        window_values = values[start:end]
        sma.append(sum(window_values) / len(window_values))
    return sma


# --- data loading functions ---


def load_training_metrics(metrics_dir: Path) -> dict[str, list[Any]]:
    """
    load all csv training metrics for a run into a dictionary.

    reads all iter_*.csv files from the metrics directory and parses them
    into a structured dictionary. for each metric, stores both the values
    and associated metadata (steps, routes, tokens, flops).

    args:
        metrics_dir: path to directory containing iter_*.csv files

    returns:
        dict mapping metric names to lists of values, with metadata suffixes:
        - "{metric}": the metric values
        - "{metric}_steps": step numbers for this metric
        - "{metric}_routes": routes processed
        - "{metric}_tokens": tokens processed
        - "{metric}_flops": flops computed

    raises:
        FileIOError: if no iter_*.csv files are found or a metrics file cannot be read

    example:
        >>> data = load_training_metrics(Path("run/training/metrics"))
        >>> train_loss = data["train_loss"]
        >>> loss_steps = data["train_loss_steps"]
    """
    log_files = sorted(list(metrics_dir.glob("iter_*.csv")))
    if not log_files:
        raise FileIOError(
            f"no log files ('iter_*.csv') found in: {metrics_dir}",
            code="io.metrics_not_found",
            context={"path": str(metrics_dir), "pattern": "iter_*.csv"},
        )

    data: dict[str, list[Any]] = defaultdict(list)
    # create dedicated x-axis and metadata for each potential y-axis
    routes_map: dict[str, list[int]] = defaultdict(list)
    steps_map: dict[str, list[int]] = defaultdict(list)
    tokens_map: dict[str, list[int]] = defaultdict(list)
    flops_map: dict[str, list[int]] = defaultdict(list)

    for log_file in log_files:
        try:
            with open(log_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        routes = int(row["routes_processed"])
                        step = int(row["step"])
                        tokens = int(row["tokens_processed"])
                        flops = int(row["flops"])
                        for key, value in row.items():
                            if value and (key == "lr" or "loss" in key):
                                data[key].append(float(value))
                                routes_map[key].append(routes)
                                steps_map[key].append(step)
                                tokens_map[key].append(tokens)
                                flops_map[key].append(flops)

                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError as e:
            raise FileIOError(
                f"failed to read training metrics file: {log_file}",
                code="io.read_failed",
                context={"path": str(log_file)},
            ) from e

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


def load_rl_metrics(grpo_metrics_dir: Path) -> dict[str, list[Any]]:
    """
    load all rl metrics csv data for a run into a dictionary.

    reads all iter_*.csv files from the grpo metrics directory and parses
    them into a structured dictionary. sorts by step, keeping last occurrence
    of duplicates (handles checkpoint resumes).

    args:
        grpo_metrics_dir: path to directory containing iter_*.csv files

    returns:
        dict mapping metric names to lists of values, with step metadata:
        - "{metric}": the metric values
        - "{metric}_steps": step numbers for this metric
        - "step": list of all steps (sorted, unique)

    raises:
        FileIOError: if no iter_*.csv files are found or a metrics file cannot be read

    example:
        >>> data = load_rl_metrics(Path("run/training/metrics"))
        >>> rewards = data["reward/mean"]
        >>> reward_steps = data["reward/mean_steps"]
    """
    log_files = sorted(list(grpo_metrics_dir.glob("iter_*.csv")))
    if not log_files:
        raise FileIOError(
            f"no log files ('iter_*.csv') found in: {grpo_metrics_dir}",
            code="io.metrics_not_found",
            context={"path": str(grpo_metrics_dir), "pattern": "iter_*.csv"},
        )

    data: dict[str, list[Any]] = defaultdict(list)

    for log_file in log_files:
        try:
            with open(log_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        step = int(row["step"])
                    except (ValueError, KeyError, TypeError):
                        continue

                    for key, value in row.items():
                        if not value or key == "step":
                            continue
                        try:
                            metric_value = float(value)
                        except (ValueError, TypeError):
                            continue
                        data[key].append(metric_value)
                        data[f"{key}_steps"].append(step)
                    data["step"].append(step)
        except OSError as e:
            raise FileIOError(
                f"failed to read rl metrics file: {log_file}",
                code="io.read_failed",
                context={"path": str(log_file)},
            ) from e

    # sort by step, keeping last occurrence of duplicates
    metric_names = {k for k in data if not k.endswith("_steps") and k != "step"}

    for name in metric_names:
        # dict naturally keeps last value for duplicate keys
        step_to_val = dict(zip(data[f"{name}_steps"], data[name], strict=True))
        sorted_items = sorted(step_to_val.items())
        data[f"{name}_steps"] = [s for s, _ in sorted_items]
        data[name] = [v for _, v in sorted_items]

    data["step"] = sorted(set(data["step"]))
    return data


def load_evaluation_snapshots(run_dir: Path, eval_name: str, beam: int) -> list[EvalSnapshot]:
    """
    traverses the retrocast export directory to find all evaluated checkpoints
    for a specific beam size.
    uses ariadne_metadata.json to correctly identify token counts.

    path strategy:
    run_dir / evaluations / retrocast_export / 5-results / {eval_name} / *-beam={beam} / score=* / ariadne_metadata.json

    eval_name may include a score selector, e.g.:
    rc-mkt-cnv-160-prompt=T/score=mkt-cnv-160-leaf
    """
    eval_parts = eval_name.split("/", maxsplit=1)
    results_root = run_dir / "evaluations" / "retrocast_export" / "5-results" / eval_parts[0]
    score_glob = eval_parts[1] if len(eval_parts) == 2 else "*"

    if not results_root.exists():
        raise FileIOError(
            f"evaluation results not found at: {results_root}",
            code="io.evaluation_results_not_found",
            context={"path": str(results_root), "eval_name": eval_name, "beam": beam},
        )

    snapshots: list[EvalSnapshot] = []

    for meta_path in results_root.glob(f"*-beam={beam}/{score_glob}/ariadne_metadata.json"):
        stats_path = meta_path.parent / "analysis.json.gz"

        if not stats_path.exists():
            continue

        try:
            # 1. load metadata
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)

            # 2. load analysis report (retrocast schema)
            model_stats = retrocast.io.load_analysis_report(stats_path)
            task_label = meta.get("task_label") or _infer_task_label(model_stats)

            snapshots.append(
                EvalSnapshot(
                    token_count=meta["token_count"],
                    checkpoint_path=meta["checkpoint_path"],
                    model_name_prefix=meta["model_name_prefix"],
                    beam_size=beam,
                    task_label=task_label,
                    stats=model_stats,
                )
            )

        except (OSError, ValidationError, ValueError, KeyError) as e:
            print(f"  (warning) failed to load {meta_path.parent.name}: {e}")
            continue

    if not snapshots:
        raise FileFormatError(
            f"no valid snapshots found in {results_root}",
            code="io.evaluation_snapshots_invalid",
            context={"path": str(results_root), "eval_name": eval_name, "beam": beam},
        )

    # sort by tokens for time-series plotting
    return sorted(snapshots, key=lambda x: x.token_count)


def _infer_task_label(stats: AnalysisReport) -> str:
    labels = {
        match.group("label")
        for metric_name in stats.metrics
        if (match := RECONSTRUCTION_LABEL_RE.match(metric_name)) is not None
    }
    if len(labels) == 1:
        return next(iter(labels))
    return "task"


def extract_metric_series(
    snapshots: list[EvalSnapshot], metric_type: str, param: int | str | None = None
) -> TimeSeriesData:
    """
    generic extractor for time series data.

    args:
        metric_type: "top_k" or "solvability"
        param:
            - for "top_k": integer k (e.g. 1, 10)
            - for "solvability": integer n (min routes) or None (overall)
    """
    tokens = []
    values = []
    lowers = []
    uppers = []

    for s in snapshots:
        metric_result = None

        if metric_type == "top_k":
            if param is None:
                raise ValueError("param (k) required for top_k")
            metric_result = s.stats.reconstruction(top_k=int(param), label=s.task_label)

        elif metric_type == "solvability":
            n = 1 if param is None else int(param)
            metric_result = s.stats.solv_rate(tier=n, label=s.task_label)

        if metric_result:
            tokens.append(s.token_count)
            values.append(metric_result.value)
            lowers.append(metric_result.ci_low if metric_result.ci_low is not None else metric_result.value)
            uppers.append(metric_result.ci_high if metric_result.ci_high is not None else metric_result.value)

    return TimeSeriesData(
        tokens=np.array(tokens), values=np.array(values), ci_lower=np.array(lowers), ci_upper=np.array(uppers)
    )
