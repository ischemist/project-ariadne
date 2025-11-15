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
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

# --- data models ---


class TopK(BaseModel):
    k: int
    accuracy: float


class SolvedCount(BaseModel):
    n_valid: int
    count: int


class EvalResult(BaseModel):
    eval_name: str
    tokens: int
    top_k: list[TopK] = Field(default_factory=list)
    targets_with_at_least: list[SolvedCount] = Field(default_factory=list)
    avg_routes_per_target: float | None = None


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
        FileNotFoundError: if no iter_*.csv files found in metrics_dir

    example:
        >>> data = load_training_metrics(Path("run/training/metrics"))
        >>> train_loss = data["train_loss"]
        >>> loss_steps = data["train_loss_steps"]
    """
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


def load_rl_metrics(grpo_metrics_dir: Path) -> dict[str, list[Any]]:
    """
    load all rl metrics csv data for a run into a dictionary.

    reads all iter_*.csv files from the grpo metrics directory and parses
    them into a structured dictionary. stores step information for each metric.

    args:
        grpo_metrics_dir: path to directory containing iter_*.csv files

    returns:
        dict mapping metric names to lists of values, with step metadata:
        - "{metric}": the metric values
        - "{metric}_steps": step numbers for this metric
        - "step": list of all steps

    raises:
        FileNotFoundError: if no iter_*.csv files found in grpo_metrics_dir

    example:
        >>> data = load_rl_metrics(Path("run/training/metrics"))
        >>> rewards = data["reward/mean"]
        >>> reward_steps = data["reward/mean_steps"]
    """
    log_files = sorted(list(grpo_metrics_dir.glob("iter_*.csv")))
    if not log_files:
        raise FileNotFoundError(f"no log files ('iter_*.csv') found in: {grpo_metrics_dir}")

    data: dict[str, list[Any]] = defaultdict(list)

    for log_file in log_files:
        with open(log_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    step = int(row["step"])
                    for key, value in row.items():
                        if value and key != "step":
                            data[key].append(float(value))
                            # store step for each metric (for alignment)
                            if f"{key}_steps" not in data or len(data[f"{key}_steps"]) < len(data[key]):
                                data[f"{key}_steps"].append(step)
                    # also store step as a metric itself
                    data["step"].append(step)
                except (ValueError, KeyError, TypeError):
                    continue

    return data


def parse_top_k_from_dict(top_k_dict: dict[str, float]) -> list[TopK]:
    """
    extract TopK objects from top_k_accuracy dictionary.

    parses dictionary keys like "top_1", "top_10" to extract k values
    and creates TopK objects with corresponding accuracy values.

    args:
        top_k_dict: dict with keys like "top_k" and float accuracy values

    returns:
        list of TopK objects sorted by k value

    example:
        >>> data = {"top_1": 0.5, "top_10": 0.8}
        >>> result = parse_top_k_from_dict(data)
        >>> result[0].k, result[0].accuracy
        (1, 0.5)
    """
    top_k_list = []
    for key, value in top_k_dict.items():
        k_match = re.search(r"top_(\d+)", key)
        if k_match:
            k = int(k_match.group(1))
            top_k_list.append(TopK(k=k, accuracy=float(value)))
    return sorted(top_k_list, key=lambda x: x.k)


def parse_solved_counts_from_dict(targets_dict: dict[str, int]) -> list[SolvedCount]:
    """
    extract SolvedCount objects from targets_with_at_least dictionary.

    parses dictionary keys like "1_routes", "5_routes" to extract n_valid
    values and creates SolvedCount objects with corresponding counts.

    args:
        targets_dict: dict with keys like "n_routes" and int count values

    returns:
        list of SolvedCount objects sorted by n_valid value

    example:
        >>> data = {"1_routes": 100, "5_routes": 50}
        >>> result = parse_solved_counts_from_dict(data)
        >>> result[0].n_valid, result[0].count
        (1, 100)
    """
    solved_list = []
    for key, count in targets_dict.items():
        n_match = re.search(r"(\d+)_routes", key)
        if n_match:
            n_valid = int(n_match.group(1))
            solved_list.append(SolvedCount(n_valid=n_valid, count=int(count)))
    return sorted(solved_list, key=lambda x: x.n_valid)


def load_evaluation_data(run_dir: Path, eval_name: str) -> list[EvalResult]:
    """
    load all evaluation results from a run's evaluation directory.

    reads all metrics_tokens_*.json files from the evaluation directory,
    parses top-k accuracy, solved counts, and average routes metrics.
    robust against missing or malformed files.

    args:
        run_dir: path to run directory (contains evaluations/ subdirectory)
        eval_name: name of the evaluation (subdirectory under evaluations/)

    returns:
        list of EvalResult objects, one per checkpoint, sorted by token count

    raises:
        FileNotFoundError: if evaluation directory or metric files not found
        ValueError: if no valid metric data could be parsed

    example:
        >>> results = load_evaluation_data(Path("run"), "paroutes-test")
        >>> results[0].tokens  # first checkpoint token count
        1000000
    """
    eval_dir = run_dir / "evaluations" / eval_name
    if not eval_dir.exists():
        raise FileNotFoundError(f"evaluation directory not found: {eval_dir}")

    metric_files = sorted(list(eval_dir.glob("metrics_tokens_*.json")))
    if not metric_files:
        raise FileNotFoundError(f"no metric files ('metrics_tokens_*.json') found in: {eval_dir}")

    results: list[EvalResult] = []

    for metric_file in metric_files:
        match = re.search(r"tokens_(\d+)", metric_file.name)
        if not match:
            continue
        try:
            tokens = int(match.group(1))
            with open(metric_file) as f:
                data = json.load(f)

            # parse top-k accuracy metrics
            top_k_list = parse_top_k_from_dict(data.get("top_k_accuracy", {}))
            if not top_k_list:
                continue

            # parse targets_with_at_least metrics (may not exist in older files)
            targets_list = parse_solved_counts_from_dict(data.get("targets_with_at_least", {}))

            # parse avg_routes_per_target (may not exist in older files)
            avg_routes = data.get("avg_routes_per_target")

            results.append(
                EvalResult(
                    eval_name=eval_name,
                    tokens=tokens,
                    top_k=top_k_list,
                    targets_with_at_least=targets_list,
                    avg_routes_per_target=avg_routes,
                )
            )

        except (KeyError, json.JSONDecodeError, ValueError) as e:
            print(f"  (warning) could not parse {metric_file.name}: {e}. skipping.")
            continue

    if not results:
        raise ValueError(f"no valid metric data could be parsed from {eval_dir}")

    # sort by token count
    return sorted(results, key=lambda x: x.tokens)


# --- data extraction functions ---


def extract_metric_arrays(results: list[EvalResult], k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    extract token counts and accuracy values for a specific k from EvalResults.

    searches through EvalResult objects to find TopK entries matching the
    specified k value, returning aligned arrays of tokens and accuracies.

    args:
        results: list of EvalResult objects
        k: the k value to extract (e.g., 1 for top-1 accuracy)

    returns:
        tuple of (tokens_array, accuracy_array) as numpy arrays

    example:
        >>> tokens, accuracies = extract_metric_arrays(results, k=10)
        >>> plt.plot(tokens, accuracies)  # plot top-10 accuracy over time
    """
    tokens_list = []
    accuracy_list = []

    for result in results:
        # find the TopK entry matching this k value
        matching = [tk for tk in result.top_k if tk.k == k]
        if matching:
            tokens_list.append(result.tokens)
            accuracy_list.append(matching[0].accuracy)

    return np.array(tokens_list), np.array(accuracy_list)


def extract_avg_routes_per_target(results: list[EvalResult]) -> tuple[np.ndarray, np.ndarray]:
    """
    extract token counts and avg_routes_per_target values from EvalResults.

    filters EvalResult objects to those with avg_routes_per_target data,
    returning aligned arrays of tokens and average route counts.

    args:
        results: list of EvalResult objects

    returns:
        tuple of (tokens_array, avg_routes_array) as numpy arrays

    example:
        >>> tokens, avg_routes = extract_avg_routes_per_target(results)
        >>> plt.plot(tokens, avg_routes)  # plot diversity over time
    """
    tokens_list = []
    avg_routes_list = []

    for result in results:
        if result.avg_routes_per_target is not None:
            tokens_list.append(result.tokens)
            avg_routes_list.append(result.avg_routes_per_target)

    return np.array(tokens_list), np.array(avg_routes_list)


def extract_targets_with_n_routes(results: list[EvalResult], n_routes: int) -> tuple[np.ndarray, np.ndarray]:
    """
    extract token counts and count of targets with at least n routes.

    searches through EvalResult objects for SolvedCount entries matching
    the specified n_routes threshold, returning aligned arrays.

    args:
        results: list of EvalResult objects
        n_routes: minimum number of valid routes threshold

    returns:
        tuple of (tokens_array, count_array) as numpy arrays

    example:
        >>> tokens, counts = extract_targets_with_n_routes(results, n_routes=5)
        >>> plt.plot(tokens, counts)  # plot targets with ≥5 routes over time
    """
    tokens_list = []
    count_list = []

    for result in results:
        # find the SolvedCount entry matching this n_routes value
        matching = [sc for sc in result.targets_with_at_least if sc.n_valid == n_routes]
        if matching:
            tokens_list.append(result.tokens)
            count_list.append(matching[0].count)

    return np.array(tokens_list), np.array(count_list)
