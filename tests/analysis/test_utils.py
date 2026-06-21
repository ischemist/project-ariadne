"""unit tests for analysis utility functions.

tests follow AAA pattern and focus on pure function behavior.
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from retrocast import AnalysisReport
from retrocast.models import MetricSummary, ReliabilityFlag

from icariadne.analysis.utils import (
    EvalSnapshot,
    TimeSeriesData,
    compute_ema,
    compute_sma,
    extract_metric_series,
    load_evaluation_snapshots,
    load_rl_metrics,
    load_training_metrics,
)
from icariadne.exceptions import FileFormatError, FileIOError

# --- compute_ema tests ---


@pytest.mark.unit
def test_compute_ema_basic_correctness():
    """ema should compute correct values with known input."""
    # 1. arrange
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    window = 3
    # alpha = 2/(3+1) = 0.5
    # ema[0] = 1.0
    # ema[1] = 0.5*2.0 + 0.5*1.0 = 1.5
    # ema[2] = 0.5*3.0 + 0.5*1.5 = 2.25
    # ema[3] = 0.5*4.0 + 0.5*2.25 = 3.125
    # ema[4] = 0.5*5.0 + 0.5*3.125 = 4.0625
    expected = [1.0, 1.5, 2.25, 3.125, 4.0625]

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    assert len(result) == len(values)
    for i, (actual, expect) in enumerate(zip(result, expected, strict=True)):
        assert abs(actual - expect) < 1e-10, f"mismatch at index {i}: {actual} != {expect}"


@pytest.mark.unit
def test_compute_ema_empty_list():
    """ema of empty list should return empty list."""
    # 1. arrange
    values = []
    window = 3

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_compute_ema_single_value():
    """ema of single value should return that value."""
    # 1. arrange
    values = [5.0]
    window = 3

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    assert result == [5.0]


@pytest.mark.unit
def test_compute_ema_window_one():
    """ema with window=1 should heavily weight recent values (alpha=1.0)."""
    # 1. arrange
    values = [1.0, 2.0, 3.0]
    window = 1
    # alpha = 2/(1+1) = 1.0, so ema should equal original values

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    assert result == values


@pytest.mark.unit
def test_compute_ema_large_window():
    """ema with large window should smooth more heavily."""
    # 1. arrange
    values = [1.0, 10.0, 1.0, 10.0, 1.0]
    window_small = 2
    window_large = 10

    # 2. act
    result_small = compute_ema(values, window_small)
    result_large = compute_ema(values, window_large)

    # 3. assert
    # larger window should have smaller variations (smoother)
    variance_small = sum((x - sum(result_small) / len(result_small)) ** 2 for x in result_small)
    variance_large = sum((x - sum(result_large) / len(result_large)) ** 2 for x in result_large)
    assert variance_large < variance_small


@pytest.mark.unit
def test_compute_ema_recent_values_weighted_more():
    """ema should give more weight to recent values."""
    # 1. arrange
    # values start high then drop - ema should follow the drop quickly
    values = [10.0, 10.0, 10.0, 1.0, 1.0]
    window = 3

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    # after the drop at index 3, the ema should decrease significantly
    assert result[3] < result[2]
    # and continue decreasing
    assert result[4] < result[3]
    # but not drop all the way to 1.0 immediately (it's smoothed)
    assert result[3] > 1.0


@pytest.mark.unit
def test_compute_ema_invalid_window_zero():
    """ema should raise ValueError for window=0."""
    # 1. arrange
    values = [1.0, 2.0, 3.0]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_ema(values, window=0)


@pytest.mark.unit
def test_compute_ema_invalid_window_negative():
    """ema should raise ValueError for negative window."""
    # 1. arrange
    values = [1.0, 2.0, 3.0]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_ema(values, window=-5)


@pytest.mark.unit
def test_compute_ema_preserves_length():
    """ema output should have same length as input."""
    # 1. arrange
    values = [float(i) for i in range(100)]
    window = 10

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    assert len(result) == len(values)


@pytest.mark.unit
def test_compute_ema_monotonic_increasing_stays_increasing():
    """ema of monotonic increasing sequence should also be increasing."""
    # 1. arrange
    values = [float(i) for i in range(10)]
    window = 3

    # 2. act
    result = compute_ema(values, window)

    # 3. assert
    for i in range(1, len(result)):
        assert result[i] > result[i - 1]


# --- compute_sma tests ---


@pytest.mark.unit
def test_compute_sma_basic_correctness():
    """sma should compute correct values with known input."""
    # 1. arrange
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    window = 3
    # window=3 uses centered window: -1, 0, +1 around each point
    # sma[0]: avg of [1.0, 2.0] = 1.5 (only 0, +1 available)
    # sma[1]: avg of [1.0, 2.0, 3.0] = 2.0
    # sma[2]: avg of [2.0, 3.0, 4.0] = 3.0
    # sma[3]: avg of [3.0, 4.0, 5.0] = 4.0
    # sma[4]: avg of [4.0, 5.0] = 4.5 (only -1, 0 available)
    expected = [1.5, 2.0, 3.0, 4.0, 4.5]

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    assert len(result) == len(values)
    for i, (actual, expect) in enumerate(zip(result, expected, strict=True)):
        assert abs(actual - expect) < 1e-10, f"mismatch at index {i}: {actual} != {expect}"


@pytest.mark.unit
def test_compute_sma_empty_list():
    """sma of empty list should return empty list."""
    # 1. arrange
    values = []
    window = 3

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_compute_sma_single_value():
    """sma of single value should return that value."""
    # 1. arrange
    values = [5.0]
    window = 3

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    assert result == [5.0]


@pytest.mark.unit
def test_compute_sma_window_one():
    """sma with window=1 should return original values (no smoothing)."""
    # 1. arrange
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    window = 1

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    # with window=1, centered window is just the point itself
    assert result == values


@pytest.mark.unit
def test_compute_sma_large_window():
    """sma with large window should smooth more heavily."""
    # 1. arrange
    values = [1.0, 10.0, 1.0, 10.0, 1.0]
    window_small = 2
    window_large = 5

    # 2. act
    result_small = compute_sma(values, window_small)
    result_large = compute_sma(values, window_large)

    # 3. assert
    # larger window should have smaller variations (smoother)
    variance_small = sum((x - sum(result_small) / len(result_small)) ** 2 for x in result_small)
    variance_large = sum((x - sum(result_large) / len(result_large)) ** 2 for x in result_large)
    assert variance_large < variance_small


@pytest.mark.unit
def test_compute_sma_symmetric_smoothing():
    """sma should smooth symmetrically around spikes."""
    # 1. arrange
    # spike in the middle
    values = [1.0, 1.0, 10.0, 1.0, 1.0]
    window = 3

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    # the spike at index 2 should be smoothed by averaging with neighbors
    assert result[2] < values[2]  # smoothed value is less than spike
    assert result[2] > values[1]  # but higher than the baseline


@pytest.mark.unit
def test_compute_sma_edge_behavior():
    """sma should handle edges by using available data."""
    # 1. arrange
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    window = 5  # larger than we can center at edges

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    # at edges, should still return valid averages
    assert all(v >= min(values) and v <= max(values) for v in result)
    # edge values should be averages of available neighbors
    assert result[0] >= values[0]
    assert result[-1] <= values[-1]


@pytest.mark.unit
def test_compute_sma_invalid_window_zero():
    """sma should raise ValueError for window=0."""
    # 1. arrange
    values = [1.0, 2.0, 3.0]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_sma(values, window=0)


@pytest.mark.unit
def test_compute_sma_invalid_window_negative():
    """sma should raise ValueError for negative window."""
    # 1. arrange
    values = [1.0, 2.0, 3.0]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="window must be >= 1"):
        compute_sma(values, window=-5)


@pytest.mark.unit
def test_compute_sma_preserves_length():
    """sma output should have same length as input."""
    # 1. arrange
    values = [float(i) for i in range(100)]
    window = 10

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    assert len(result) == len(values)


@pytest.mark.unit
def test_compute_sma_removes_high_frequency_noise():
    """sma should smooth out alternating noise."""
    # 1. arrange
    # alternating pattern: noisy signal
    values = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    window = 3

    # 2. act
    result = compute_sma(values, window)

    # 3. assert
    # smoothed values should be closer to the mean (1.5) than original
    mean = sum(values) / len(values)
    for i in range(1, len(result) - 1):  # skip edges
        assert abs(result[i] - mean) < abs(values[i] - mean)


# --- comparison tests ---


@pytest.mark.unit
def test_ema_vs_sma_different_behavior():
    """ema and sma should produce different smoothing characteristics."""
    # 1. arrange
    # step change in values
    values = [1.0, 1.0, 1.0, 10.0, 10.0, 10.0]
    window = 3

    # 2. act
    ema_result = compute_ema(values, window)
    sma_result = compute_sma(values, window)

    # 3. assert
    # results should be different (different smoothing algorithms)
    assert ema_result != sma_result
    # both should smooth the step change
    assert all(1.0 <= v <= 10.0 for v in ema_result)
    assert all(1.0 <= v <= 10.0 for v in sma_result)


@pytest.mark.unit
def test_ema_vs_sma_response_characteristics():
    """ema and sma respond differently to sudden changes."""
    # 1. arrange
    # sudden jump in values
    values = [1.0, 1.0, 1.0, 10.0, 10.0]
    window = 3

    # 2. act
    ema_result = compute_ema(values, window)
    sma_result = compute_sma(values, window)

    # 3. assert
    # both should respond to the jump, but differently
    # sma uses centered window (includes future values at jump point)
    # ema only uses past values (causal smoothing)
    jump_index = 3
    # both should show an increase at the jump
    assert ema_result[jump_index] > ema_result[jump_index - 1]
    assert sma_result[jump_index] > sma_result[jump_index - 1]
    # both smoothed values should be between the extremes
    assert 1.0 < ema_result[jump_index] < 10.0
    assert 1.0 < sma_result[jump_index] < 10.0


@pytest.mark.unit
def test_smoothing_functions_handle_real_world_noisy_data():
    """both functions should handle realistic noisy time series data."""
    # 1. arrange
    # simulate noisy RL rewards with upward trend
    values = [0.1, 0.15, 0.12, 0.2, 0.18, 0.25, 0.22, 0.3, 0.28, 0.35, 0.33, 0.4, 0.38, 0.45, 0.43, 0.5]  # fmt: skip
    window = 5

    # 2. act
    ema_result = compute_ema(values, window)
    sma_result = compute_sma(values, window)

    # 3. assert
    # both should preserve the upward trend
    assert ema_result[-1] > ema_result[0]
    assert sma_result[-1] > sma_result[0]

    # both should preserve length
    assert len(ema_result) == len(values)
    assert len(sma_result) == len(values)

    # smoothed values should reduce high-frequency oscillations
    # calculate oscillation by summing absolute differences between consecutive points
    def oscillation_metric(vals):
        """measure high-frequency oscillations by summing absolute differences."""
        return sum(abs(vals[i] - vals[i - 1]) for i in range(1, len(vals)))

    original_oscillation = oscillation_metric(values)
    ema_oscillation = oscillation_metric(ema_result)
    sma_oscillation = oscillation_metric(sma_result)

    # smoothed values should have less oscillation than original
    assert ema_oscillation < original_oscillation
    assert sma_oscillation < original_oscillation


# --- data loading tests ---


@pytest.mark.unit
def test_load_training_metrics_success(tmp_path: Path):
    """load_training_metrics should parse csv files correctly."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    # create test csv file
    csv_file = metrics_dir / "iter_0001.csv"
    csv_content = """step,routes_processed,tokens_processed,flops,lr,train_loss
1,100,1000,5000000,0.001,2.5
2,200,2000,10000000,0.001,2.3
"""
    csv_file.write_text(csv_content)

    # 2. act
    result = load_training_metrics(metrics_dir)

    # 3. assert
    assert "lr" in result
    assert "train_loss" in result
    assert len(result["lr"]) == 2
    assert len(result["train_loss"]) == 2
    assert result["lr"] == [0.001, 0.001]
    assert result["train_loss"] == [2.5, 2.3]
    # check metadata
    assert "lr_steps" in result
    assert result["lr_steps"] == [1, 2]
    assert "train_loss_routes" in result
    assert result["train_loss_routes"] == [100, 200]


@pytest.mark.unit
def test_load_training_metrics_multiple_files(tmp_path: Path):
    """load_training_metrics should combine data from multiple csv files."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    csv1 = metrics_dir / "iter_0001.csv"
    csv1.write_text("""step,routes_processed,tokens_processed,flops,train_loss
1,100,1000,5000000,2.5
""")

    csv2 = metrics_dir / "iter_0002.csv"
    csv2.write_text("""step,routes_processed,tokens_processed,flops,train_loss
2,200,2000,10000000,2.3
""")

    # 2. act
    result = load_training_metrics(metrics_dir)

    # 3. assert
    assert len(result["train_loss"]) == 2
    assert result["train_loss"] == [2.5, 2.3]


@pytest.mark.unit
def test_load_training_metrics_no_files(tmp_path: Path):
    """load_training_metrics should raise FileIOError if no csv files."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    # 2 & 3. act & assert
    with pytest.raises(FileIOError, match="no log files") as exc_info:
        load_training_metrics(metrics_dir)
    assert exc_info.value.code == "io.metrics_not_found"
    assert exc_info.value.context == {"path": str(metrics_dir), "pattern": "iter_*.csv"}


@pytest.mark.unit
def test_load_training_metrics_malformed_rows_skipped(tmp_path: Path):
    """load_training_metrics should skip malformed rows gracefully."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    csv_file = metrics_dir / "iter_0001.csv"
    csv_content = """step,routes_processed,tokens_processed,flops,train_loss
1,100,1000,5000000,2.5
bad,data,here,oops,nope
2,200,2000,10000000,2.3
"""
    csv_file.write_text(csv_content)

    # 2. act
    result = load_training_metrics(metrics_dir)

    # 3. assert
    # should have parsed 2 valid rows, skipped the bad one
    assert len(result["train_loss"]) == 2
    assert result["train_loss"] == [2.5, 2.3]


@pytest.mark.unit
def test_load_rl_metrics_success(tmp_path: Path):
    """load_rl_metrics should parse rl metrics csv files correctly."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    csv_file = metrics_dir / "iter_0001.csv"
    csv_content = """step,reward/mean,kl/mean_kl_per_token,lr
1,0.5,0.01,0.0001
2,0.6,0.02,0.0001
"""
    csv_file.write_text(csv_content)

    # 2. act
    result = load_rl_metrics(metrics_dir)

    # 3. assert
    assert "reward/mean" in result
    assert "kl/mean_kl_per_token" in result
    assert "lr" in result
    assert len(result["reward/mean"]) == 2
    assert result["reward/mean"] == [0.5, 0.6]
    # check step metadata
    assert "reward/mean_steps" in result
    assert result["reward/mean_steps"] == [1, 2]
    assert "step" in result
    assert result["step"] == [1, 2]


@pytest.mark.unit
def test_load_rl_metrics_no_files(tmp_path: Path):
    """load_rl_metrics should raise FileIOError if no csv files."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    # 2 & 3. act & assert
    with pytest.raises(FileIOError, match="no log files") as exc_info:
        load_rl_metrics(metrics_dir)
    assert exc_info.value.code == "io.metrics_not_found"
    assert exc_info.value.context == {"path": str(metrics_dir), "pattern": "iter_*.csv"}


@pytest.mark.unit
def test_load_rl_metrics_sorts_by_step_and_removes_duplicates(tmp_path: Path):
    """load_rl_metrics should sort by step and keep last occurrence of duplicates."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    # simulate checkpoint resume: steps 1-3, then restart from step 2
    csv_file = metrics_dir / "iter_0001.csv"
    csv_content = """step,reward/mean
3,0.7
1,0.5
2,0.6
2,0.65
"""
    csv_file.write_text(csv_content)

    # 2. act
    result = load_rl_metrics(metrics_dir)

    # 3. assert
    # should be sorted and step 2 should keep last value (0.65)
    assert result["reward/mean"] == [0.5, 0.65, 0.7]
    assert result["reward/mean_steps"] == [1, 2, 3]
    assert result["step"] == [1, 2, 3]


@pytest.mark.unit
def test_load_rl_metrics_malformed_rows_skipped(tmp_path: Path):
    """load_rl_metrics should skip rows with missing or invalid step values."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    csv_file = metrics_dir / "iter_0001.csv"
    csv_content = """step,reward/mean,lr
1,0.5,0.0001
,0.6,0.0002
bad,0.7,0.0003
4,0.8,0.0004
"""
    csv_file.write_text(csv_content)

    # 2. act
    result = load_rl_metrics(metrics_dir)

    # 3. assert
    assert result["reward/mean"] == [0.5, 0.8]
    assert result["reward/mean_steps"] == [1, 4]
    assert result["step"] == [1, 4]


# --- helper factories for evaluation tests ---


def _make_metric_result(value: float, ci_lower: float, ci_upper: float) -> MetricSummary:
    """create a minimal MetricSummary for testing."""
    return MetricSummary(
        value=value,
        count=100,
        ci_low=ci_lower,
        ci_high=ci_upper,
        reliability=ReliabilityFlag(code="OK", message=""),
    )


def _make_model_statistics(
    *,
    top_k_values: dict[int, float] | None = None,
    solvability_overall: float = 0.9,
    solvability_by_group: dict[str, float] | None = None,
    label: str = "task",
) -> AnalysisReport:
    """create a minimal AnalysisReport for testing.

    args:
        top_k_values: dict mapping k -> accuracy value (e.g., {1: 0.5, 10: 0.8})
        solvability_overall: overall solvability value
        solvability_by_group: dict mapping group key -> solvability value
    """
    top_k_values = top_k_values or {1: 0.5, 10: 0.8}
    solvability_by_group = solvability_by_group or {}

    metrics = {
        f"acceptable_reconstruction_top_{k}[{label}]": _make_metric_result(v, v - 0.05, v + 0.05)
        for k, v in top_k_values.items()
    }
    metrics[f"solv_1[{label}]_rate"] = _make_metric_result(
        solvability_overall, solvability_overall - 0.03, solvability_overall + 0.03
    )
    for group, value in solvability_by_group.items():
        metrics[f"solv_{group}[{label}]_rate"] = _make_metric_result(value, value - 0.03, value + 0.03)
    return AnalysisReport(metrics=metrics)


def _create_eval_dir(
    tmp_path: Path,
    eval_name: str,
    checkpoints: list[dict],
    beam: int = 50,
    stock_name: str = "test-stock",
) -> Path:
    """create the evaluation directory structure for testing.

    args:
        tmp_path: pytest tmp_path fixture
        eval_name: name of the evaluation (e.g., "uspto_benchmark")
        checkpoints: list of dicts with keys:
            - name: checkpoint folder name
            - token_count: int
            - checkpoint_path: str
            - model_name_prefix: str
            - stats: AnalysisReport (or None to skip stats file)
            - metadata_valid: bool (default True, set False for invalid JSON)
            - metadata_keys: dict (override metadata keys, to test missing keys)

    returns:
        the run_dir path (parent of evaluations/)
    """
    run_dir = tmp_path / "run"
    results_root = run_dir / "evaluations" / "retrocast_export" / "5-results" / eval_name
    results_root.mkdir(parents=True)

    for cp in checkpoints:
        cp_dir = results_root / f"{cp['name']}-beam={beam}" / stock_name
        cp_dir.mkdir(parents=True)

        # write ariadne_metadata.json
        if cp.get("metadata_valid", True):
            metadata = cp.get(
                "metadata_keys",
                {
                    "token_count": cp["token_count"],
                    "checkpoint_path": cp["checkpoint_path"],
                    "model_name_prefix": cp["model_name_prefix"],
                    **({"task_label": cp["task_label"]} if "task_label" in cp else {}),
                },
            )
            (cp_dir / "ariadne_metadata.json").write_text(json.dumps(metadata))
        else:
            # write invalid JSON
            (cp_dir / "ariadne_metadata.json").write_text("not valid json {{{")

        # write analysis.json.gz if stats provided
        if cp.get("stats") is not None:
            stats_dict = cp["stats"].model_dump(mode="json")
            with gzip.open(cp_dir / "analysis.json.gz", "wt") as f:
                json.dump(stats_dict, f)

    return run_dir


# --- load_evaluation_snapshots tests ---


@pytest.mark.unit
def test_load_evaluation_snapshots_success(tmp_path: Path):
    """load_evaluation_snapshots should load valid checkpoints and sort by token count."""
    # 1. arrange
    stats = _make_model_statistics(top_k_values={1: 0.6, 10: 0.85})
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "checkpoint_2000",
                "token_count": 2000,
                "checkpoint_path": "/path/to/cp2000",
                "model_name_prefix": "model_2000",
                "stats": stats,
            },
            {
                "name": "checkpoint_1000",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1000",
                "model_name_prefix": "model_1000",
                "stats": stats,
            },
        ],
    )

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)

    # 3. assert
    assert len(snapshots) == 2
    # should be sorted by token_count
    assert snapshots[0].token_count == 1000
    assert snapshots[1].token_count == 2000
    # verify data loaded correctly
    assert snapshots[0].checkpoint_path == "/path/to/cp1000"
    assert snapshots[0].model_name_prefix == "model_1000"
    top_1 = snapshots[0].stats.reconstruction(top_k=1, label="task")
    assert top_1 is not None
    assert top_1.value == 0.6


@pytest.mark.unit
def test_load_evaluation_snapshots_reads_task_label(tmp_path: Path):
    """load_evaluation_snapshots should carry metric label from metadata."""
    # 1. arrange
    stats = _make_model_statistics(top_k_values={1: 0.6}, label="buyables-stock+leaf")
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "checkpoint_1000",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1000",
                "model_name_prefix": "model_1000",
                "task_label": "buyables-stock+leaf",
                "stats": stats,
            },
        ],
    )

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)
    result = extract_metric_series(snapshots, metric_type="top_k", param=1)

    # 3. assert
    assert snapshots[0].task_label == "buyables-stock+leaf"
    assert list(result.values) == [0.6]


@pytest.mark.unit
def test_load_evaluation_snapshots_infers_single_metric_label(tmp_path: Path):
    """load_evaluation_snapshots should infer label for legacy metadata."""
    # 1. arrange
    stats = _make_model_statistics(top_k_values={1: 0.6}, label="buyables-stock")
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "checkpoint_1000",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1000",
                "model_name_prefix": "model_1000",
                "stats": stats,
            },
        ],
    )

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)
    result = extract_metric_series(snapshots, metric_type="top_k", param=1)

    # 3. assert
    assert snapshots[0].task_label == "buyables-stock"
    assert list(result.values) == [0.6]


@pytest.mark.unit
def test_load_evaluation_snapshots_missing_results_dir(tmp_path: Path):
    """load_evaluation_snapshots should raise FileIOError if results dir doesn't exist."""
    # 1. arrange
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    # 2 & 3. act & assert
    with pytest.raises(FileIOError, match="evaluation results not found") as exc_info:
        load_evaluation_snapshots(run_dir, "nonexistent_eval", beam=50)
    assert exc_info.value.code == "io.evaluation_results_not_found"
    assert exc_info.value.context == {
        "path": str(run_dir / "evaluations" / "retrocast_export" / "5-results" / "nonexistent_eval"),
        "eval_name": "nonexistent_eval",
        "beam": 50,
    }


@pytest.mark.unit
def test_load_evaluation_snapshots_no_valid_snapshots(tmp_path: Path):
    """load_evaluation_snapshots should raise FileFormatError if no valid snapshots are usable."""
    # 1. arrange
    run_dir = tmp_path / "run"
    results_root = run_dir / "evaluations" / "retrocast_export" / "5-results" / "test_eval"
    results_root.mkdir(parents=True)
    # create empty checkpoint dir (no metadata files)
    (results_root / "empty_checkpoint").mkdir()

    # 2 & 3. act & assert
    with pytest.raises(FileFormatError, match="no valid snapshots found") as exc_info:
        load_evaluation_snapshots(run_dir, "test_eval", beam=50)
    assert exc_info.value.code == "io.evaluation_snapshots_invalid"
    assert exc_info.value.context == {"path": str(results_root), "eval_name": "test_eval", "beam": 50}


@pytest.mark.unit
def test_load_evaluation_snapshots_skips_missing_stats(tmp_path: Path):
    """load_evaluation_snapshots should skip checkpoints without analysis.json.gz."""
    # 1. arrange
    stats = _make_model_statistics()
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "checkpoint_with_stats",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1",
                "model_name_prefix": "model_1",
                "stats": stats,
            },
            {
                "name": "checkpoint_without_stats",
                "token_count": 2000,
                "checkpoint_path": "/path/to/cp2",
                "model_name_prefix": "model_2",
                "stats": None,  # no stats file created
            },
        ],
    )

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)

    # 3. assert
    assert len(snapshots) == 1
    assert snapshots[0].token_count == 1000


@pytest.mark.unit
def test_load_evaluation_snapshots_skips_malformed_json(tmp_path: Path):
    """load_evaluation_snapshots should skip checkpoints with invalid JSON metadata."""
    # 1. arrange
    stats = _make_model_statistics()
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "valid_checkpoint",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1",
                "model_name_prefix": "model_1",
                "stats": stats,
            },
            {
                "name": "invalid_checkpoint",
                "token_count": 2000,
                "checkpoint_path": "/path/to/cp2",
                "model_name_prefix": "model_2",
                "stats": stats,
                "metadata_valid": False,  # will write invalid JSON
            },
        ],
    )

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)

    # 3. assert
    assert len(snapshots) == 1
    assert snapshots[0].token_count == 1000


@pytest.mark.unit
def test_load_evaluation_snapshots_skips_missing_keys(tmp_path: Path):
    """load_evaluation_snapshots should skip checkpoints with missing required keys."""
    # 1. arrange
    stats = _make_model_statistics()
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "valid_checkpoint",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1",
                "model_name_prefix": "model_1",
                "stats": stats,
            },
            {
                "name": "incomplete_checkpoint",
                "token_count": 2000,
                "checkpoint_path": "/path/to/cp2",
                "model_name_prefix": "model_2",
                "stats": stats,
                "metadata_keys": {"token_count": 2000},  # missing checkpoint_path and model_name_prefix
            },
        ],
    )

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)

    # 3. assert
    assert len(snapshots) == 1
    assert snapshots[0].token_count == 1000


@pytest.mark.unit
def test_load_evaluation_snapshots_skips_validation_error(tmp_path: Path):
    """load_evaluation_snapshots should skip checkpoints with invalid stats schema."""
    # 1. arrange
    stats = _make_model_statistics()
    run_dir = _create_eval_dir(
        tmp_path,
        eval_name="test_eval",
        checkpoints=[
            {
                "name": "valid_checkpoint",
                "token_count": 1000,
                "checkpoint_path": "/path/to/cp1",
                "model_name_prefix": "model_1",
                "stats": stats,
            },
            {
                "name": "invalid_stats_checkpoint",
                "token_count": 2000,
                "checkpoint_path": "/path/to/cp2",
                "model_name_prefix": "model_2",
                "stats": stats,
            },
        ],
    )

    invalid_stats_path = (
        run_dir
        / "evaluations"
        / "retrocast_export"
        / "5-results"
        / "test_eval"
        / "invalid_stats_checkpoint-beam=50"
        / "test-stock"
        / "analysis.json.gz"
    )
    with gzip.open(invalid_stats_path, "wt") as f:
        json.dump({"metrics": {"broken": {"value": "not-a-number", "count": 1}}}, f)

    # 2. act
    snapshots = load_evaluation_snapshots(run_dir, "test_eval", beam=50)

    # 3. assert
    assert len(snapshots) == 1
    assert snapshots[0].token_count == 1000


# --- extract_metric_series tests ---


@pytest.mark.unit
def test_extract_metric_series_top_k():
    """extract_metric_series should extract top_k accuracy with correct alignment."""
    # 1. arrange
    snapshots = [
        EvalSnapshot(
            token_count=1000,
            checkpoint_path="/cp1",
            model_name_prefix="m1",
            beam_size=50,
            stats=_make_model_statistics(top_k_values={1: 0.5, 10: 0.8}),
        ),
        EvalSnapshot(
            token_count=2000,
            checkpoint_path="/cp2",
            model_name_prefix="m2",
            beam_size=50,
            stats=_make_model_statistics(top_k_values={1: 0.6, 10: 0.85}),
        ),
    ]

    # 2. act
    result = extract_metric_series(snapshots, metric_type="top_k", param=1)

    # 3. assert
    assert len(result.tokens) == 2
    assert list(result.tokens) == [1000, 2000]
    assert list(result.values) == [0.5, 0.6]
    # CI should be value +/- 0.05 per our factory (use np.allclose for float comparison)
    np.testing.assert_allclose(result.ci_lower, [0.45, 0.55])
    np.testing.assert_allclose(result.ci_upper, [0.55, 0.65])


@pytest.mark.unit
def test_extract_metric_series_solvability_overall():
    """extract_metric_series should extract overall solvability with param=None."""
    # 1. arrange
    snapshots = [
        EvalSnapshot(
            token_count=1000,
            checkpoint_path="/cp1",
            model_name_prefix="m1",
            beam_size=50,
            stats=_make_model_statistics(solvability_overall=0.9),
        ),
        EvalSnapshot(
            token_count=2000,
            checkpoint_path="/cp2",
            model_name_prefix="m2",
            beam_size=50,
            stats=_make_model_statistics(solvability_overall=0.95),
        ),
    ]

    # 2. act
    result = extract_metric_series(snapshots, metric_type="solvability", param=None)

    # 3. assert
    assert len(result.tokens) == 2
    assert list(result.values) == [0.9, 0.95]


@pytest.mark.unit
def test_extract_metric_series_solvability_by_group():
    """extract_metric_series should extract solvability by group with string key."""
    # 1. arrange
    snapshots = [
        EvalSnapshot(
            token_count=1000,
            checkpoint_path="/cp1",
            model_name_prefix="m1",
            beam_size=50,
            stats=_make_model_statistics(solvability_by_group={"3": 0.7, "5": 0.8}),
        ),
        EvalSnapshot(
            token_count=2000,
            checkpoint_path="/cp2",
            model_name_prefix="m2",
            beam_size=50,
            stats=_make_model_statistics(solvability_by_group={"3": 0.75, "5": 0.85}),
        ),
    ]

    # 2. act
    result = extract_metric_series(snapshots, metric_type="solvability", param=3)

    # 3. assert
    assert len(result.tokens) == 2
    assert list(result.values) == [0.7, 0.75]


@pytest.mark.unit
def test_extract_metric_series_top_k_missing_k():
    """extract_metric_series should skip snapshots where requested k doesn't exist."""
    # 1. arrange
    snapshots = [
        EvalSnapshot(
            token_count=1000,
            checkpoint_path="/cp1",
            model_name_prefix="m1",
            beam_size=50,
            stats=_make_model_statistics(top_k_values={1: 0.5}),  # no k=10
        ),
        EvalSnapshot(
            token_count=2000,
            checkpoint_path="/cp2",
            model_name_prefix="m2",
            beam_size=50,
            stats=_make_model_statistics(top_k_values={1: 0.6, 10: 0.85}),  # has k=10
        ),
    ]

    # 2. act
    result = extract_metric_series(snapshots, metric_type="top_k", param=10)

    # 3. assert - only the second snapshot should be included
    assert len(result.tokens) == 1
    assert result.tokens[0] == 2000
    assert result.values[0] == 0.85


@pytest.mark.unit
def test_extract_metric_series_top_k_no_param_raises():
    """extract_metric_series should raise ValueError for top_k without param."""
    # 1. arrange
    snapshots = [
        EvalSnapshot(
            token_count=1000,
            checkpoint_path="/cp1",
            model_name_prefix="m1",
            beam_size=50,
            stats=_make_model_statistics(),
        ),
    ]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="param.*required for top_k"):
        extract_metric_series(snapshots, metric_type="top_k", param=None)


@pytest.mark.unit
def test_extract_metric_series_empty_snapshots():
    """extract_metric_series should return empty arrays for empty input."""
    # 1. arrange
    snapshots: list[EvalSnapshot] = []

    # 2. act
    result = extract_metric_series(snapshots, metric_type="solvability", param=None)

    # 3. assert
    assert len(result.tokens) == 0
    assert len(result.values) == 0
    assert len(result.ci_lower) == 0
    assert len(result.ci_upper) == 0


@pytest.mark.unit
def test_extract_metric_series_returns_numpy_arrays():
    """extract_metric_series should return TimeSeriesData with numpy arrays."""
    # 1. arrange
    snapshots = [
        EvalSnapshot(
            token_count=1000,
            checkpoint_path="/cp1",
            model_name_prefix="m1",
            beam_size=50,
            stats=_make_model_statistics(),
        ),
    ]

    # 2. act
    result = extract_metric_series(snapshots, metric_type="solvability", param=None)

    # 3. assert
    assert isinstance(result, TimeSeriesData)
    assert isinstance(result.tokens, np.ndarray)
    assert isinstance(result.values, np.ndarray)
    assert isinstance(result.ci_lower, np.ndarray)
    assert isinstance(result.ci_upper, np.ndarray)
