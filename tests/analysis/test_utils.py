"""unit tests for analysis utility functions.

tests follow AAA pattern and focus on pure function behavior.
"""

from pathlib import Path

import pytest

from directmultistep.analysis.utils import (
    compute_ema,
    compute_sma,
    load_rl_metrics,
    load_training_metrics,
)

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
    """load_training_metrics should raise FileNotFoundError if no csv files."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    # 2 & 3. act & assert
    with pytest.raises(FileNotFoundError, match="no log files"):
        load_training_metrics(metrics_dir)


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
    """load_rl_metrics should raise FileNotFoundError if no csv files."""
    # 1. arrange
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    # 2 & 3. act & assert
    with pytest.raises(FileNotFoundError, match="no log files"):
        load_rl_metrics(metrics_dir)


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
