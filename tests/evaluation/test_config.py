from pathlib import Path

import pytest
from pydantic import ValidationError

from directmultistep.evaluation.config import (
    BeamSearchConfig,
    CheckpointInfo,
    CheckpointSelectionConfig,
    EvalConfig,
    _select_closest,
    _select_interval,
)


@pytest.fixture
def mock_logbook_dir(tmp_path: Path) -> Path:
    """creates a mock logbook directory with checkpoints for testing."""
    logbook_dir = tmp_path / "dms-v2-test-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    # create some checkpoint directories with the 'tokens_' naming
    (checkpoints_dir / "tokens_1000").mkdir()
    (checkpoints_dir / "tokens_2000").mkdir()
    (checkpoints_dir / "tokens_3000").mkdir()
    (checkpoints_dir / "not_a_checkpoint").mkdir()  # should be ignored

    # create a dummy training config
    (logbook_dir / "config.yaml").touch()

    return logbook_dir


@pytest.fixture
def mock_logbook_dir_many_checkpoints(tmp_path: Path) -> Path:
    """creates a mock logbook directory with realistic checkpoint token counts.

    simulates checkpoints saved at ~100M token intervals with natural variation,
    similar to real training runs where checkpoints don't land on exact round numbers.
    """
    logbook_dir = tmp_path / "dms-v2-realistic-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    # realistic token counts (similar to actual training data)
    # roughly every 100M tokens with natural variation
    token_counts = [
        100_006_612,  # ~0.1B
        200_021_544,  # ~0.2B
        300_409_201,  # ~0.3B
        400_183_673,  # ~0.4B
        500_249_748,  # ~0.5B
        600_060_645,  # ~0.6B
        700_196_787,  # ~0.7B
        800_257_422,  # ~0.8B
        900_445_848,  # ~0.9B
        1_000_148_934,  # ~1.0B
        1_100_367_910,  # ~1.1B
        1_200_228_556,  # ~1.2B
        1_300_223_928,  # ~1.3B
        1_400_158_836,  # ~1.4B
        1_500_035_929,  # ~1.5B
        1_600_035_340,  # ~1.6B
        1_700_410_457,  # ~1.7B
        1_800_281_115,  # ~1.8B
        1_900_291_558,  # ~1.9B
        2_000_260_358,  # ~2.0B
    ]

    for tokens in token_counts:
        (checkpoints_dir / f"tokens_{tokens}").mkdir()

    (checkpoints_dir / "not_a_checkpoint").mkdir()  # should be ignored
    (logbook_dir / "config.yaml").touch()

    return logbook_dir


@pytest.fixture
def mock_benchmark_file(tmp_path: Path) -> Path:
    """creates a mock benchmark file."""
    benchmark_file = tmp_path / "benchmark.json.gz"
    benchmark_file.touch()
    return benchmark_file


@pytest.fixture
def mock_stock_file(tmp_path: Path) -> Path:
    """creates a mock stock file."""
    stock_file = tmp_path / "stock.txt"
    stock_file.touch()
    return stock_file


# --- BeamSearchConfig tests ---


@pytest.mark.unit
def test_beam_search_config_valid():
    # 1. arrange
    config_dict = {"beam_size": 10, "max_new_tokens": 100, "length_penalty": 0.8}

    # 2. act
    config = BeamSearchConfig.model_validate(config_dict)

    # 3. assert
    assert config.beam_size == 10
    assert config.max_new_tokens == 100
    assert config.length_penalty == 0.8


@pytest.mark.unit
def test_beam_search_config_default_length_penalty():
    # 1. arrange
    config_dict = {"beam_size": 5, "max_new_tokens": 50}

    # 2. act
    config = BeamSearchConfig.model_validate(config_dict)

    # 3. assert
    assert config.length_penalty == 0.5  # default value


@pytest.mark.unit
def test_beam_search_config_invalid_beam_size():
    # 1. arrange
    bad_config = {"beam_size": 0, "max_new_tokens": 100}

    # 2. act & 3. assert
    with pytest.raises(ValidationError):
        BeamSearchConfig.model_validate(bad_config)


@pytest.mark.unit
def test_beam_search_config_invalid_max_new_tokens():
    # 1. arrange
    bad_config = {"beam_size": 5, "max_new_tokens": -10}

    # 2. act & 3. assert
    with pytest.raises(ValidationError):
        BeamSearchConfig.model_validate(bad_config)


# --- CheckpointSelectionConfig tests ---


@pytest.mark.unit
def test_checkpoint_selection_config_mode_specific_requires_tokens():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'specific' requires a non-empty list for 'tokens'"):
        CheckpointSelectionConfig(mode="specific")


@pytest.mark.unit
def test_checkpoint_selection_config_mode_sweep_requires_every_n():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'sweep' requires a positive integer for 'every_n'"):
        CheckpointSelectionConfig(mode="sweep")


@pytest.mark.unit
def test_checkpoint_selection_config_mode_closest_requires_tokens():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'closest' requires a non-empty list for 'tokens'"):
        CheckpointSelectionConfig(mode="closest")


@pytest.mark.unit
def test_checkpoint_selection_config_mode_interval_requires_token_interval():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'interval' requires 'token_interval'"):
        CheckpointSelectionConfig(mode="interval")


@pytest.mark.unit
def test_checkpoint_selection_config_valid_modes():
    # 1. arrange & 2. act & 3. assert
    assert CheckpointSelectionConfig(mode="specific", tokens=[1000])
    assert CheckpointSelectionConfig(mode="closest", tokens=[1000])
    assert CheckpointSelectionConfig(mode="sweep", every_n=2)
    assert CheckpointSelectionConfig(mode="latest")
    assert CheckpointSelectionConfig(mode="interval", token_interval=1000)
    assert CheckpointSelectionConfig(mode="interval", token_interval=0.25e9)  # float interval


@pytest.mark.unit
def test_checkpoint_selection_config_default_mode_is_latest():
    # 1. arrange & 2. act
    config = CheckpointSelectionConfig()

    # 3. assert
    assert config.mode == "latest"


# --- CheckpointInfo tests ---


@pytest.mark.unit
def test_checkpoint_info_creation():
    # 1. arrange
    path = Path("/some/path/tokens_5000")

    # 2. act
    info = CheckpointInfo(path=path, tokens=5000)

    # 3. assert
    assert info.path == path
    assert info.tokens == 5000


# --- _select_interval tests ---


@pytest.mark.unit
def test_select_interval_empty_input():
    # 1. arrange
    available: list[CheckpointInfo] = []

    # 2. act
    result = _select_interval(available, interval=1000)

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_select_interval_snaps_to_grid():
    # 1. arrange - checkpoints at ~100M intervals with natural variation
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_200021544"), tokens=200_021_544),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_400183673"), tokens=400_183_673),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
    ]

    # 2. act - select with 200M interval (grid: 200M, 400M)
    result = _select_interval(available, interval=200_000_000)

    # 3. assert - should snap to closest checkpoints at grid points
    assert len(result) == 2
    # grid point 200M -> closest is 200_021_544
    # grid point 400M -> closest is 400_183_673
    assert result[0].tokens == 200_021_544
    assert result[1].tokens == 400_183_673


@pytest.mark.unit
def test_select_interval_deduplicates_when_multiple_grid_points_snap_to_same_checkpoint():
    # 1. arrange - sparse checkpoints where multiple grid points snap to same one
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - grid at 100M intervals would have points at 100M, 200M, 300M, 400M, 500M
    # but 200M, 300M, 400M all snap to either 100M or 500M
    result = _select_interval(available, interval=100_000_000)

    # 3. assert - should deduplicate
    assert len(result) == 2
    assert result[0].tokens == 100_000_000
    assert result[1].tokens == 500_000_000


@pytest.mark.unit
def test_select_interval_with_float_interval():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_250000000"), tokens=250_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_750000000"), tokens=750_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_1000000000"), tokens=1_000_000_000),
    ]

    # 2. act - use float interval 0.25B
    result = _select_interval(available, interval=0.25e9)

    # 3. assert - should select all checkpoints as they align with 0.25B grid
    assert len(result) == 4
    assert [ci.tokens for ci in result] == [250_000_000, 500_000_000, 750_000_000, 1_000_000_000]


@pytest.mark.unit
def test_select_interval_large_interval_exceeds_max_tokens():
    # 1. arrange - checkpoints up to 500M
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - interval of 1B means first grid point is 1B, which is > max tokens
    # but 10% buffer allows 500M to be selected as closest to 1B grid point
    result = _select_interval(available, interval=1_000_000_000)

    # 3. assert - should return empty since no grid points within range
    # (1B grid point is outside 500M + 10% = 550M)
    assert len(result) == 0


@pytest.mark.unit
def test_select_interval_buffer_allows_slightly_off_grid_final_checkpoint():
    # 1. arrange - checkpoint at 950M, close to 1B grid point
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_950000000"), tokens=950_000_000),
    ]

    # 2. act - 500M interval, grid points at 500M, 1B
    # 1B is within 10% buffer of 950M max (950M + 50M = 1B)
    result = _select_interval(available, interval=500_000_000)

    # 3. assert
    assert len(result) == 2
    assert result[0].tokens == 500_000_000
    assert result[1].tokens == 950_000_000  # closest to 1B grid point


@pytest.mark.unit
def test_select_interval_returns_sorted_by_tokens():
    # 1. arrange - note: _select_interval assumes pre-sorted input (done by _filter_checkpoints)
    # but we verify output is always sorted regardless
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_300000000"), tokens=300_000_000),
    ]

    # 2. act
    result = _select_interval(available, interval=100_000_000)

    # 3. assert - output should be sorted ascending
    assert [ci.tokens for ci in result] == [100_000_000, 200_000_000, 300_000_000]


# --- _select_closest tests ---


@pytest.mark.unit
def test_select_closest_empty_input():
    # 1. arrange
    available: list[CheckpointInfo] = []

    # 2. act
    result = _select_closest(available, targets=[1000, 2000])

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_select_closest_finds_nearest_neighbors():
    # 1. arrange - checkpoints at realistic token counts
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_200021544"), tokens=200_021_544),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_400183673"), tokens=400_183_673),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
    ]

    # 2. act - request targets that don't exist exactly
    result = _select_closest(available, targets=[100_000_000, 250_000_000, 500_000_000])

    # 3. assert - should snap to nearest neighbors
    assert len(result) == 3
    # 100M target -> 100_006_612 (closest)
    assert result[0].tokens == 100_006_612
    # 250M target -> 200_021_544 or 300_409_201? 250M is closer to 200M (50M diff) than 300M (50.4M diff)
    assert result[1].tokens == 200_021_544
    # 500M target -> 500_249_748
    assert result[2].tokens == 500_249_748


@pytest.mark.unit
def test_select_closest_deduplicates_when_targets_snap_to_same_checkpoint():
    # 1. arrange - sparse checkpoints
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - targets 150M and 200M both closer to 100M than 500M
    result = _select_closest(available, targets=[150_000_000, 200_000_000, 450_000_000])

    # 3. assert - should deduplicate: 150M->100M, 200M->100M, 450M->500M
    assert len(result) == 2
    assert result[0].tokens == 100_000_000
    assert result[1].tokens == 500_000_000


@pytest.mark.unit
def test_select_closest_returns_sorted_output():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_300000000"), tokens=300_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - targets in non-sorted order
    result = _select_closest(available, targets=[500_000_000, 100_000_000, 300_000_000])

    # 3. assert - output always sorted ascending by tokens
    assert [ci.tokens for ci in result] == [100_000_000, 300_000_000, 500_000_000]


@pytest.mark.unit
def test_select_closest_with_exact_match():
    # 1. arrange - target matches checkpoint exactly
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_300000000"), tokens=300_000_000),
    ]

    # 2. act
    result = _select_closest(available, targets=[200_000_000])

    # 3. assert - exact match should work
    assert len(result) == 1
    assert result[0].tokens == 200_000_000


@pytest.mark.unit
def test_select_closest_with_target_beyond_max():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
    ]

    # 2. act - target far beyond available checkpoints
    result = _select_closest(available, targets=[1_000_000_000])

    # 3. assert - should snap to the closest (last) checkpoint
    assert len(result) == 1
    assert result[0].tokens == 200_000_000


@pytest.mark.unit
def test_select_closest_with_target_before_min():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
    ]

    # 2. act - target before any available checkpoint
    result = _select_closest(available, targets=[50_000_000])

    # 3. assert - should snap to the closest (first) checkpoint
    assert len(result) == 1
    assert result[0].tokens == 100_000_000


@pytest.mark.unit
def test_select_closest_snaps_round_numbers_to_realistic_checkpoints():
    """the primary use case: use human-friendly round numbers like 1e9, 2e9
    that snap to actual checkpoints like tokens_1000148934, tokens_2000260358.
    """
    # 1. arrange - realistic checkpoint token counts (never exact round numbers)
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
        CheckpointInfo(path=Path("/ckpt/tokens_2000260358"), tokens=2_000_260_358),
        CheckpointInfo(path=Path("/ckpt/tokens_3000293069"), tokens=3_000_293_069),
    ]

    # 2. act - user specifies nice round numbers
    result = _select_closest(available, targets=[int(1e9), int(2e9), int(3e9)])

    # 3. assert - snaps to actual checkpoints
    assert len(result) == 3
    assert result[0].tokens == 1_000_148_934  # 1e9 -> tokens_1000148934
    assert result[1].tokens == 2_000_260_358  # 2e9 -> tokens_2000260358
    assert result[2].tokens == 3_000_293_069  # 3e9 -> tokens_3000293069


# --- EvalConfig tests ---


@pytest.mark.unit
def test_eval_config_valid(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config_dict = {
        "logbook_dir": str(mock_logbook_dir),
        "model_name_prefix": "dms-test",
        "eval_name_prefix": "bench-v1",
        "benchmark_path": str(mock_benchmark_file),
        "stock_path": str(mock_stock_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert
    assert config.logbook_dir == mock_logbook_dir
    assert config.model_name_prefix == "dms-test"
    assert config.eval_name_prefix == "bench-v1"


@pytest.mark.unit
def test_eval_config_fails_on_missing_logbook_dir(tmp_path: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config_dict = {
        "logbook_dir": str(tmp_path / "non_existent_run"),
        "model_name_prefix": "dms-test",
        "eval_name_prefix": "bench-v1",
        "benchmark_path": str(mock_benchmark_file),
        "stock_path": str(mock_stock_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act & 3. assert
    with pytest.raises(ValidationError, match="logbook_dir does not exist"):
        EvalConfig.model_validate(config_dict)


@pytest.mark.unit
def test_eval_name_property(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="mkt-cnv-160",
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    eval_name = config.eval_name

    # 3. assert
    assert eval_name == "mkt-cnv-160-prompt=T"  # default prompt_mode is T


@pytest.mark.unit
def test_output_dir_property(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    output_dir = config.output_dir

    # 3. assert
    assert output_dir == mock_logbook_dir / "evaluations" / "bench-v1-prompt=T"


@pytest.mark.unit
def test_retrocast_export_root_property(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    rc_root = config.retrocast_export_root

    # 3. assert
    assert rc_root == mock_logbook_dir / "evaluations" / "bench-v1-prompt=T" / "retrocast_export"


@pytest.mark.unit
def test_model_config_path_property(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    model_config_path = config.model_config_path

    # 3. assert
    assert model_config_path == mock_logbook_dir / "config.yaml"


# --- resolve_checkpoints tests ---


@pytest.mark.unit
def test_resolve_checkpoints_latest_mode(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest"),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 1
    assert resolved[0].tokens == 3000
    assert resolved[0].path.name == "tokens_3000"


@pytest.mark.unit
def test_resolve_checkpoints_specific_mode(mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="specific", tokens=[1000, 3000, 9999]),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 2  # 9999 doesn't exist
    assert {ci.tokens for ci in resolved} == {1000, 3000}
    assert resolved[0].tokens == 1000  # sorted
    assert resolved[1].tokens == 3000


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_sweep_mode(
    mock_logbook_dir: Path, mock_benchmark_file: Path, mock_stock_file: Path, reverse_checkpoints: bool
):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="sweep", every_n=2, reverse=reverse_checkpoints),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    # checkpoints are 1000, 2000, 3000. every_n=2 should pick 1000 and 3000.
    assert len(resolved) == 2
    if reverse_checkpoints:
        assert resolved[0].tokens == 3000
        assert resolved[1].tokens == 1000
    else:
        assert resolved[0].tokens == 1000
        assert resolved[1].tokens == 3000


@pytest.mark.unit
def test_resolve_checkpoints_fails_on_missing_checkpoints_dir(
    tmp_path: Path, mock_benchmark_file: Path, mock_stock_file: Path
):
    # 1. arrange
    logbook_dir = tmp_path / "run_with_no_checkpoints"
    logbook_dir.mkdir()

    config = EvalConfig(
        logbook_dir=logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=1, max_new_tokens=1),
    )

    # 2. act & 3. assert
    with pytest.raises(FileNotFoundError, match="checkpoints directory not found"):
        config.resolve_checkpoints()


@pytest.mark.unit
def test_resolve_checkpoints_fails_on_empty_checkpoints_dir(
    tmp_path: Path, mock_benchmark_file: Path, mock_stock_file: Path
):
    # 1. arrange
    logbook_dir = tmp_path / "run_with_empty_checkpoints"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    config = EvalConfig(
        logbook_dir=logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=1, max_new_tokens=1),
    )

    # 2. act & 3. assert
    with pytest.raises(FileNotFoundError, match="no checkpoints found"):
        config.resolve_checkpoints()


@pytest.mark.unit
def test_resolve_checkpoints_interval_mode(
    mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path, mock_stock_file: Path
):
    # 1. arrange - use 500M interval on checkpoints from ~100M to ~2B
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="interval", token_interval=500_000_000),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points: 500M, 1B, 1.5B, 2B
    # should snap to closest checkpoints
    assert len(resolved) == 4
    # ~500M -> 500_249_748
    assert resolved[0].tokens == 500_249_748
    # ~1B -> 1_000_148_934
    assert resolved[1].tokens == 1_000_148_934
    # ~1.5B -> 1_500_035_929
    assert resolved[2].tokens == 1_500_035_929
    # ~2B -> 2_000_260_358
    assert resolved[3].tokens == 2_000_260_358


@pytest.mark.unit
def test_resolve_checkpoints_interval_mode_with_float_interval(
    mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path, mock_stock_file: Path
):
    # 1. arrange - use 0.25B (250M) interval expressed as float
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="interval", token_interval=0.25e9),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points: 250M, 500M, 750M, 1B, 1.25B, 1.5B, 1.75B, 2B
    # should have 8 checkpoints snapped to these grid points
    assert len(resolved) == 8


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_interval_mode_with_reverse(
    mock_logbook_dir_many_checkpoints: Path,
    mock_benchmark_file: Path,
    mock_stock_file: Path,
    reverse_checkpoints: bool,
):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(
            mode="interval", token_interval=1_000_000_000, reverse=reverse_checkpoints
        ),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points: 1B, 2B
    assert len(resolved) == 2
    if reverse_checkpoints:
        assert resolved[0].tokens == 2_000_260_358  # ~2B first when reversed
        assert resolved[1].tokens == 1_000_148_934  # ~1B second
    else:
        assert resolved[0].tokens == 1_000_148_934  # ~1B first
        assert resolved[1].tokens == 2_000_260_358  # ~2B second


@pytest.mark.unit
def test_resolve_checkpoints_closest_mode(
    mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path, mock_stock_file: Path
):
    # 1. arrange - request checkpoints near 500M, 1B, 1.5B (but not exact)
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="closest", tokens=[500_000_000, 1_000_000_000, 1_500_000_000]),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - should snap to nearest checkpoints
    assert len(resolved) == 3
    # ~500M -> 500_249_748
    assert resolved[0].tokens == 500_249_748
    # ~1B -> 1_000_148_934
    assert resolved[1].tokens == 1_000_148_934
    # ~1.5B -> 1_500_035_929
    assert resolved[2].tokens == 1_500_035_929


@pytest.mark.unit
def test_resolve_checkpoints_closest_mode_vs_specific_mode(
    mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path, mock_stock_file: Path
):
    """demonstrates the key difference between 'closest' and 'specific' modes.

    - specific: requires exact token match, ignores non-existent targets
    - closest: finds nearest neighbor for each target, always returns something
    """
    # 1. arrange - request a token count that doesn't exist exactly
    non_existent_target = [500_000_000]  # actual checkpoint is at 500_249_748

    specific_config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="specific", tokens=non_existent_target),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    closest_config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="closest", tokens=non_existent_target),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    specific_resolved = specific_config.resolve_checkpoints()
    closest_resolved = closest_config.resolve_checkpoints()

    # 3. assert
    # specific mode: no exact match -> empty result
    assert len(specific_resolved) == 0

    # closest mode: snaps to nearest -> finds 500_249_748
    assert len(closest_resolved) == 1
    assert closest_resolved[0].tokens == 500_249_748


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_closest_mode_with_reverse(
    mock_logbook_dir_many_checkpoints: Path,
    mock_benchmark_file: Path,
    mock_stock_file: Path,
    reverse_checkpoints: bool,
):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(
            mode="closest", tokens=[500_000_000, 1_500_000_000], reverse=reverse_checkpoints
        ),
        benchmark_path=mock_benchmark_file,
        stock_path=mock_stock_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 2
    if reverse_checkpoints:
        assert resolved[0].tokens == 1_500_035_929  # ~1.5B first when reversed
        assert resolved[1].tokens == 500_249_748  # ~500M second
    else:
        assert resolved[0].tokens == 500_249_748  # ~500M first
        assert resolved[1].tokens == 1_500_035_929  # ~1.5B second
