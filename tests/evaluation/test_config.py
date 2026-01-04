from pathlib import Path

import pytest
from pydantic import ValidationError

from directmultistep.evaluation.config import (
    BeamSearchConfig,
    CheckpointInfo,
    CheckpointSelectionConfig,
    EvalConfig,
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
def test_checkpoint_selection_config_valid_modes():
    # 1. arrange & 2. act & 3. assert
    assert CheckpointSelectionConfig(mode="specific", tokens=[1000])
    assert CheckpointSelectionConfig(mode="sweep", every_n=2)
    assert CheckpointSelectionConfig(mode="latest")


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
