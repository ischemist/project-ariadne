from pathlib import Path

import pytest
from pydantic import ValidationError

from directmultistep.evaluation.config import (
    BeamSearchConfig,
    CheckpointSelectionConfig,
    EvalConfig,
)


@pytest.fixture
def mock_logbook_dir(tmp_path: Path) -> Path:
    """creates a mock logbook directory with checkpoints for testing."""
    logbook_dir = tmp_path / "dms-v2-test-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    # create some checkpoint directories with the new 'tokens_' naming
    (checkpoints_dir / "tokens_1000").mkdir()
    (checkpoints_dir / "tokens_2000").mkdir()
    (checkpoints_dir / "tokens_3000").mkdir()
    (checkpoints_dir / "not_a_checkpoint").mkdir()  # should be ignored

    # create a dummy training config
    (logbook_dir / "config.yaml").touch()

    return logbook_dir


def test_beam_search_config_valid():
    # 1. arrange
    config_dict = {"beam_size": 10, "max_new_tokens": 100, "length_penalty": 0.8}

    # 2. act
    config = BeamSearchConfig.model_validate(config_dict)

    # 3. assert
    assert config.beam_size == 10
    assert config.max_new_tokens == 100
    assert config.length_penalty == 0.8


def test_beam_search_config_invalid():
    # 1. arrange
    bad_config = {"beam_size": 0, "max_new_tokens": -10, "length_penalty": 0.8}

    # 2. act & 3. assert
    with pytest.raises(ValidationError):
        BeamSearchConfig.model_validate(bad_config)


@pytest.mark.unit
def test_checkpoint_selection_config_validation():
    # 1. arrange
    # mode 'specific' requires tokens
    with pytest.raises(ValidationError, match="mode 'specific' requires a non-empty list for 'tokens'"):
        CheckpointSelectionConfig(mode="specific")

    # mode 'sweep' requires every_n
    with pytest.raises(ValidationError, match="mode 'sweep' requires a positive integer for 'every_n'"):
        CheckpointSelectionConfig(mode="sweep")

    # these should be valid
    assert CheckpointSelectionConfig(mode="specific", tokens=[1000])
    assert CheckpointSelectionConfig(mode="sweep", every_n=2)
    assert CheckpointSelectionConfig(mode="latest")


@pytest.mark.unit
def test_resolve_checkpoints_latest_mode(mock_logbook_dir: Path, tmp_path: Path):
    # 1. arrange
    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    benchmark_file.touch()

    config_dict = {
        "logbook_dir": str(mock_logbook_dir),
        "eval_name": "test_latest",
        "checkpoints": {"mode": "latest"},
        "benchmark_path": str(benchmark_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert
    resolved = config.resolve_checkpoints()
    assert len(resolved) == 1
    assert resolved[0].tokens == 3000
    assert resolved[0].path.name == "tokens_3000"


@pytest.mark.unit
def test_resolve_checkpoints_specific_mode(mock_logbook_dir: Path, tmp_path: Path):
    # 1. arrange
    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    benchmark_file.touch()

    config_dict = {
        "logbook_dir": str(mock_logbook_dir),
        "eval_name": "test_specific",
        "checkpoints": {"mode": "specific", "tokens": [1000, 3000, 9999]},  # 9999 doesn't exist
        "benchmark_path": str(benchmark_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)
    resolved = config.resolve_checkpoints()

    assert len(resolved) == 2
    assert {ci.tokens for ci in resolved} == {1000, 3000}
    assert resolved[0].tokens == 1000  # check they are sorted
    assert resolved[1].tokens == 3000


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_sweep_mode(mock_logbook_dir: Path, tmp_path: Path, reverse_checkpoints: bool):
    # 1. arrange
    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    benchmark_file.touch()
    config_dict = {
        "logbook_dir": str(mock_logbook_dir),
        "eval_name": "test_sweep",
        "checkpoints": {"mode": "sweep", "every_n": 2},
        "benchmark_path": str(benchmark_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)
    config.checkpoints.reverse = reverse_checkpoints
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
def test_eval_config_fails_on_missing_logbook_dir(tmp_path: Path):
    # 1. arrange
    config_dict = {
        "logbook_dir": str(tmp_path / "non_existent_run"),  # this dir doesn't exist
        "eval_name": "wont_work",
        "benchmark_path": str(tmp_path / "bench.sexpr.gz"),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }
    (tmp_path / "bench.sexpr.gz").touch()

    # 2. act & 3. assert
    with pytest.raises(ValidationError, match="logbook_dir does not exist"):
        EvalConfig.model_validate(config_dict)


@pytest.mark.unit
def test_resolve_checkpoints_fails_on_missing_checkpoints_dir(tmp_path: Path):
    # 1. arrange
    logbook_dir = tmp_path / "run_with_no_checkpoints"
    logbook_dir.mkdir()
    config = EvalConfig(
        logbook_dir=logbook_dir,
        eval_name="test",
        benchmark_path=__file__,  # dummy path
        beam_search=BeamSearchConfig(beam_size=1, max_new_tokens=1),
    )
    # 2. act & 3. assert
    with pytest.raises(FileNotFoundError, match="checkpoints directory not found"):
        config.resolve_checkpoints()
