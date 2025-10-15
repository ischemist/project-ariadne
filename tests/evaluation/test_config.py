from pathlib import Path

import pytest
from pydantic import ValidationError

from directmultistep.evaluation.config import BeamSearchConfig, EvalConfig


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


def test_eval_config_valid_with_specific_checkpoint(tmp_path: Path):
    # 1. arrange: create a realistic mock directory structure
    training_run_dir = tmp_path / "dms-v2-test-run"
    checkpoints_dir = training_run_dir / "training" / "checkpoints"
    specific_checkpoint = checkpoints_dir / "step_12345"
    specific_checkpoint.mkdir(parents=True)

    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    benchmark_file.touch()

    (training_run_dir / "config.yaml").touch()  # needed for model_config_path property

    config_dict = {
        "training_run_dir": str(training_run_dir),
        "eval_name": "test_run_specific_ckpt",
        "checkpoint_step": 12345,
        "benchmark_path": str(benchmark_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert: check both direct and derived properties
    assert config.eval_name == "test_run_specific_ckpt"
    assert config.output_dir == training_run_dir / "evaluations" / "test_run_specific_ckpt"
    assert config.results_path == config.output_dir / "results.jsonl"
    assert config.metrics_path == config.output_dir / "metrics.json"
    assert config.model_config_path == training_run_dir / "config.yaml"
    assert config.checkpoint_path == specific_checkpoint
    assert config.beam_search.length_penalty == 0.5  # check default


def test_eval_config_resolves_latest_checkpoint(tmp_path: Path):
    # 1. arrange
    training_run_dir = tmp_path / "dms-v2-test-run"
    checkpoints_dir = training_run_dir / "training" / "checkpoints"
    (checkpoints_dir / "step_100").mkdir(parents=True)
    latest_checkpoint_dir = checkpoints_dir / "step_200"  # this is the latest
    latest_checkpoint_dir.mkdir()

    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    benchmark_file.touch()

    config_dict = {
        "training_run_dir": str(training_run_dir),
        "eval_name": "test_run_latest_ckpt",
        "checkpoint_step": "latest",  # explicitly test this feature
        "benchmark_path": str(benchmark_file),
        "beam_search": {"beam_size": 10, "max_new_tokens": 100},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert
    assert config.checkpoint_step == "latest"
    # verify the property correctly found the directory with the highest step number
    assert config.checkpoint_path == latest_checkpoint_dir


def test_eval_config_fails_on_missing_dir(tmp_path: Path):
    # 1. arrange
    config_dict = {
        "training_run_dir": str(tmp_path / "non_existent_run"),  # this dir doesn't exist
        "eval_name": "wont_work",
        "benchmark_path": str(tmp_path / "bench.sexpr.gz"),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }
    (tmp_path / "bench.sexpr.gz").touch()

    # 2. act & 3. assert
    with pytest.raises(ValidationError, match="training_run_dir does not exist"):
        EvalConfig.model_validate(config_dict)
