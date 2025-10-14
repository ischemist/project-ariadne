from pathlib import Path

import pytest
from pydantic import ValidationError

from directmultistep.evaluation.config import BeamSearchConfig, EvalConfig
from directmultistep.model.config import ModelConfig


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


def test_eval_config_valid(tmp_path: Path):
    # 1. arrange
    (tmp_path / "bench.jsonl").touch()  # <--- FIX: create the file
    (tmp_path / "stock.smi").touch()  # <--- FIX: create the file
    model_conf = ModelConfig(vocab_dim=10, hid_dim=16, n_layers=2, n_heads=2, ff_mult=4)
    config_dict = {
        "run_name": "test_run",
        "checkpoint_path": str(tmp_path / "ckpt"),
        "model": model_conf.model_dump(),
        "benchmark_path": str(tmp_path / "bench.jsonl"),
        "stock_path": str(tmp_path / "stock.smi"),
        "output_dir": str(tmp_path / "output"),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50, "length_penalty": 0.5},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert
    assert config.run_name == "test_run"
    assert config.results_path == tmp_path / "output/test_run_results.jsonl"
    assert config.metrics_path == tmp_path / "output/test_run_metrics.json"
    assert config.beam_search.beam_size == 5


def test_eval_config_missing_optional_fields(tmp_path: Path):
    # 1. arrange
    (tmp_path / "bench.jsonl").touch()
    model_conf = ModelConfig(vocab_dim=10, hid_dim=16, n_layers=2, n_heads=2, ff_mult=4)
    config_dict = {
        "run_name": "test_run_no_stock",
        "checkpoint_path": str(tmp_path / "ckpt"),
        "model": model_conf.model_dump(),
        "benchmark_path": str(tmp_path / "bench.jsonl"),
        "output_dir": str(tmp_path / "output"),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},  # penalty is optional
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert
    assert config.stock_path is None
    assert config.beam_search.length_penalty == 0.5  # default value
