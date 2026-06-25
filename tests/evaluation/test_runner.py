"""
tests for icariadne.evaluation.runner module.

the Evaluator class is primarily an orchestrator that delegates to retrocast.
since retrocast is a well-tested library, we only test that the Evaluator
correctly sets up its internal state and directory structure.
"""

from pathlib import Path

import pytest
import retrocast.io
import yaml
from retrocast import Benchmark, StockTerminationConstraint, Target
from retrocast.chem import get_inchi_key
from retrocast.typing import SmilesStr

from icariadne.evaluation.config import BeamSearchConfig, EvalConfig
from icariadne.evaluation.runner import Evaluator
from icariadne.model.config import ModelConfig


@pytest.fixture
def mock_eval_setup(tmp_path: Path) -> tuple[EvalConfig, Path, int]:
    """
    creates a valid EvalConfig and the mock directory structure it expects.
    returns (config, checkpoint_path, token_count).
    """
    # 1. create mock directory structure
    logbook_dir = tmp_path / "dms-v2-test-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoint_path = checkpoints_dir / "tokens_1000"
    checkpoint_path.mkdir(parents=True)

    # 2. create the training config file that the evaluator will read
    model_conf = ModelConfig(vocab_dim=10, hid_dim=16, n_layers=1, n_heads=2, ff_mult=4)
    training_config_content = {"model": model_conf.model_dump(mode="json")}
    with open(logbook_dir / "config.yaml", "w") as f:
        yaml.safe_dump(training_config_content, f)

    # 3. create the benchmark file and conventionally located stock file
    benchmark_dir = tmp_path / "1-benchmarks" / "definitions"
    stocks_dir = tmp_path / "1-benchmarks" / "stocks"
    benchmark_dir.mkdir(parents=True)
    stocks_dir.mkdir(parents=True)
    benchmark_file = benchmark_dir / "benchmark.json.gz"
    retrocast.io.save_json_gz(["CCO"], stocks_dir / "buyables-stock.csv.gz")
    retrocast.io.save_benchmark(
        Benchmark(
            name="benchmark",
            targets={
                "target-1": Target(
                    id="target-1",
                    smiles=SmilesStr("CCO"),
                    inchikey=get_inchi_key("CCO"),
                    acceptable_routes=[],
                )
            },
            default_constraints=[StockTerminationConstraint(stock="buyables-stock")],
        ),
        benchmark_file,
    )

    # 4. create the evaluation config
    config = EvalConfig(
        logbook_dir=logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=benchmark_file,
        beam_search=BeamSearchConfig(beam_size=3, max_new_tokens=10),
    )

    return config, checkpoint_path, 1000


@pytest.mark.contract
def test_evaluator_init_creates_directory_structure(mock_eval_setup: tuple[EvalConfig, Path, int]):
    # 1. arrange
    config, checkpoint_path, token_count = mock_eval_setup

    # 2. act
    evaluator = Evaluator(
        config=config,
        checkpoint_path=checkpoint_path,
        token_count=token_count,
        device="cpu",
    )

    # 3. assert - directory structure created
    assert evaluator.dirs["raw"].exists()
    assert evaluator.dirs["processed"].exists()
    assert evaluator._score_dir(config.benchmark_path).name == "score=benchmark"
    assert evaluator._results_dir(config.benchmark_path).name == "score=benchmark"

    # assert - all dirs are under the retrocast export root
    for name, path in evaluator.dirs.items():
        if name != "benchmarks":  # benchmarks is the input path
            assert config.retrocast_export_root in path.parents or path == config.retrocast_export_root


@pytest.mark.contract
def test_evaluator_init_loads_model_config(mock_eval_setup: tuple[EvalConfig, Path, int]):
    # 1. arrange
    config, checkpoint_path, token_count = mock_eval_setup

    # 2. act
    evaluator = Evaluator(
        config=config,
        checkpoint_path=checkpoint_path,
        token_count=token_count,
        device="cpu",
    )

    # 3. assert - model config loaded correctly
    assert isinstance(evaluator.model_config, ModelConfig)
    assert evaluator.model_config.vocab_dim == 10
    assert evaluator.model_config.hid_dim == 16
    assert evaluator.model_config.n_layers == 1


@pytest.mark.contract
def test_evaluator_init_sets_retrocast_model_name(mock_eval_setup: tuple[EvalConfig, Path, int]):
    # 1. arrange
    config, checkpoint_path, token_count = mock_eval_setup

    # 2. act
    evaluator = Evaluator(
        config=config,
        checkpoint_path=checkpoint_path,
        token_count=token_count,
        device="cpu",
    )

    # 3. assert - model name formatted correctly
    # token_count=1000 should format to "1K" and include beam size in the export name
    assert evaluator.retrocast_model_name == config.model_name(token_count)


@pytest.mark.contract
def test_evaluator_init_stores_config_and_paths(mock_eval_setup: tuple[EvalConfig, Path, int]):
    # 1. arrange
    config, checkpoint_path, token_count = mock_eval_setup

    # 2. act
    evaluator = Evaluator(
        config=config,
        checkpoint_path=checkpoint_path,
        token_count=token_count,
        device="cpu",
    )

    # 3. assert
    assert evaluator.config is config
    assert evaluator.checkpoint_path == checkpoint_path
    assert evaluator.token_count == token_count
    assert evaluator.device == "cpu"
    assert evaluator.rc_root == config.retrocast_export_root
