import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.runner import Evaluator
from directmultistep.evaluation.schemas import BenchmarkResult
from directmultistep.model.config import ModelConfig


@pytest.fixture
def mock_eval_config(tmp_path: Path) -> EvalConfig:
    """
    creates a valid EvalConfig and the mock directory structure it expects.
    """
    # 1. create mock directory structure
    logbook_dir = tmp_path / "dms-v2-test-run"

    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    (checkpoints_dir / "tokens_1000").mkdir(parents=True)

    # 2. create the training config file that the evaluator will read
    model_conf = ModelConfig(vocab_dim=10, hid_dim=16, n_layers=1, n_heads=2, ff_mult=4)
    training_config_content = {"model": model_conf.model_dump()}
    with open(logbook_dir / "config.yaml", "w") as f:
        yaml.dump(training_config_content, f)

    # 3. create the benchmark file
    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    benchmark_file.touch()

    # 4. create the evaluation config dictionary
    eval_config_dict = {
        "logbook_dir": str(logbook_dir),
        "eval_name": "test_eval_run",
        "checkpoints": {"mode": "specific", "tokens": [1000]},
        "benchmark_path": str(benchmark_file),
        "beam_search": {"beam_size": 3, "max_new_tokens": 10},
    }
    return EvalConfig.model_validate(eval_config_dict)


@pytest.fixture
def mock_benchmark_data():
    # define two benchmark items: one that will be found, one that will be missed
    spec1 = SynthesisSpec(target="CCO")
    route1 = RouteNode(smiles="CCO", children=(RouteNode(smiles="CC"), RouteNode(smiles="O")))

    spec2 = SynthesisSpec(target="CCN")
    route2 = RouteNode(smiles="CCN", children=(RouteNode(smiles="CC"), RouteNode(smiles="N")))

    return [(spec1, route1.canonicalize()), (spec2, route2.canonicalize())]


@patch("directmultistep.evaluation.runner.load_benchmark")
@patch("directmultistep.evaluation.runner.SynthesisPlanner")
def test_evaluator_run_benchmark(mock_planner_cls, mock_load_benchmark, mock_eval_config, mock_benchmark_data):
    # 1. arrange
    checkpoint_info = mock_eval_config.resolve_checkpoints()[0]
    mock_load_benchmark.return_value = mock_benchmark_data

    mock_planner_instance = MagicMock()
    correct_route = mock_benchmark_data[0][1]
    predicted_routes_for_cco = [RouteNode(smiles="fake"), correct_route]
    predicted_routes_for_ccn = [RouteNode(smiles="other")]

    mock_planner_instance.predict.side_effect = (
        lambda specification, **kwargs: predicted_routes_for_cco
        if specification.target == "CCO"
        else predicted_routes_for_ccn
    )
    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(
        config=mock_eval_config,
        checkpoint_path=checkpoint_info.path,
        token_count=checkpoint_info.tokens,
    )
    evaluator.run_benchmark()

    # 3. assert
    # check that planner was initialized correctly
    mock_planner_cls.assert_called_once()
    init_kwargs = mock_planner_cls.call_args[1]
    assert init_kwargs["checkpoint_path"] == checkpoint_info.path
    assert isinstance(init_kwargs["model_config"], ModelConfig)

    # check results file
    results_path = mock_eval_config.output_dir / "results_tokens_1000.jsonl"
    assert results_path.exists()
    lines = results_path.read_text().strip().split("\n")
    assert len(lines) == 2
    result1 = BenchmarkResult.model_validate_json(lines[0])
    assert result1.target == "CCO" and result1.rank == 2

    # check metrics file
    metrics_path = mock_eval_config.output_dir / "metrics_tokens_1000.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text())
    assert metrics["top_k_accuracy"]["top_2"] == 0.5


@patch("directmultistep.evaluation.runner.load_benchmark")
@patch("directmultistep.evaluation.runner.SynthesisPlanner")
def test_evaluator_resumption(mock_planner_cls, mock_load_benchmark, mock_eval_config, mock_benchmark_data):
    # 1. arrange
    checkpoint_info = mock_eval_config.resolve_checkpoints()[0]
    token_count = checkpoint_info.tokens

    output_dir = mock_eval_config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"results_tokens_{token_count}.jsonl"

    previous_result = BenchmarkResult(target="CCO", rank=2, num_valid_routes=2, predicted_routes=[])
    with open(results_path, "w") as f:
        f.write(previous_result.model_dump_json() + "\n")

    mock_load_benchmark.return_value = mock_benchmark_data
    mock_planner_instance = MagicMock()
    mock_planner_instance.predict.return_value = [RouteNode(smiles="other")]
    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(config=mock_eval_config, checkpoint_path=checkpoint_info.path, token_count=token_count)
    evaluator.run_benchmark()

    # 3. assert
    # predict should only be called for the second (missing) item
    mock_planner_instance.predict.assert_called_once()
    assert mock_planner_instance.predict.call_args[1]["specification"].target == "CCN"

    # check that the final results list in the evaluator has both items (one from file, one from run)
    assert len(evaluator.results) == 2
    assert evaluator.results[0].target == "CCO"


@patch("directmultistep.evaluation.runner.load_benchmark")
@patch("directmultistep.evaluation.runner.SynthesisPlanner")
def test_evaluator_skips_generation_if_results_complete(
    mock_planner_cls, mock_load_benchmark, mock_eval_config, mock_benchmark_data
):
    # 1. arrange
    checkpoint_info = mock_eval_config.resolve_checkpoints()[0]
    token_count = checkpoint_info.tokens

    # our mock benchmark has 2 items
    mock_load_benchmark.return_value = mock_benchmark_data

    # create a "complete" results file with 2 items, matching the benchmark size.
    # this should trigger the "skip generation" logic.
    output_dir = mock_eval_config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"results_tokens_{token_count}.jsonl"

    # one route found at rank 1, the other not found (rank=None)
    result1 = BenchmarkResult(target="CCO", rank=1, num_valid_routes=5, predicted_routes=[])
    result2 = BenchmarkResult(target="CCN", rank=None, num_valid_routes=0, predicted_routes=[])
    with open(results_path, "w") as f:
        f.write(result1.model_dump_json() + "\n")
        f.write(result2.model_dump_json() + "\n")

    mock_planner_instance = MagicMock()
    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(config=mock_eval_config, checkpoint_path=checkpoint_info.path, token_count=token_count)
    evaluator.run_benchmark(recalculate=True)

    # 3. assert
    # the main assertion: no new predictions were run
    mock_planner_instance.predict.assert_not_called()

    # but metrics should have been recalculated and saved
    metrics_path = output_dir / f"metrics_tokens_{token_count}.json"
    assert metrics_path.exists()
    metrics_data = json.loads(metrics_path.read_text())
    # total_samples=2, ranks=[1]. top_1 accuracy = 1/2 = 0.5
    assert metrics_data["top_k_accuracy"]["top_1"] == 0.5
