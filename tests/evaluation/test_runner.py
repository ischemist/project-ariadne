import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.runner import Evaluator
from directmultistep.evaluation.schemas import BenchmarkResult


@pytest.fixture
def mock_eval_config(tmp_path: Path) -> EvalConfig:
    # create dummy files required by the config
    (tmp_path / "benchmark.sexpr.gz").touch()

    config_dict = {
        "run_name": "test_eval",
        "checkpoint_path": tmp_path,
        "model": {"vocab_dim": 10, "hid_dim": 16, "n_layers": 1, "n_heads": 2, "ff_mult": 4},
        "benchmark_path": tmp_path / "benchmark.sexpr.gz",
        "output_dir": tmp_path / "results",
        "beam_search": {"beam_size": 3, "max_new_tokens": 10},
    }
    return EvalConfig.model_validate(config_dict)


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
    mock_load_benchmark.return_value = mock_benchmark_data

    mock_planner_instance = MagicMock()

    # prediction for CCO: a fake route and the correct route
    correct_route = mock_benchmark_data[0][1]
    predicted_routes_for_cco = [RouteNode(smiles="fake"), correct_route]

    # prediction for CCN: one unrelated route
    predicted_routes_for_ccn = [RouteNode(smiles="other")]

    mock_planner_instance.predict.side_effect = (
        lambda target_smiles, **kwargs: predicted_routes_for_cco if target_smiles == "CCO" else predicted_routes_for_ccn
    )

    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(mock_eval_config)
    evaluator.run_benchmark()

    # 3. assert
    results_path = mock_eval_config.results_path
    assert results_path.exists()
    lines = results_path.read_text().strip().split("\n")
    assert len(lines) == 2

    # check the first result line (CCO)
    result1 = BenchmarkResult.model_validate_json(lines[0])
    assert result1.target == "CCO"
    assert result1.rank == 2
    assert result1.num_valid_routes == 2
    assert len(result1.predicted_routes) == 2
    assert result1.predicted_routes[1]["smiles"] == "CCO"  # check serialization

    # check the second result line (CCN)
    result2 = BenchmarkResult.model_validate_json(lines[1])
    assert result2.target == "CCN"
    assert result2.rank is None
    assert result2.num_valid_routes == 1

    # check metrics file (unchanged logic)
    metrics = json.loads(mock_eval_config.metrics_path.read_text())
    assert metrics["top_k_accuracy"]["top_2"] == 1.0


@patch("directmultistep.evaluation.runner.load_benchmark")
@patch("directmultistep.evaluation.runner.SynthesisPlanner")
def test_evaluator_resumption(mock_planner_cls, mock_load_benchmark, mock_eval_config, mock_benchmark_data):
    # 1. arrange
    mock_eval_config.output_dir.mkdir(exist_ok=True)

    # pre-create a result using the new pydantic model
    previous_result = BenchmarkResult(
        target="CCO",
        rank=2,
        num_valid_routes=2,
        predicted_routes=[{"smiles": "fake", "children": []}],
    )
    with open(mock_eval_config.results_path, "w") as f:
        f.write(previous_result.model_dump_json() + "\n")

    mock_load_benchmark.return_value = mock_benchmark_data
    mock_planner_instance = MagicMock()
    mock_planner_instance.predict.return_value = [RouteNode(smiles="other")]
    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(mock_eval_config)
    evaluator.run_benchmark()

    # 3. assert
    # predict should only be called for the missing item
    mock_planner_instance.predict.assert_called_once()
    assert mock_planner_instance.predict.call_args[1]["target_smiles"] == "CCN"

    # check that the final results list in the evaluator has both items
    assert len(evaluator.results) == 2
    assert evaluator.results[0].target == "CCO"
