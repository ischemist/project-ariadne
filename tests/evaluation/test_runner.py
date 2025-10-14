import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.runner import Evaluator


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

    # configure the mock planner's predict method
    mock_planner_instance = MagicMock()

    # for target CCO, return a list where the ground truth is at index 1 (rank 2)
    correct_route = mock_benchmark_data[0][1]
    mock_planner_instance.predict.side_effect = (
        lambda target_smiles, **kwargs: [RouteNode(smiles="fake"), correct_route]
        if target_smiles == "CCO"
        else [RouteNode(smiles="other")]
    )

    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(mock_eval_config)
    evaluator.run_benchmark()

    # 3. assert
    # check that predict was called for both items
    assert mock_planner_instance.predict.call_count == 2

    # check the results file
    results_path = mock_eval_config.results_path
    assert results_path.exists()
    lines = results_path.read_text().strip().split("\n")
    assert len(lines) == 2
    result1 = json.loads(lines[0])
    result2 = json.loads(lines[1])
    assert result1["target"] == "CCO" and result1["rank"] == 2
    assert result2["target"] == "CCN" and result2["rank"] is None

    # check the metrics file
    metrics_path = mock_eval_config.metrics_path
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text())
    assert metrics["top_k_accuracy"]["top_1"] == 0.0
    assert metrics["top_k_accuracy"]["top_2"] == 1.0  # rank was 2
    assert metrics["top_k_accuracy"]["top_5"] == 1.0
    assert metrics["per_target_ranks"]["CCO"] == 2


@patch("directmultistep.evaluation.runner.load_benchmark")
@patch("directmultistep.evaluation.runner.SynthesisPlanner")
def test_evaluator_resumption(mock_planner_cls, mock_load_benchmark, mock_eval_config, mock_benchmark_data):
    # 1. arrange
    # pre-create a results file with the first benchmark item already done
    mock_eval_config.output_dir.mkdir(exist_ok=True)
    with open(mock_eval_config.results_path, "w") as f:
        f.write(json.dumps({"target": "CCO", "rank": 2, "num_valid_routes": 2}) + "\n")

    mock_load_benchmark.return_value = mock_benchmark_data
    mock_planner_instance = MagicMock()
    mock_planner_instance.predict.return_value = [RouteNode(smiles="other")]
    mock_planner_cls.return_value = mock_planner_instance

    # 2. act
    evaluator = Evaluator(mock_eval_config)
    evaluator.run_benchmark()

    # 3. assert
    # predict should only have been called for the second (missing) item
    mock_planner_instance.predict.assert_called_once_with(
        target_smiles="CCN",
        route_length=None,
        required_sms=None,
        stock=None,
        beam_size=mock_eval_config.beam_search.beam_size,
        max_new_tokens=mock_eval_config.beam_search.max_new_tokens,
        length_penalty=mock_eval_config.beam_search.length_penalty,
    )

    # final metrics should include the resumed data
    metrics = json.loads(mock_eval_config.metrics_path.read_text())
    assert metrics["top_k_accuracy"]["top_2"] == 1.0
