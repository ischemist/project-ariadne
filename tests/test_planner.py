from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.model.config import ModelConfig
from directmultistep.planner import SynthesisPlanner


@pytest.fixture
def mock_dependencies(tmp_path: Path):
    """mocks all external dependencies for the SynthesisPlanner."""
    # 1. create mock config and checkpoint files
    config = ModelConfig(vocab_dim=128, hid_dim=32, n_layers=2, n_heads=2, ff_mult=4)
    config_path = tmp_path / "model_config.yaml"
    with open(config_path, "w") as f:
        f.write(config.model_dump_json())

    checkpoint_dir = tmp_path / "step_10000"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "pytorch_model.bin").touch()

    # 2. patch the heavy dependencies
    with (
        patch("directmultistep.planner.load_model_for_inference") as mock_load_model,
        patch("directmultistep.planner.Generator") as mock_generator_cls,
        patch("directmultistep.planner.SExpressionTokenizer") as mock_tokenizer_cls,
        # patch("directmultistep.planner.load_vocab_config") as mock_load_vocab,
    ):
        # configure mocks
        mock_model = MagicMock()
        mock_model.device = torch.device("cpu")
        mock_load_model.return_value = mock_model

        mock_generator_instance = MagicMock()
        mock_generator_cls.return_value = mock_generator_instance

        mock_tokenizer_instance = MagicMock()
        mock_tokenizer_cls.return_value = mock_tokenizer_instance

        yield {
            "checkpoint_path": checkpoint_dir,
            "model_config_path": config_path,
            "mock_generator": mock_generator_instance,
            "mock_tokenizer": mock_tokenizer_instance,
        }


def test_synthesis_planner_init(mock_dependencies):
    # 1. arrange
    checkpoint_path = mock_dependencies["checkpoint_path"]
    model_config_path = mock_dependencies["model_config_path"]

    # 2. act
    planner = SynthesisPlanner(checkpoint_path, model_config_path, vocab_version="v2_sexp_dms")

    # 3. assert
    assert planner is not None
    assert isinstance(planner.tokenizer, MagicMock)
    assert isinstance(planner.generator, MagicMock)

    # check that tokenizer vocab was set
    planner.tokenizer.set_vocab.assert_called_once()


def test_synthesis_planner_predict(mock_dependencies):
    # 1. arrange
    planner = SynthesisPlanner(
        mock_dependencies["checkpoint_path"],
        mock_dependencies["model_config_path"],
    )

    # configure mock generator to return one valid and one invalid route
    valid_full_sequence = "(target CCO) (route_length 1) (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    valid_route_tensor = torch.tensor([1, 2, 3])  # dummy tensor
    invalid_syntax_tensor = torch.tensor([4, 5])  # dummy tensor

    # mock the generator's output
    mock_dependencies["mock_generator"].generate.return_value = (
        [[valid_route_tensor, invalid_syntax_tensor]],  # sequences
        torch.tensor([[-1.0, -2.0]]),  # scores
    )

    # mock the tokenizer's output
    def mock_decode(tensor_list, **kwargs):
        if tensor_list == valid_route_tensor.tolist():
            return valid_full_sequence
        return "invalid("

    mock_dependencies["mock_tokenizer"].decode.side_effect = mock_decode
    mock_dependencies["mock_tokenizer"].encode.return_value = [10, 11]

    spec = SynthesisSpec(
        target="CCO",
        route_length=1,
        required_sms=["CC", "O"],
    )

    # 2. act
    predicted_routes = planner.predict(
        specification=spec,
        beam_size=2,
    )

    # 3. assert
    # check that generator was called with correct params
    mock_dependencies["mock_generator"].generate.assert_called_once()
    call_args = mock_dependencies["mock_generator"].generate.call_args[1]
    assert call_args["beam_size"] == 2

    # check that post-processing worked: only one valid route should be returned
    assert len(predicted_routes) == 1
    assert isinstance(predicted_routes[0], RouteNode)
    assert predicted_routes[0].smiles == "CCO"


def test_synthesis_planner_predict_with_stock(mock_dependencies):
    # 1. arrange
    planner = SynthesisPlanner(
        mock_dependencies["checkpoint_path"],
        mock_dependencies["model_config_path"],
    )

    target_smiles = "CCO"  # Use a consistent, valid target for the test

    # Define full, parsable sequences
    in_stock_full_sequence = (
        f"(target {target_smiles}) (reaction (mol {target_smiles}) (children (leaf (mol C)) (leaf (mol CO))))"
    )
    out_of_stock_full_sequence = (
        f"(target {target_smiles}) (reaction (mol {target_smiles}) (children (leaf (mol CC)) (leaf (mol N))))"
    )

    # Mock generator and tokenizer
    in_stock_tensor, out_of_stock_tensor = torch.tensor([1]), torch.tensor([2])
    mock_dependencies["mock_generator"].generate.return_value = (
        [[in_stock_tensor, out_of_stock_tensor]],
        torch.tensor([[-1.0, -2.0]]),
    )

    def mock_decode(tensor_list, **kwargs):
        if tensor_list == in_stock_tensor.tolist():
            return in_stock_full_sequence
        if tensor_list == out_of_stock_tensor.tolist():
            return out_of_stock_full_sequence
        return "()"

    mock_dependencies["mock_tokenizer"].decode.side_effect = mock_decode
    mock_dependencies["mock_tokenizer"].encode.return_value = [10]

    stock = {"C", "CO"}  # 'N' and 'CC' are not in stock

    spec = SynthesisSpec(target=target_smiles, route_length=1)

    # 2. act
    predicted_routes = planner.predict(specification=spec, stock=stock)

    # 3. assert
    assert len(predicted_routes) == 1
    assert predicted_routes[0].smiles == "CCO"
    assert "CCN" not in [r.smiles for r in predicted_routes]
