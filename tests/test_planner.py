from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.model import create_model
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


def test_synthesis_planner_predict_with_cot_step(mock_dependencies):
    # 1. arrange
    planner = SynthesisPlanner(
        mock_dependencies["checkpoint_path"],
        mock_dependencies["model_config_path"],
    )

    # configure mock generator - need to include proper route length to pass validation
    valid_full_sequence = "(target CCO) (route_length 1) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    valid_route_tensor = torch.tensor([1, 2, 3])

    mock_dependencies["mock_generator"].generate.return_value = (
        [[valid_route_tensor]],
        torch.tensor([[-1.0]]),
    )

    def mock_decode(tensor_list, **kwargs):
        return valid_full_sequence

    mock_dependencies["mock_tokenizer"].decode.side_effect = mock_decode
    mock_dependencies["mock_tokenizer"].encode.return_value = [10, 11]

    spec = SynthesisSpec(target="CCO")

    # 2. act
    predicted_routes = planner.predict(specification=spec, beam_size=1, cot_step="route_length")

    # 3. assert
    # verify that the tokenizer was called with the cot_step prompt
    encode_call_args = mock_dependencies["mock_tokenizer"].encode.call_args[0]
    prompt_str = encode_call_args[0]
    # the prompt should end with "(route_length " for cot_step
    assert "(route_length " in prompt_str
    assert len(predicted_routes) == 1


def test_synthesis_planner_batch_predict_with_cot_step(mock_dependencies):
    # 1. arrange
    planner = SynthesisPlanner(
        mock_dependencies["checkpoint_path"],
        mock_dependencies["model_config_path"],
    )

    # need to set pad_token_id to an int for batch_predict to work
    planner.pad_token_id = 0

    # configure mock generator
    valid_full_sequence = (
        "(target CCO) (required_sms (leaf CC) (leaf O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    )
    valid_route_tensor = torch.tensor([1, 2, 3])

    mock_dependencies["mock_generator"].generate.return_value = (
        [[valid_route_tensor], [valid_route_tensor]],  # two batch items
        torch.tensor([[-1.0], [-1.0]]),
    )

    def mock_decode(tensor_list, **kwargs):
        return valid_full_sequence

    mock_dependencies["mock_tokenizer"].decode.side_effect = mock_decode
    mock_dependencies["mock_tokenizer"].encode.return_value = [10, 11]

    specs = [SynthesisSpec(target="CCO"), SynthesisSpec(target="CCO")]

    # 2. act
    batch_results = planner.batch_predict(specifications=specs, beam_size=1, cot_step="required_sms")

    # 3. assert
    # verify that the tokenizer was called with the cot_step prompt
    encode_call_args = mock_dependencies["mock_tokenizer"].encode.call_args_list
    for call in encode_call_args:
        prompt_str = call[0][0]
        # all prompts should end with "(required_sms " for cot_step
        assert "(required_sms " in prompt_str
    assert len(batch_results) == 2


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


# ============================================================================
# determinism tests: batch_predict should match sequential predict
# ============================================================================


@pytest.fixture(scope="module")
def tiny_model_config() -> ModelConfig:
    """
    a minimal model config for fast testing.
    small enough to run quickly but large enough to be realistic.
    """
    return ModelConfig(
        vocab_dim=56,  # match actual v2_sexp_dms vocab size
        hid_dim=32,  # tiny hidden dim
        n_layers=2,  # few layers
        n_heads=2,  # minimal heads
        ff_mult=2,  # small feedforward
        dropout=0.0,  # no dropout for determinism
        context_window=512,  # short context
    )


@pytest.fixture(scope="module")
def tiny_planner(tiny_model_config: ModelConfig, tmp_path_factory: pytest.TempPathFactory) -> SynthesisPlanner:
    """
    creates a planner with a tiny, randomly-initialized model.
    the model is saved to a temp checkpoint to mimic real usage.
    """
    from safetensors.torch import save_file as save_safetensors

    # 1. create and save a tiny model
    torch.manual_seed(42)
    model = create_model(tiny_model_config)

    # save to temp checkpoint
    checkpoint_dir = tmp_path_factory.mktemp("checkpoints") / "tiny_model"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # save in safetensors format (expected by load_model_for_inference)
    save_safetensors(model.state_dict(), checkpoint_dir / "model.safetensors")

    # 2. create planner (which loads the checkpoint)
    planner = SynthesisPlanner(
        checkpoint_path=checkpoint_dir,
        model_config=tiny_model_config,
        vocab_version="v2_sexp_dms",
        device="cpu",
    )

    return planner


@pytest.fixture
def test_specs() -> list[SynthesisSpec]:
    """
    a set of diverse synthesis specs for testing.
    covers different constraint combinations.
    """
    return [
        # simple target only
        SynthesisSpec.from_str(target="CCO"),
        # target with route length
        SynthesisSpec.from_str(target="O=C(C)Oc1ccccc1C(=O)O", route_length=1),
        # target with required starting materials
        SynthesisSpec.from_str(target="CC(=O)OC", required_sms=["CC(=O)O", "CO"]),
    ]


@pytest.mark.unit
def test_batch_predict_matches_sequential_single_spec(
    tiny_planner: SynthesisPlanner, test_specs: list[SynthesisSpec]
) -> None:
    """
    verify that batch_predict with a single spec gives identical results to predict.

    this is the simplest case: batch size = 1.
    """
    # 1. Arrange: use first test spec
    spec = test_specs[0]

    # 2. Act: run sequential prediction
    torch.manual_seed(1337)
    sequential_routes = tiny_planner.predict(
        specification=spec,
        beam_size=5,
        max_new_tokens=64,
        length_penalty=0.0,
    )

    # run batched prediction (batch of 1)
    torch.manual_seed(1337)
    batched_routes_list = tiny_planner.batch_predict(
        specifications=[spec],
        beam_size=5,
        max_new_tokens=64,
        length_penalty=0.0,
    )
    batched_routes = batched_routes_list[0]

    # 3. Assert: results should be identical
    assert len(sequential_routes) == len(batched_routes), (
        f"different number of routes: sequential={len(sequential_routes)}, batched={len(batched_routes)}"
    )

    for i, (seq_route, batch_route) in enumerate(zip(sequential_routes, batched_routes, strict=True)):
        assert seq_route.to_s_expr() == batch_route.to_s_expr(), (
            f"route {i} differs:\nsequential: {seq_route.to_s_expr()}\nbatched: {batch_route.to_s_expr()}"
        )


@pytest.mark.unit
@pytest.mark.parametrize("beam_size", [5, 10, 20, 50])
def test_batch_predict_matches_sequential_multiple_specs(
    tiny_planner: SynthesisPlanner, test_specs: list[SynthesisSpec], beam_size: int
) -> None:
    """
    verify that batch_predict gives identical results to sequential predict calls.

    this is the core determinism test: batching should not change outputs.
    tests with multiple diverse specs to ensure robustness across different
    prompt lengths and constraint types.
    """
    # 1. Arrange: use all test specs
    specs = test_specs

    # 2. Act: run sequential predictions
    sequential_results: list[list] = []
    for spec in specs:
        torch.manual_seed(42)  # same seed for each
        routes = tiny_planner.predict(
            specification=spec,
            beam_size=beam_size,
            max_new_tokens=64,
            length_penalty=0.5,
        )
        sequential_results.append(routes)

    # run batched prediction
    torch.manual_seed(42)  # same seed as sequential
    batched_results = tiny_planner.batch_predict(
        specifications=specs,
        beam_size=beam_size,
        max_new_tokens=64,
        length_penalty=0.5,
    )

    # 3. Assert: results should be identical for each spec
    assert len(sequential_results) == len(batched_results), (
        f"batch size mismatch: sequential={len(sequential_results)}, batched={len(batched_results)}"
    )

    for spec_idx, (seq_routes, batch_routes) in enumerate(zip(sequential_results, batched_results, strict=True)):
        assert len(seq_routes) == len(batch_routes), (
            f"spec {spec_idx} ({specs[spec_idx].target}): "
            f"different route counts: sequential={len(seq_routes)}, batched={len(batch_routes)}"
        )

        for route_idx, (seq_route, batch_route) in enumerate(zip(seq_routes, batch_routes, strict=True)):
            seq_expr = seq_route.to_s_expr()
            batch_expr = batch_route.to_s_expr()
            assert seq_expr == batch_expr, (
                f"spec {spec_idx}, route {route_idx} differs:\nsequential: {seq_expr}\nbatched: {batch_expr}"
            )


@pytest.mark.unit
def test_batch_predict_empty_list(tiny_planner: SynthesisPlanner) -> None:
    """
    verify that batch_predict handles edge case of empty input list.
    """
    # 1. Arrange: empty specs list
    specs: list[SynthesisSpec] = []

    # 2. Act: run batch prediction
    results = tiny_planner.batch_predict(specifications=specs)

    # 3. Assert: should return empty list
    assert results == []


@pytest.mark.unit
def test_batch_predict_preserves_order(tiny_planner: SynthesisPlanner, test_specs: list[SynthesisSpec]) -> None:
    """
    verify that batch_predict returns results in the same order as input specs.
    """
    # 1. Arrange: use test specs
    specs = test_specs

    # 2. Act: run batch prediction
    torch.manual_seed(99)
    results = tiny_planner.batch_predict(
        specifications=specs,
        beam_size=3,
        max_new_tokens=32,
    )

    # 3. Assert: output list length matches input, preserving order
    assert len(results) == len(specs), f"expected {len(specs)} results, got {len(results)}"

    # verify each result corresponds to the correct spec by checking target
    for i, (spec, routes) in enumerate(zip(specs, results, strict=True)):
        if routes:  # if any valid routes were found
            # all routes should have the target matching the spec
            for route in routes:
                assert route.smiles == spec.target, (
                    f"result {i}: route target {route.smiles} doesn't match spec target {spec.target}"
                )


@pytest.mark.unit
def test_batch_predict_matches_sequential_with_cot_step(
    tiny_planner: SynthesisPlanner, test_specs: list[SynthesisSpec]
) -> None:
    """
    verify that batch_predict with cot_step gives identical results to sequential
    predict calls with cot_step. ensures the cot_step parameter is correctly
    handled in both code paths.
    """
    # 1. Arrange: use first two test specs
    specs = test_specs[:2]
    cot_step = "route_length"

    # 2. Act: run sequential predictions with cot_step
    sequential_results: list[list] = []
    for spec in specs:
        torch.manual_seed(1337)
        routes = tiny_planner.predict(
            specification=spec,
            beam_size=5,
            max_new_tokens=64,
            length_penalty=0.0,
            cot_step=cot_step,
        )
        sequential_results.append(routes)

    # run batched prediction with cot_step
    torch.manual_seed(1337)
    batched_results = tiny_planner.batch_predict(
        specifications=specs,
        beam_size=5,
        max_new_tokens=64,
        length_penalty=0.0,
        cot_step=cot_step,
    )

    # 3. Assert: results should be identical for each spec
    assert len(sequential_results) == len(batched_results)

    for spec_idx, (seq_routes, batch_routes) in enumerate(zip(sequential_results, batched_results, strict=True)):
        assert len(seq_routes) == len(batch_routes), (
            f"spec {spec_idx} with cot_step={cot_step}: "
            f"different route counts: sequential={len(seq_routes)}, batched={len(batch_routes)}"
        )

        for route_idx, (seq_route, batch_route) in enumerate(zip(seq_routes, batch_routes, strict=True)):
            seq_expr = seq_route.to_s_expr()
            batch_expr = batch_route.to_s_expr()
            assert seq_expr == batch_expr, (
                f"spec {spec_idx}, route {route_idx} with cot_step={cot_step} differs:\n"
                f"sequential: {seq_expr}\nbatched: {batch_expr}"
            )
