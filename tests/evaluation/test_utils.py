import gzip
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.utils import (
    create_balanced_batches,
    load_benchmark,
    load_model_for_inference,
)
from directmultistep.model import create_model
from directmultistep.model.config import ModelConfig


def test_load_benchmark_from_sexpr(tmp_path: Path):
    # 1. arrange
    benchmark_file = tmp_path / "benchmark.sexpr.gz"
    # this is a full training sequence, containing both spec and ground truth
    full_sequence = (
        "<sos> (target CCO) (route_length 1) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O)))) <eos>"
    )
    with gzip.open(benchmark_file, "wt") as f:
        f.write(full_sequence + "\n")

    # 2. act
    loaded_data = load_benchmark(benchmark_file)

    # 3. assert
    assert len(loaded_data) == 1
    spec, route = loaded_data[0]

    assert isinstance(spec, SynthesisSpec)
    assert spec.target == "CCO"
    assert spec.route_length == 1
    assert spec.required_sms is None

    assert isinstance(route, RouteNode)
    assert route.smiles == "CCO"
    assert len(route.children) == 2


def test_loaded_model_produces_consistent_output(tmp_path: Path):
    """
    verifies that a model loaded via the utility function produces outputs
    numerically close to the original model, even with the fp32->bf16 conversion.
    """
    # 1. arrange
    device = "cpu"  # keep test on cpu for simplicity
    model_config = ModelConfig(vocab_dim=20, hid_dim=16, n_layers=2, n_heads=2, ff_mult=4)

    # create the original fp32 model and a deterministic input
    original_model = create_model(model_config).to(device).eval()
    dummy_input = torch.randint(0, model_config.vocab_dim, (2, 10), device=device)

    # get the "golden" output from the original fp32 model
    with torch.inference_mode():
        logits_original, _, _ = original_model(dummy_input)

    # save the original model's state to simulate a checkpoint
    checkpoint_dir = tmp_path / "tokens_1000"
    checkpoint_dir.mkdir()
    model_path = checkpoint_dir / "model.safetensors"
    save_file(original_model.state_dict(), model_path)

    # 2. act
    # load the model using the function under test. it will be bf16.
    loaded_model = load_model_for_inference(model_config, checkpoint_dir, device)

    # run the same input through the loaded bf16 model, using autocast
    # just like we would in the real generation loop.
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits_loaded, _, _ = loaded_model(dummy_input)

    # 3. assert
    # a. basic contract checks: dtype and class are correct
    assert isinstance(loaded_model, nn.Module)
    assert all(p.dtype == torch.bfloat16 for p in loaded_model.parameters())

    # b. output shape contract is maintained
    assert logits_original.shape == logits_loaded.shape

    # c. the IMPORTANT check: numerical output is close, despite precision loss.
    # we need a forgiving tolerance because of the bf16 conversion.
    assert torch.allclose(logits_original, logits_loaded.to(torch.float32), atol=1e-2)


@pytest.mark.unit
def test_create_balanced_batches_groups_by_length():
    """specs with same route_length should be grouped together."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CCO", route_length=1),
        SynthesisSpec.from_str("CCCO", route_length=1),
        SynthesisSpec.from_str("CCCCO", route_length=2),
        SynthesisSpec.from_str("CCCCCO", route_length=2),
        SynthesisSpec.from_str("CCCCCCO", route_length=3),
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # we should get 3 batches: 2 specs with length=1, 2 with length=2, 1 with length=3
    assert len(batches) == 3

    # first batch: both specs should have route_length=1
    assert len(batches[0]) == 2
    assert all(s.route_length == 1 for s in batches[0])

    # second batch: both specs should have route_length=2
    assert len(batches[1]) == 2
    assert all(s.route_length == 2 for s in batches[1])

    # third batch: single spec with route_length=3
    assert len(batches[2]) == 1
    assert all(s.route_length == 3 for s in batches[2])


@pytest.mark.unit
def test_create_balanced_batches_groups_by_smiles_complexity_when_no_length():
    """specs without route_length should be grouped by SMILES length as proxy for complexity."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CC"),  # length 2
        SynthesisSpec.from_str("CO"),  # length 2
        SynthesisSpec.from_str("CCCCCC"),  # length 6
        SynthesisSpec.from_str("CCCCCO"),  # length 6
        SynthesisSpec.from_str("CCCCCCCCCC"),  # length 10
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # we should get 3 batches grouped by similar SMILES length
    assert len(batches) == 3

    # check that each batch has specs with similar complexity
    for batch in batches:
        lengths = [len(s.target) for s in batch]
        # all specs in a batch should have same length (or very close)
        assert max(lengths) - min(lengths) <= 1  # allow 1 char difference due to binning


@pytest.mark.unit
def test_create_balanced_batches_handles_mixed_length_specified_and_none():
    """specs with and without route_length should be separated into different groups."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CC", route_length=1),
        SynthesisSpec.from_str("CCO"),  # no length
        SynthesisSpec.from_str("CCCO", route_length=1),
        SynthesisSpec.from_str("CCCCO"),  # no length
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # specs with route_length should never be batched with specs without route_length
    for batch in batches:
        has_length = [s.route_length is not None for s in batch]
        # all specs in a batch should either all have length or all not have length
        assert all(has_length) or not any(has_length)


@pytest.mark.unit
def test_create_balanced_batches_respects_batch_size():
    """no batch should exceed the specified batch_size."""
    # 1. arrange
    specs = [SynthesisSpec.from_str("C" * i, route_length=1) for i in range(1, 20)]
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    for batch in batches:
        assert len(batch) <= batch_size


@pytest.mark.unit
def test_create_balanced_batches_empty_list():
    """empty input should return empty list."""
    # 1. arrange
    specs = []
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    assert batches == []


@pytest.mark.unit
def test_create_balanced_batches_single_spec():
    """single spec should return single batch with one element."""
    # 1. arrange
    specs = [SynthesisSpec.from_str("CCO", route_length=1)]
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    assert len(batches) == 1
    assert len(batches[0]) == 1
    assert batches[0][0] == specs[0]


@pytest.mark.unit
def test_create_balanced_batches_batch_size_one():
    """batch_size=1 should create individual batches for each spec."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CCO", route_length=1),
        SynthesisSpec.from_str("CCCO", route_length=1),
        SynthesisSpec.from_str("CCCCO", route_length=1),
    ]
    batch_size = 1

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    assert len(batches) == 3
    assert all(len(batch) == 1 for batch in batches)


@pytest.mark.unit
def test_create_balanced_batches_preserves_all_specs():
    """all input specs should appear exactly once in output batches."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CCO", route_length=1),
        SynthesisSpec.from_str("CCCO", route_length=2),
        SynthesisSpec.from_str("CCCCO"),
        SynthesisSpec.from_str("CCCCCO", route_length=1),
        SynthesisSpec.from_str("CCCCCCO"),
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # flatten all batches and check we have same specs
    flattened = [spec for batch in batches for spec in batch]
    assert len(flattened) == len(specs)
    assert set(flattened) == set(specs)


@pytest.mark.unit
def test_create_balanced_batches_invalid_batch_size():
    """batch_size <= 0 should raise ValueError."""
    # 1. arrange
    specs = [SynthesisSpec.from_str("CCO")]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="batch_size must be positive"):
        create_balanced_batches(specs, batch_size=0)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        create_balanced_batches(specs, batch_size=-1)
