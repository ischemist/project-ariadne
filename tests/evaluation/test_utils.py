import gzip
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.utils import (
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
