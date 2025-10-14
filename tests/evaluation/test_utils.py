import gzip
from pathlib import Path

import torch
import torch.nn as nn

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.utils import (
    load_benchmark,
    load_model_for_inference,
    load_stock,
)
from directmultistep.logging import logger as dms_logger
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


def test_load_stock_assumes_canonical(tmp_path: Path, mocker):
    # 1. arrange
    stock_file = tmp_path / "stock.smi"
    # note: OCC is non-canonical and should be preserved as-is
    stock_smiles = ["C", "O", "N", "OCC"]
    stock_file.write_text("\n".join(stock_smiles))

    # spy on the logger to ensure the warning is issued
    log_spy = mocker.spy(dms_logger, "warning")

    # 2. act
    stock_set = load_stock(stock_file)

    # 3. assert
    # should contain exactly what's in the file, no canonicalization
    expected_set = {"C", "O", "N", "OCC"}
    assert stock_set == expected_set
    assert "CCO" not in stock_set

    log_spy.assert_called_once_with("loading stock without canonicalization. ensure stock file is pre-canonicalized.")


def test_load_stock_with_header(tmp_path: Path):
    # 1. arrange
    stock_file = tmp_path / "stock.smi"
    stock_file.write_text("SMILES\nC\nO")

    # 2. act
    stock_set = load_stock(stock_file, skip_header=True)

    # 3. assert
    assert stock_set == {"C", "O"}
    assert "SMILES" not in stock_set


def test_load_model_for_inference(
    tmp_path: Path,
):
    # 1. arrange: create a real model and save its state
    model_config = ModelConfig(vocab_dim=10, hid_dim=16, n_layers=2, n_heads=2, ff_mult=4)
    original_model = create_model(model_config)
    checkpoint_dir = tmp_path / "step_1000"
    checkpoint_dir.mkdir()
    model_path = checkpoint_dir / "pytorch_model.bin"

    # save state with "_module." prefix to simulate DDP wrapper
    state_dict_ddp = {"_module." + k: v for k, v in original_model.state_dict().items()}
    torch.save(state_dict_ddp, model_path)

    model_config = ModelConfig(vocab_dim=10, hid_dim=16, n_layers=2, n_heads=2, ff_mult=4)

    # 2. act
    loaded_model = load_model_for_inference(model_config, checkpoint_dir, "cpu")

    # 3. assert
    assert isinstance(loaded_model, nn.Module)
    # check that weights were loaded correctly by comparing state dicts
    original_sd = original_model.state_dict()
    loaded_sd = loaded_model.state_dict()
    assert original_sd.keys() == loaded_sd.keys()
    for key in original_sd:
        assert torch.equal(original_sd[key], loaded_sd[key])
