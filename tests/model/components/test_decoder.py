# tests/test_decoder.py
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from directmultistep.model.components.decoder import Decoder, MoETransformerBlock, TransformerBlock

type Tensor = torch.Tensor

# note: per Your Grand Testing Philosophy, there are no `@pytest.mark.unit` tests
# in this file. the smallest testable components are `nn.Module` subclasses, which
# are forbidden from unit tests due to their instantiation cost and dependency
# on the torch runtime. their contracts (shapes, dtypes) are tested below.

# --- contract tests ---


@pytest.mark.contract
def test_transformer_block_contract():
    # 1. arrange
    B, L, D, H = 2, 7, 16, 2
    block = TransformerBlock(hid_dim=D, n_heads=H, ff_mult=4, ff_activation=nn.GELU(), dropout=0.0, attn_bias=False)
    x_BLD = torch.randn(B, L, D)
    mask_B1LL = torch.ones(B, 1, L, L, dtype=torch.bool)

    # 2. act
    output_BLD = block(x_BLD, mask_B1LL)

    # 3. assert
    assert output_BLD.shape == (B, L, D)
    assert output_BLD.dtype == x_BLD.dtype
    assert output_BLD.device == x_BLD.device


@pytest.mark.contract
def test_moe_transformer_block_contract():
    # 1. arrange
    B, L, D, H = 2, 7, 16, 2
    block = MoETransformerBlock(
        hid_dim=D,
        n_heads=H,
        ff_mult=4,
        ff_activation=nn.GELU(),
        dropout=0.0,
        attn_bias=False,
        n_experts=4,
        top_k=2,
        capacity_factor=1.25,
    )
    x_BLD = torch.randn(B, L, D)
    mask_B1LL = torch.ones(B, 1, L, L, dtype=torch.bool)

    # 2. act
    output_BLD = block(x_BLD, mask_B1LL)

    # 3. assert
    assert output_BLD.shape == (B, L, D)
    assert output_BLD.dtype == x_BLD.dtype
    assert output_BLD.device == x_BLD.device


@pytest.mark.contract
def test_decoder_instantiation_vanilla(decoder_config: dict):
    # 1. arrange & 2. act
    # the test is simply that this doesn't raise an error
    model = Decoder(**decoder_config)

    # 3. assert
    assert isinstance(model, Decoder)
    assert isinstance(model.layers[0], TransformerBlock)
    assert not isinstance(model.layers[0], MoETransformerBlock)


@pytest.mark.contract
def test_decoder_instantiation_moe(moe_decoder_config: dict):
    # 1. arrange & 2. act
    model = Decoder(**moe_decoder_config)

    # 3. assert
    assert isinstance(model, Decoder)
    assert isinstance(model.layers[0], MoETransformerBlock)


@pytest.mark.contract
def test_decoder_forward_contract_no_padding(decoder_config: dict, dummy_input: tuple[Tensor, Tensor]):
    # 1. arrange
    model = Decoder(**decoder_config)
    input_ids_BL, _ = dummy_input
    B, L = input_ids_BL.shape
    V = decoder_config["vocab_dim"]

    # 2. act
    logits_BLV = model(input_ids_BL, padding_mask_BL=None)

    # 3. assert
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32


@pytest.mark.contract
def test_decoder_forward_contract_with_padding(decoder_config: dict, dummy_input: tuple[Tensor, Tensor]):
    # 1. arrange
    model = Decoder(**decoder_config)
    input_ids_BL, padding_mask_BL = dummy_input
    B, L = input_ids_BL.shape
    V = decoder_config["vocab_dim"]

    # 2. act
    logits_BLV = model(input_ids_BL, padding_mask_BL=padding_mask_BL)

    # 3. assert
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32


@pytest.mark.contract
def test_decoder_raises_on_invalid_activation(decoder_config: dict):
    # 1. arrange
    bad_config = decoder_config.copy()
    bad_config["ff_activation"] = "not_a_real_activation_bro"

    # 2. act & 3. assert
    with pytest.raises(KeyError):
        _ = Decoder(**bad_config)


@pytest.mark.contract
@pytest.mark.parametrize("use_abs_pos", [True, False])
def test_decoder_instantiation_abs_pos_toggle(decoder_config: dict, use_abs_pos: bool):
    # 1. arrange
    config = decoder_config.copy()
    config["use_abs_pos"] = use_abs_pos

    # 2. act
    model = Decoder(**config)

    # 3. assert
    if use_abs_pos:
        assert isinstance(model.pos_embedding, nn.Embedding)
        assert model.pos_embedding.num_embeddings == config["context_window"]
    else:
        assert not hasattr(model, "pos_embedding")


# --- regression tests ---


@pytest.mark.regression
@pytest.mark.parametrize("use_abs_pos", [True, False])
def test_decoder_numerical_regression(
    decoder_config: dict, dummy_input: tuple[Tensor, Tensor], golden_tensors_path: Path, use_abs_pos: bool
):
    # 1. arrange
    torch.manual_seed(42)
    config = decoder_config.copy()
    config["use_abs_pos"] = use_abs_pos
    model = Decoder(**config)
    input_ids_BL, padding_mask_BL = dummy_input

    suffix = "_abs_pos" if use_abs_pos else ""
    golden_path = golden_tensors_path / f"decoder_logits{suffix}.pt"
    if not golden_path.exists():
        pytest.skip(f"golden tensor not found at {golden_path}, run generation script")

    expected_logits_BLV = torch.load(golden_path)

    # 2. act
    actual_logits_BLV = model(input_ids_BL, padding_mask_BL)

    # 3. assert
    assert torch.allclose(actual_logits_BLV, expected_logits_BLV, atol=1e-6), (
        "decoder output diverges from golden tensor. if this is intentional, regenerate it."
    )


@pytest.mark.regression
@pytest.mark.parametrize("use_abs_pos", [True, False])
def test_moe_decoder_numerical_regression(
    moe_decoder_config: dict, dummy_input: tuple[Tensor, Tensor], golden_tensors_path: Path, use_abs_pos: bool
):
    # 1. arrange
    torch.manual_seed(42)
    config = moe_decoder_config.copy()
    config["use_abs_pos"] = use_abs_pos
    model = Decoder(**config)
    input_ids_BL, padding_mask_BL = dummy_input

    suffix = "_abs_pos" if use_abs_pos else ""
    golden_path = golden_tensors_path / f"moe_decoder_logits{suffix}.pt"
    if not golden_path.exists():
        pytest.skip(f"golden moe tensor not found at {golden_path}, run generation script")

    expected_logits_BLV = torch.load(golden_path)

    # 2. act
    actual_logits_BLV = model(input_ids_BL, padding_mask_BL)

    # 3. assert
    assert torch.allclose(actual_logits_BLV, expected_logits_BLV, atol=1e-6), (
        "moe decoder output diverges from golden tensor. if this is intentional, regenerate it."
    )
