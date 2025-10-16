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
    head_dim = D // H
    block = TransformerBlock(hid_dim=D, n_heads=H, ff_mult=4, ff_activation=nn.GELU(), dropout=0.0, attn_bias=False)
    x_BLD = torch.randn(B, L, D)
    mask_B1LL = torch.ones(B, 1, L, L, dtype=torch.bool)

    # 2. act
    output_BLD, present_kv, aux_data = block(x_BLD, mask_B1LL)
    present_k, present_v = present_kv

    # 3. assert
    assert output_BLD.shape == (B, L, D)
    assert output_BLD.dtype == x_BLD.dtype
    assert output_BLD.device == x_BLD.device
    # assert the shape of the returned cache
    assert present_k.shape == (B, H, L, head_dim)
    assert present_v.shape == (B, H, L, head_dim)
    assert aux_data is None


@pytest.mark.contract
def test_moe_transformer_block_contract():
    # 1. arrange
    B, L, D, H = 2, 7, 16, 2
    head_dim = D // H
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
    output_BLD, present_kv, aux_data = block(x_BLD, mask_B1LL)
    present_k, present_v = present_kv

    # 3. assert
    assert output_BLD.shape == (B, L, D)
    assert output_BLD.dtype == x_BLD.dtype
    assert output_BLD.device == x_BLD.device
    # assert the shape of the returned cache
    assert present_k.shape == (B, H, L, head_dim)
    assert present_v.shape == (B, H, L, head_dim)
    assert aux_data is not None
    assert aux_data.shape == (B, L, 4)  # E=4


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
    logits_BLV, cache, aux = model(input_ids_BL, padding_mask_BL=None, use_cache=False)

    # 3. assert
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32
    assert cache is None
    assert aux == []


@pytest.mark.contract
def test_decoder_forward_contract_with_padding(decoder_config: dict, dummy_input: tuple[Tensor, Tensor]):
    # 1. arrange
    model = Decoder(**decoder_config)
    input_ids_BL, padding_mask_BL = dummy_input
    B, L = input_ids_BL.shape
    V = decoder_config["vocab_dim"]

    # 2. act
    logits_BLV, cache, aux = model(input_ids_BL, padding_mask_BL=padding_mask_BL, use_cache=False)

    # 3. assert
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32
    assert cache is None
    assert aux == []


@pytest.mark.contract
def test_decoder_forward_with_kv_cache_contract(decoder_config: dict):
    # 1. arrange
    model = Decoder(**decoder_config)
    B, L_new, D, H, n_layers = 2, 1, decoder_config["hid_dim"], decoder_config["n_heads"], decoder_config["n_layers"]
    V = decoder_config["vocab_dim"]
    head_dim = D // H
    cache_len = 10

    # input is just one new token
    input_ids_BL = torch.randint(0, V, (B, L_new))
    # mock a past cache
    past_key_values = [
        (torch.randn(B, H, cache_len, head_dim), torch.randn(B, H, cache_len, head_dim)) for _ in range(n_layers)
    ]

    # 2. act
    logits_BLV, present_cache, aux = model(input_ids_BL, past_key_values=past_key_values, use_cache=True)

    # 3. assert
    assert logits_BLV.shape == (B, L_new, V)
    assert present_cache is not None
    assert len(present_cache) == n_layers
    assert aux == []

    expected_cache_len = cache_len + L_new
    for k, v in present_cache:
        assert k.shape == (B, H, expected_cache_len, head_dim)
        assert v.shape == (B, H, expected_cache_len, head_dim)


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


@pytest.mark.contract
@pytest.mark.parametrize("block_class", [TransformerBlock, MoETransformerBlock])
def test_transformer_block_with_kv_cache_contract(block_class):
    # 1. arrange
    B, cache_len, new_len, D, H = 2, 10, 1, 16, 2
    head_dim = D // H

    # build a block (moe or vanilla)
    if block_class == MoETransformerBlock:
        block = block_class(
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
    else:
        block = block_class(hid_dim=D, n_heads=H, ff_mult=4, ff_activation=nn.GELU(), dropout=0.0, attn_bias=False)

    # new input is just one token
    x_BLD = torch.randn(B, new_len, D)
    mask_B1LL = torch.ones(B, 1, new_len, new_len, dtype=torch.bool)

    # mock a past cache
    past_k = torch.randn(B, H, cache_len, head_dim)
    past_v = torch.randn(B, H, cache_len, head_dim)
    past_kv = (past_k, past_v)

    # 2. act
    output_BLD, present_kv, _ = block(x_BLD, mask_B1LL, past_key_value=past_kv)
    present_k, present_v = present_kv

    # 3. assert
    assert output_BLD.shape == (B, new_len, D)

    expected_cache_len = cache_len + new_len
    assert present_k.shape == (B, H, expected_cache_len, head_dim)
    assert present_v.shape == (B, H, expected_cache_len, head_dim)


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
    actual_logits_BLV, _, _ = model(input_ids_BL, padding_mask_BL)

    # 3. assert
    assert torch.allclose(actual_logits_BLV, expected_logits_BLV, atol=1e-6), (
        "decoder output diverges from golden tensor. if this is intentional, regenerate it."
    )


# REPLACE test_moe_decoder_numerical_regression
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
    model.eval()  # to disable noise in NoisyTopKRouter
    input_ids_BL, padding_mask_BL = dummy_input

    suffix = "_abs_pos" if use_abs_pos else ""
    golden_path = golden_tensors_path / f"moe_decoder_logits{suffix}.pt"
    if not golden_path.exists():
        pytest.skip(f"golden moe tensor not found at {golden_path}, run generation script")

    expected_logits_BLV = torch.load(golden_path)

    # 2. act
    actual_logits_BLV, _, _ = model(input_ids_BL, padding_mask_BL)

    # 3. assert
    assert torch.allclose(actual_logits_BLV, expected_logits_BLV, atol=1e-6), (
        "moe decoder output diverges from golden tensor. if this is intentional, regenerate it."
    )


@pytest.mark.regression
@pytest.mark.parametrize("model_config_fixture", ["decoder_config", "moe_decoder_config"])
def test_decoder_kv_cache_numerical_equivalence(model_config_fixture: str, request: pytest.FixtureRequest):
    """
    asserts that generating token-by-token with a cache is numerically identical
    to a single forward pass of the whole sequence. this is the most important
    test for the kv cache implementation.
    """
    # 1. arrange
    torch.manual_seed(42)
    config = request.getfixturevalue(model_config_fixture)
    model = Decoder(**config)
    model.eval()

    input_ids_BL = torch.randint(0, config["vocab_dim"], (2, 10))

    # 2. act (no cache)
    with torch.no_grad():
        logits_no_cache_BLV, _, _ = model(input_ids_BL)

    # 2. act (with cache, token by token)
    logits_with_cache_list = []
    past_kv = None
    with torch.no_grad():
        for i in range(input_ids_BL.shape[1]):
            token_t = input_ids_BL[:, i : i + 1]
            logits_t, past_kv, _ = model(token_t, past_key_values=past_kv, use_cache=True)
            logits_with_cache_list.append(logits_t)

    logits_with_cache_BLV = torch.cat(logits_with_cache_list, dim=1)

    # 3. assert
    assert torch.allclose(logits_no_cache_BLV, logits_with_cache_BLV, atol=1e-5), (
        "kv cache implementation is not numerically equivalent to a full forward pass."
    )
