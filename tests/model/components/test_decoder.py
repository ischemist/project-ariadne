# tests/test_decoder.py
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn, cast

import pytest
import torch
import torch.nn as nn

from directmultistep.model.components.decoder import Decoder, MoETransformerBlock, TransformerBlock

type Tensor = torch.Tensor


def _skip_test(reason: str) -> NoReturn:
    # ty currently mis-types pytest's public skip/fail helpers.
    cast(Callable[[str], NoReturn], pytest.skip)(reason)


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
    block = TransformerBlock(hid_dim=D, n_heads=H, ff_mult=4, dropout=0.0, attn_bias=False, context_window=128)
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
        dropout=0.0,
        attn_bias=False,
        context_window=128,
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
    logits_BLV, cache, aux, _ = model(input_ids_BL, padding_mask_BL=None, use_cache=False)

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
    logits_BLV, cache, aux, _ = model(input_ids_BL, padding_mask_BL=padding_mask_BL, use_cache=False)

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
    logits_BLV, present_cache, aux, _ = model(input_ids_BL, past_key_values=past_key_values, use_cache=True)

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
            dropout=0.0,
            attn_bias=False,
            context_window=128,
            n_experts=4,
            top_k=2,
            capacity_factor=1.25,
        )
    else:
        block = block_class(hid_dim=D, n_heads=H, ff_mult=4, dropout=0.0, attn_bias=False, context_window=128)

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


@pytest.mark.contract
@pytest.mark.parametrize("use_prefix_lm", [True, False])
def test_decoder_instantiation_prefix_lm_toggle(decoder_config: dict, use_prefix_lm: bool):
    # 1. arrange
    config = decoder_config.copy()
    config["use_prefix_lm"] = use_prefix_lm

    # 2. act
    model = Decoder(**config)

    # 3. assert
    assert model.use_prefix_lm == use_prefix_lm


@pytest.mark.contract
def test_decoder_forward_with_prefix_lm_contract(decoder_config: dict, dummy_input: tuple[Tensor, Tensor]):
    # 1. arrange
    config = decoder_config.copy()
    config["use_prefix_lm"] = True
    model = Decoder(**config)
    input_ids_BL, padding_mask_BL = dummy_input
    B, L = input_ids_BL.shape
    V = config["vocab_dim"]

    # create varying prompt lengths for the batch
    prompt_lengths_B = torch.tensor([3, 5], dtype=torch.long)

    # 2. act
    logits_BLV, cache, aux, _ = model(
        input_ids_BL, padding_mask_BL=padding_mask_BL, use_cache=False, prompt_lengths_B=prompt_lengths_B
    )

    # 3. assert
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32
    assert cache is None
    assert aux == []


@pytest.mark.contract
def test_decoder_forward_without_prefix_lm_ignores_prompt_lengths(
    decoder_config: dict, dummy_input: tuple[Tensor, Tensor]
):
    # 1. arrange
    config = decoder_config.copy()
    config["use_prefix_lm"] = False
    model = Decoder(**config)
    input_ids_BL, padding_mask_BL = dummy_input
    B, L = input_ids_BL.shape
    V = config["vocab_dim"]

    # create prompt lengths (should be ignored)
    prompt_lengths_B = torch.tensor([3, 5], dtype=torch.long)

    # 2. act
    logits_BLV, cache, aux, _ = model(
        input_ids_BL, padding_mask_BL=padding_mask_BL, use_cache=False, prompt_lengths_B=prompt_lengths_B
    )

    # 3. assert
    # model should still produce valid output even though use_prefix_lm=False
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32
    assert cache is None
    assert aux == []


@pytest.mark.contract
def test_decoder_prefix_lm_mask_shape_with_batch(decoder_config: dict):
    # 1. arrange
    config = decoder_config.copy()
    config["use_prefix_lm"] = True
    model = Decoder(**config)

    B, L = 3, 10
    V = config["vocab_dim"]
    input_ids_BL = torch.randint(0, V, (B, L))

    # create varying prompt lengths across batch
    prompt_lengths_B = torch.tensor([2, 5, 8], dtype=torch.long)

    # 2. act
    logits_BLV, _, _, _ = model(input_ids_BL, prompt_lengths_B=prompt_lengths_B, use_cache=False)

    # 3. assert
    # verify output shapes are correct with varying prompt lengths
    assert logits_BLV.shape == (B, L, V)
    assert logits_BLV.dtype == torch.float32


@pytest.mark.regression
def test_decoder_prefix_lm_without_prompt_lengths_matches_causal():
    """
    verify that use_prefix_lm=True with prompt_lengths_B=None behaves identically
    to use_prefix_lm=False (pure causal masking). this ensures the prefix LM mode
    degrades gracefully when no prompt boundaries are provided.
    """
    # 1. arrange
    torch.manual_seed(42)
    vocab_dim = 100
    hid_dim = 32
    n_layers = 2
    n_heads = 2
    ff_mult = 4
    dropout = 0.0
    attn_bias = False
    context_window = 128

    model_with_prefix_lm = Decoder(
        vocab_dim=vocab_dim,
        hid_dim=hid_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        ff_mult=ff_mult,
        dropout=dropout,
        attn_bias=attn_bias,
        context_window=context_window,
        use_prefix_lm=True,
    )
    model_without_prefix_lm = Decoder(
        vocab_dim=vocab_dim,
        hid_dim=hid_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        ff_mult=ff_mult,
        dropout=dropout,
        attn_bias=attn_bias,
        context_window=context_window,
        use_prefix_lm=False,
    )

    # copy weights to ensure identical initialization
    model_without_prefix_lm.load_state_dict(model_with_prefix_lm.state_dict())

    input_ids_BL = torch.randint(0, vocab_dim, (2, 10))

    # 2. act
    with torch.no_grad():
        logits_with_prefix_BLV, _, _, _ = model_with_prefix_lm(input_ids_BL, prompt_lengths_B=None)
        logits_without_prefix_BLV, _, _, _ = model_without_prefix_lm(input_ids_BL, prompt_lengths_B=None)

    # 3. assert
    assert torch.allclose(logits_with_prefix_BLV, logits_without_prefix_BLV, atol=1e-6), (
        "use_prefix_lm=True with prompt_lengths_B=None should produce identical "
        "results to use_prefix_lm=False (pure causal masking)"
    )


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
        _skip_test(f"golden tensor not found at {golden_path}, run generation script")

    expected_logits_BLV = torch.load(golden_path)

    # 2. act
    actual_logits_BLV, _, _, _ = model(input_ids_BL, padding_mask_BL)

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
        _skip_test(f"golden moe tensor not found at {golden_path}, run generation script")

    expected_logits_BLV = torch.load(golden_path)

    # 2. act
    actual_logits_BLV, _, _, _ = model(input_ids_BL, padding_mask_BL)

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
        logits_no_cache_BLV, _, _, _ = model(input_ids_BL)

    # 2. act (with cache, token by token)
    logits_with_cache_list = []
    past_kv = None
    with torch.no_grad():
        for i in range(input_ids_BL.shape[1]):
            token_t = input_ids_BL[:, i : i + 1]
            logits_t, past_kv, _, _ = model(token_t, past_key_values=past_kv, use_cache=True)
            logits_with_cache_list.append(logits_t)

    logits_with_cache_BLV = torch.cat(logits_with_cache_list, dim=1)

    # 3. assert
    assert torch.allclose(logits_no_cache_BLV, logits_with_cache_BLV, atol=1e-5), (
        "kv cache implementation is not numerically equivalent to a full forward pass."
    )
