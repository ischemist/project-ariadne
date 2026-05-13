from collections.abc import Callable
from typing import NoReturn, cast

import pytest
import torch

from directmultistep.exceptions import ModelConfigurationError

# assuming this lives in the project's source
from directmultistep.model.components.attention import MultiHeadAttentionLayer

# --- constants for tests ---
# these are kinda arbitrary but should be small enough to be fast
# and complex enough to catch dumb errors.
BATCH_SIZE_B = 4
SEQ_LEN_T = 16  # target/query sequence length
MEM_LEN_M = 16  # memory/context sequence length
MODEL_DIM_D = 32
N_HEADS_H = 4
DROPOUT = 0.1


def _skip_test(reason: str) -> NoReturn:
    # ty currently mis-types pytest's public skip/fail helpers.
    cast(Callable[[str], NoReturn], pytest.skip)(reason)


def _fail_test(reason: str) -> NoReturn:
    cast(Callable[[str], NoReturn], pytest.fail)(reason)


@pytest.fixture
def attention_module() -> MultiHeadAttentionLayer:
    """provides a standard mha layer instance."""
    module = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=DROPOUT, attn_bias=True, use_rope=False, context_window=128
    )
    module.eval()
    return module


@pytest.fixture
def attention_module_with_rope() -> MultiHeadAttentionLayer:
    """provides an mha layer instance with rotary embeddings enabled."""
    module = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=DROPOUT, attn_bias=True, use_rope=True, context_window=128
    )
    module.eval()
    return module


# --- Level 1: @pytest.mark.unit ---
# fast, deterministic, no dependencies. just checking logic.


@pytest.mark.unit
def test_init_raises_error_on_indivisible_dims():
    """verifies the constructor enforces D % H == 0."""
    # 1. Arrange
    bad_hid_dim = 31
    n_heads = 4

    # 2. Act & 3. Assert
    # this should fire a valueerror bc 31 is not divisible by 4.
    with pytest.raises(ModelConfigurationError, match="must be divisible") as exc_info:
        MultiHeadAttentionLayer(hid_dim=bad_hid_dim, n_heads=n_heads, dropout=0.0, attn_bias=False, context_window=128)
    assert exc_info.value.code == "model.config_invalid"
    assert exc_info.value.context == {"hid_dim": bad_hid_dim, "n_heads": n_heads}


@pytest.mark.unit
def test_init_disables_bias_correctly():
    """verifies the attn_bias=false flag works as advertised."""
    # 1. Arrange
    # setting bias to false should mean the linear layers have no bias term.

    # 2. Act
    module = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=0.0, attn_bias=False, context_window=128
    )

    # 3. Assert
    assert module.query.bias is None, "query layer shouldn't have a bias"
    assert module.key.bias is None, "key layer shouldn't have a bias"
    assert module.value.bias is None, "value layer shouldn't have a bias"


# --- Level 2: @pytest.mark.contract ---
# checking the plumbing: shapes, dtypes, devices. still fast, cpu-only.


@pytest.mark.contract
def test_forward_pass_preserves_shape_for_self_attention(attention_module):
    """contract: (B, L, D) -> (B, L, D) for self-attention (t==m)."""
    # 1. Arrange
    query = torch.randn(BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)
    # for self-attention, q, k, and v are the same tensor.
    expected_shape = (BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)

    # 2. Act
    output, _kv = attention_module(query, query, query, mask_B1LM=None)

    # 3. Assert
    assert output.shape == expected_shape


@pytest.mark.contract
def test_forward_pass_preserves_shape_for_cross_attention(attention_module):
    """contract: (B, L, D) -> (B, L, D) for cross-attention (t!=m)."""
    # 1. Arrange
    cross_attention_mem_len = MEM_LEN_M + 8  # make it different
    query = torch.randn(BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)
    key = torch.randn(BATCH_SIZE_B, cross_attention_mem_len, MODEL_DIM_D)
    value = torch.randn(BATCH_SIZE_B, cross_attention_mem_len, MODEL_DIM_D)
    expected_shape = (BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)

    # 2. Act
    output, _kv = attention_module(query, key, value, mask_B1LM=None)

    # 3. Assert
    assert output.shape == expected_shape


@pytest.mark.contract
def test_forward_pass_with_rope_preserves_shape(attention_module_with_rope):
    """contract: shape should be preserved even when rope is enabled."""
    # 1. Arrange
    query = torch.randn(BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)
    expected_shape = (BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)

    # 2. Act
    output, _kv = attention_module_with_rope(query, query, query, mask_B1LM=None)

    # 3. Assert
    assert output.shape == expected_shape


@pytest.mark.contract
def test_causal_mask_is_applied_implicitly(attention_module):
    """verifies that future tokens don't influence past tokens when mask=none and t==m."""
    # 1. Arrange
    # create two versions of the input. the second has the last token modified.
    x1 = torch.randn(BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)
    x2 = x1.clone()
    x2[:, -1, :] += 1.0  # modify the last token

    # 2. Act
    # if causality is working, the output for all tokens *except the last one*
    # should be identical for both inputs.
    output1, _kv = attention_module(x1, x1, x1, mask_B1LM=None)
    output2, _kv = attention_module(x2, x2, x2, mask_B1LM=None)

    # 3. Assert
    # check that outputs for tokens 0..T-2 are the same
    assert torch.allclose(output1[:, :-1, :], output2[:, :-1, :]), "causality is broken"
    # check that the output for the last token IS different
    assert not torch.allclose(output1[:, -1, :], output2[:, -1, :]), "change had no effect"


@pytest.mark.contract
def test_explicit_mask_is_respected(attention_module):
    """verifies that providing an explicit mask prevents attention to masked-out tokens."""
    # 1. Arrange
    # create two key/value pairs. the second has the last token modified.
    k1 = torch.randn(BATCH_SIZE_B, MEM_LEN_M, MODEL_DIM_D)
    v1 = torch.randn(BATCH_SIZE_B, MEM_LEN_M, MODEL_DIM_D)
    k2, v2 = k1.clone(), v1.clone()
    k2[:, -1, :] += 10.0  # big change to make it obvious

    query = torch.randn(BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)

    # create a mask that prevents attending to the LAST token in the memory sequence
    mask = torch.zeros(BATCH_SIZE_B, 1, 1, MEM_LEN_M)
    mask[:, :, :, -1] = -torch.inf  # use a large negative number for log-softmax masking

    # 2. Act
    # run both versions. since the last token is masked, the outputs should be identical.
    output1, _kv = attention_module(query, k1, v1, mask_B1LM=mask)
    output2, _kv = attention_module(query, k2, v2, mask_B1LM=mask)

    # 3. Assert
    assert torch.allclose(output1, output2, atol=1e-6), "explicit mask was ignored"


@pytest.mark.contract
def test_dropout_is_active_during_training(attention_module):
    """verifies dropout is on for .train() and off for .eval()."""
    # 1. Arrange
    # this test relies on dropout being non-zero.
    if attention_module.dropout.p == 0.0:
        _skip_test("dropout is zero, can't test its state-dependent behavior.")

    x = torch.randn(BATCH_SIZE_B, SEQ_LEN_T, MODEL_DIM_D)

    # 2. Act (Train Mode)
    attention_module.train()
    output1_train, _kv = attention_module(x, x, x)
    output2_train, _kv = attention_module(x, x, x)

    # 3. Assert (Train Mode)
    # with dropout, two forward passes on the same input should NOT be identical.
    assert not torch.allclose(output1_train, output2_train), "dropout is off during training"

    # 2. Act (Eval Mode)
    attention_module.eval()
    output1_eval, _kv = attention_module(x, x, x)
    output2_eval, _kv = attention_module(x, x, x)

    # 3. Assert (Eval Mode)
    # without dropout, they MUST be identical.
    assert torch.allclose(output1_eval, output2_eval), "dropout is on during eval"


# --- Level 3: @pytest.mark.regression ---
# slow, but vital. prevents silent numerical changes.
@pytest.mark.regression
def test_numerical_output_is_stable_without_rope(attention_module, golden_tensors_path):
    """golden tensor test to ensure mha output is numerically stable over time."""
    # 1. Arrange
    # this seed MUST match the one in the generation script for the weights to be identical.
    torch.manual_seed(1337)

    # re-instantiate the module to ensure weights are freshly initialized from the seed.
    # the fixture is good, but for regression we need PERFECT reproducibility.
    module = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=0.0, attn_bias=True, use_rope=False, context_window=128
    )
    module.eval()

    golden_file = golden_tensors_path / "attention_golden.pt"
    if not golden_file.exists():
        _fail_test(f"golden file not found: {golden_file}. run the generation script.")

    data = torch.load(golden_file)
    input_tensor = data["input"]
    expected_output = data["output"]

    # 2. Act
    with torch.no_grad():
        result, _kv = module(input_tensor, input_tensor, input_tensor)

    # 3. Assert
    assert torch.allclose(result, expected_output, atol=1e-6), "regression detected in mha layer"


@pytest.mark.regression
def test_numerical_output_is_stable_with_rope(attention_module_with_rope, golden_tensors_path):
    """golden tensor test for mha with rope."""
    # 1. Arrange
    # again, seed MUST match the generation script.
    torch.manual_seed(42)

    module = MultiHeadAttentionLayer(
        hid_dim=MODEL_DIM_D, n_heads=N_HEADS_H, dropout=0.0, attn_bias=True, use_rope=True, context_window=128
    )
    module.eval()

    golden_file = golden_tensors_path / "attention_rope_golden.pt"
    if not golden_file.exists():
        _fail_test(f"golden file not found: {golden_file}. run the generation script.")

    data = torch.load(golden_file)
    input_tensor = data["input"]
    expected_output = data["output"]

    # 2. Act
    with torch.no_grad():
        result, _kv = module(input_tensor, input_tensor, input_tensor)

    # 3. Assert
    assert torch.allclose(result, expected_output, atol=1e-6), "regression detected in mha+rope layer"


@pytest.mark.contract
def test_forward_with_kv_cache_contract(attention_module_with_rope):
    """contract: verifies shape logic when using the kv cache."""
    # 1. arrange
    # simulate a scenario where we have a cache of length 10 and we are passing one new token
    cache_len = 10
    new_len = 1
    head_dim = MODEL_DIM_D // N_HEADS_H

    # the query is just the new token(s)
    query = torch.randn(BATCH_SIZE_B, new_len, MODEL_DIM_D)
    # key and value are also just for the new token(s)
    key = torch.randn(BATCH_SIZE_B, new_len, MODEL_DIM_D)
    value = torch.randn(BATCH_SIZE_B, new_len, MODEL_DIM_D)

    # the cache from previous steps
    past_k = torch.randn(BATCH_SIZE_B, N_HEADS_H, cache_len, head_dim)
    past_v = torch.randn(BATCH_SIZE_B, N_HEADS_H, cache_len, head_dim)
    past_kv = (past_k, past_v)

    # 2. act
    output, present_kv = attention_module_with_rope(query, key, value, past_key_value=past_kv)
    present_k, present_v = present_kv

    # 3. assert
    # the output tensor should only have the length of the new query
    assert output.shape == (BATCH_SIZE_B, new_len, MODEL_DIM_D)

    # the new cache tensors should have the combined length
    expected_cache_len = cache_len + new_len
    assert present_k.shape == (BATCH_SIZE_B, N_HEADS_H, expected_cache_len, head_dim)
    assert present_v.shape == (BATCH_SIZE_B, N_HEADS_H, expected_cache_len, head_dim)
