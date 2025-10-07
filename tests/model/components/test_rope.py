import pytest
import torch

from directmultistep.exceptions import ModelConfigurationError
from directmultistep.model.components.rope import RotaryEmbedding


@pytest.mark.unit
def test_rotary_embedding_raises_on_odd_dimension():
    # 1. Arrange: Try to create RoPE with odd dimension
    head_dim = 5

    # 2. Act & Assert: Should raise ValueError
    with pytest.raises(ModelConfigurationError, match="RoPE dimension K=5 must be even"):
        RotaryEmbedding(head_dim=head_dim)


@pytest.mark.unit
def test_rotary_embedding_accepts_even_dimension():
    # 1. Arrange: Create RoPE with even dimension
    head_dim = 4

    # 2. Act: Instantiate the module
    rope = RotaryEmbedding(head_dim=head_dim)

    # 3. Assert: Should succeed and have correct attributes
    assert rope.head_dim == head_dim
    assert rope.base == 10000  # default value
    assert hasattr(rope, "inv_freq")


@pytest.mark.unit
def test_inv_freq_calculation_matches_expected_values():
    # 1. Arrange: Small dimension for easy verification
    head_dim = 4
    base = 10000
    rope = RotaryEmbedding(head_dim=head_dim, base=base)

    # Expected: 1 / (base^(2i / P)) for i in [0, 1] since head_dim=4, step=2
    expected = torch.tensor(
        [
            1.0 / (base ** (0 / head_dim)),  # i=0
            1.0 / (base ** (2 / head_dim)),  # i=1
        ]
    )

    # 2. Act: Get the computed inv_freq
    actual = rope.inv_freq

    # 3. Assert: Should match expected values
    torch.testing.assert_close(actual, expected)


@pytest.mark.contract
def test_forward_preserves_query_shape():
    # 1. Arrange: Create RoPE and sample tensors
    rope = RotaryEmbedding(head_dim=4)
    B, H, T, K = 2, 3, 5, 4
    q_BHTK = torch.randn(B, H, T, K)
    k_BHMK = torch.randn(B, H, T, K)  # Same seq length for simplicity

    # 2. Act: Forward pass
    q_rot, k_rot = rope(q_BHTK, k_BHMK)

    # 3. Assert: Shapes preserved
    assert q_rot.shape == q_BHTK.shape
    assert k_rot.shape == k_BHMK.shape


@pytest.mark.contract
def test_forward_handles_different_sequence_lengths():
    # 1. Arrange: Different seq lengths for q and k
    rope = RotaryEmbedding(head_dim=4)
    B, H, K = 2, 3, 4
    T, M = 5, 7  # Different lengths
    q_BHTK = torch.randn(B, H, T, K)
    k_BHMK = torch.randn(B, H, M, K)

    # 2. Act: Forward pass
    q_rot, k_rot = rope(q_BHTK, k_BHMK)

    # 3. Assert: Shapes preserved with original lengths
    assert q_rot.shape == (B, H, T, K)
    assert k_rot.shape == (B, H, M, K)


@pytest.mark.contract
def test_forward_handles_batch_and_head_dimensions():
    # 1. Arrange: Various batch and head sizes
    rope = RotaryEmbedding(head_dim=4)
    B, H, T, K = 1, 1, 3, 4  # Minimal
    q_BHTK = torch.randn(B, H, T, K)
    k_BHMK = torch.randn(B, H, T, K)

    # 2. Act: Forward pass
    q_rot, k_rot = rope(q_BHTK, k_BHMK)

    # 3. Assert: Shapes correct
    assert q_rot.shape == (B, H, T, K)
    assert k_rot.shape == (B, H, T, K)

    # Test larger dimensions
    B, H = 4, 8
    q_BHTK = torch.randn(B, H, T, K)
    k_BHMK = torch.randn(B, H, T, K)
    q_rot, k_rot = rope(q_BHTK, k_BHMK)
    assert q_rot.shape == (B, H, T, K)
    assert k_rot.shape == (B, H, T, K)


@pytest.mark.contract
def test_forward_preserves_dtype():
    # 1. Arrange: Test different dtypes
    rope = RotaryEmbedding(head_dim=4)
    B, H, T, K = 1, 1, 3, 4

    for dtype in [torch.float32, torch.float64]:
        q_BHTK = torch.randn(B, H, T, K, dtype=dtype)
        k_BHMK = torch.randn(B, H, T, K, dtype=dtype)

        # 2. Act: Forward pass
        q_rot, k_rot = rope(q_BHTK, k_BHMK)

        # 3. Assert: Dtype preserved
        assert q_rot.dtype == dtype
        assert k_rot.dtype == dtype


@pytest.mark.contract
def test_forward_preserves_device():
    # 1. Arrange: CPU tensors (keep fast for contract tests)
    rope = RotaryEmbedding(head_dim=4)
    B, H, T, K = 1, 1, 3, 4
    q_BHTK = torch.randn(B, H, T, K)
    k_BHMK = torch.randn(B, H, T, K)

    # 2. Act: Forward pass
    q_rot, k_rot = rope(q_BHTK, k_BHMK)

    # 3. Assert: Device preserved
    assert q_rot.device == q_BHTK.device
    assert k_rot.device == k_BHMK.device


@pytest.mark.contract
def test_cache_grows_with_longer_sequences():
    # 1. Arrange: Start with short sequence
    rope = RotaryEmbedding(head_dim=4)
    B, H, K = 1, 1, 4
    q_short = torch.randn(B, H, 3, K)
    k_short = torch.randn(B, H, 3, K)

    # 2. Act: Forward with short sequence
    rope(q_short, k_short)
    cached_len_after_short = rope._seq_len_cached

    # Forward with longer sequence
    q_long = torch.randn(B, H, 7, K)
    k_long = torch.randn(B, H, 7, K)
    rope(q_long, k_long)
    cached_len_after_long = rope._seq_len_cached

    # 3. Assert: Cache grew
    assert cached_len_after_long > cached_len_after_short
    assert cached_len_after_long == 7


@pytest.mark.contract
def test_cache_reuses_for_shorter_sequences():
    # 1. Arrange: First use longer sequence
    rope = RotaryEmbedding(head_dim=4)
    B, H, K = 1, 1, 4
    q_long = torch.randn(B, H, 10, K)
    k_long = torch.randn(B, H, 10, K)

    # 2. Act: Forward with long sequence first
    rope(q_long, k_long)
    cached_len_after_long = rope._seq_len_cached

    # Then shorter sequence
    q_short = torch.randn(B, H, 5, K)
    k_short = torch.randn(B, H, 5, K)
    rope(q_short, k_short)
    cached_len_after_short = rope._seq_len_cached

    # 3. Assert: Cache didn't shrink, still has capacity for longer sequences
    assert cached_len_after_short == cached_len_after_long


@pytest.mark.regression
def test_rope_rotation_matches_reference_implementation():
    # 1. Arrange: Load golden tensors and recreate same conditions
    import os

    golden_path = os.path.join(os.path.dirname(__file__), "..", "..", "testing_data", "rope_golden.pt")
    golden = torch.load(golden_path, weights_only=True)

    rope = RotaryEmbedding(head_dim=64, base=10000)
    q_BHTK = golden["q_input"]
    k_BHMK = golden["k_input"]

    # 2. Act: Get rotated outputs
    q_rot, k_rot = rope(q_BHTK, k_BHMK)

    # 3. Assert: Compare against golden outputs
    torch.testing.assert_close(q_rot, golden["q_rotated"])
    torch.testing.assert_close(k_rot, golden["k_rotated"])


@pytest.mark.regression
def test_rope_relative_position_invariance():
    # 1. Arrange: Validate that RoPE's output is invariant to absolute position,
    # given the same content vectors and relative distance.
    torch.manual_seed(123)
    B, H, K = 1, 1, 64
    rope = RotaryEmbedding(head_dim=K)

    # Create ONE query vector and ONE key vector
    q_vec = torch.randn(B, H, 1, K)
    k_vec = torch.randn(B, H, 1, K)

    # 2. Act: Calculate scores for two scenarios with the same relative distance (+2)

    # --- Scenario 1: q at pos 3, k at pos 5 ---
    # place our vectors into a sequence
    q_seq1 = torch.zeros(B, H, 10, K)
    k_seq1 = torch.zeros(B, H, 10, K)
    q_seq1[:, :, 3, :] = q_vec
    k_seq1[:, :, 5, :] = k_vec

    # apply rope
    q_rot1, k_rot1 = rope(q_seq1, k_seq1)

    # calculate the specific dot product
    score1 = torch.sum(q_rot1[:, :, 3, :] * k_rot1[:, :, 5, :])

    # --- Scenario 2: q at pos 7, k at pos 9 ---
    q_seq2 = torch.zeros(B, H, 10, K)
    k_seq2 = torch.zeros(B, H, 10, K)
    q_seq2[:, :, 7, :] = q_vec  # the SAME q_vec
    k_seq2[:, :, 9, :] = k_vec  # the SAME k_vec

    q_rot2, k_rot2 = rope(q_seq2, k_seq2)
    score2 = torch.sum(q_rot2[:, :, 7, :] * k_rot2[:, :, 9, :])

    # 3. Assert: The scores must be identical
    assert torch.allclose(score1, score2, atol=1e-6), (
        f"Scores should be identical for same content and relative distance, but got {score1} and {score2}"
    )

    # also assert they aren't the same as a different relative distance
    _, k_rot_pos6 = rope(k_seq1, k_seq1)  # use k at pos 6, relative dist +3
    score_diff_rel = torch.sum(q_rot1[:, :, 3, :] * k_rot_pos6[:, :, 6, :])
    assert not torch.allclose(score1, score_diff_rel), "Scores for different relative positions should not be identical"


@pytest.mark.unit
def test_different_base_values_produce_different_frequencies():
    # 1. Arrange: Two RoPE instances with different bases
    head_dim = 4
    rope1 = RotaryEmbedding(head_dim=head_dim, base=10000)
    rope2 = RotaryEmbedding(head_dim=head_dim, base=50000)

    # 2. Act: Get inv_freq buffers
    freq1 = rope1.inv_freq
    freq2 = rope2.inv_freq

    # 3. Assert: Should be different
    assert not torch.allclose(freq1, freq2)


@pytest.mark.contract
def test_zero_length_sequence_handling():
    # 1. Arrange: Zero length sequences
    rope = RotaryEmbedding(head_dim=4)
    B, H, K = 1, 1, 4
    q_BHTK = torch.randn(B, H, 0, K)  # T=0
    k_BHMK = torch.randn(B, H, 0, K)  # M=0

    # 2. Act & Assert: Should handle gracefully or raise clear error
    # Currently, this might fail due to tensor operations - let's see what happens
    try:
        q_rot, k_rot = rope(q_BHTK, k_BHMK)
        # If it succeeds, check shapes
        assert q_rot.shape == (B, H, 0, K)
        assert k_rot.shape == (B, H, 0, K)
    except Exception as e:
        # If it fails, ensure it's a clear error
        error_msg = str(e).lower()
        assert (
            "empty" in error_msg or "zero" in error_msg or "size" in error_msg or "cache not initialized" in error_msg
        )


@pytest.mark.regression
def test_rope_norm_preservation():
    # 1. Arrange: A rotation must not change a vector's L2 norm.
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=64)
    B, H, T, K = 2, 4, 10, 64
    x = torch.randn(B, H, T, K)

    # 2. Act: Apply RoPE
    x_rotated, _ = rope(x, x)  # only need to rotate one tensor

    # 3. Assert: Norms must be identical
    norm_before = torch.linalg.norm(x, dim=-1)
    norm_after = torch.linalg.norm(x_rotated, dim=-1)
    assert torch.allclose(norm_before, norm_after, atol=1e-5)


@pytest.mark.regression
def test_rope_is_identity_at_position_zero():
    # 1. Arrange: RoPE at position 0 should be a no-op.
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=64)
    B, H, T, K = 2, 4, 10, 64
    q = torch.randn(B, H, T, K)
    k = torch.randn(B, H, T, K)

    # 2. Act: Apply RoPE
    q_rot, k_rot = rope(q, k)

    # 3. Assert: The vectors at position 0 should be unchanged
    assert torch.allclose(q[:, :, 0, :], q_rot[:, :, 0, :], atol=1e-6)
    assert torch.allclose(k[:, :, 0, :], k_rot[:, :, 0, :], atol=1e-6)


@pytest.mark.regression
def test_rope_with_explicit_position_ids():
    # 1. Arrange: Test non-contiguous positions for a single query token,
    # simulating a step in autoregressive generation.
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=64)
    B, H, T, K = 1, 1, 1, 64
    q_vec = torch.randn(B, H, T, K)
    k_vec = torch.randn(B, H, T, K)  # Dummy key, needed for signature

    # Scenario: The query is at position 100
    position_ids = torch.tensor([[100]], dtype=torch.long)

    # 2. Act: Apply RoPE with explicit position_ids for the query.
    # We pass None for k's ids to use the default sequential behavior.
    q_rot_explicit, _ = rope(q_vec, k_vec, position_ids_q=position_ids, position_ids_k=None)

    # For comparison, get rotation at pos 100 from a long, contiguous sequence
    q_long_seq = torch.zeros(B, H, 101, K)
    q_long_seq[:, :, 100, :] = q_vec
    # The key tensor needs a matching seq_len for this reference calculation
    k_long_seq = torch.zeros(B, H, 101, K)
    q_long_rot, _ = rope(q_long_seq, k_long_seq)  # Use default pos_ids
    q_rot_ref = q_long_rot[:, :, 100:101, :]  # Slice the specific rotated vector

    # 3. Assert: The single rotation must match the one from the sequence
    assert torch.allclose(q_rot_explicit, q_rot_ref, atol=1e-6)


@pytest.mark.regression
def test_rope_kv_cache_scenario():
    # 1. Arrange: Simulate a generation step with a KV cache.
    # Query is one token at the current position, keys are all previous tokens.
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=64)
    B, H, K = 1, 1, 64

    current_pos = 50

    # Query: length 1, at `current_pos`
    q = torch.randn(B, H, 1, K)
    pos_q = torch.tensor([[current_pos]], dtype=torch.long)

    # Keys (from cache): length `current_pos`, at positions 0 to `current_pos - 1`
    k_cache = torch.randn(B, H, current_pos, K)
    pos_k = torch.arange(current_pos, dtype=torch.long).unsqueeze(0)

    # 2. Act: Apply RoPE with different, explicit position IDs
    q_rot_explicit, k_rot_explicit = rope(q, k_cache, position_ids_q=pos_q, position_ids_k=pos_k)

    # For comparison, generate reference rotations from full sequences
    # Reference for Q
    q_full_seq = torch.zeros(B, H, current_pos + 1, K)
    q_full_seq[:, :, current_pos, :] = q
    q_ref_rot, _ = rope(q_full_seq, q_full_seq)  # k is dummy
    q_ref = q_ref_rot[:, :, current_pos : current_pos + 1, :]

    # Reference for K
    k_full_seq = torch.zeros(B, H, current_pos, K)
    k_full_seq[:, :, :, :] = k_cache
    _, k_ref_rot = rope(k_full_seq, k_full_seq)  # q is dummy

    # 3. Assert: Both query and key rotations match their references
    assert torch.allclose(q_rot_explicit, q_ref, atol=1e-6)
    assert torch.allclose(k_rot_explicit, k_ref_rot, atol=1e-6)
