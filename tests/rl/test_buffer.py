"""
Unit tests for RL buffer components.

Tests the RLExperience dataclass, RolloutBuffer dataset, and rl_collate_fn.
Following the testing philosophy: these are unit tests since they test isolated
components without external dependencies or nn.Module instantiation.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from directmultistep.rl.buffer import RLExperience, RolloutBuffer, rl_collate_fn

# =============================================================================
# RLExperience Tests
# =============================================================================


@pytest.mark.unit
def test_rl_experience_creation():
    """RLExperience dataclass can be instantiated with correct fields."""
    # 1. Arrange
    seq_ids = torch.tensor([1, 10, 20, 30, 2])
    action_mask = torch.tensor([False, False, True, True, True])
    advantage = 0.5
    old_log_probs = torch.randn(5)
    ref_log_probs = torch.randn(5)

    # 2. Act
    exp = RLExperience(
        sequence_ids_L=seq_ids,
        action_mask_L=action_mask,
        advantage=advantage,
        old_log_probs_L=old_log_probs,
        ref_log_probs_L=ref_log_probs,
    )

    # 3. Assert
    assert torch.equal(exp.sequence_ids_L, seq_ids)
    assert torch.equal(exp.action_mask_L, action_mask)
    assert exp.advantage == advantage
    assert torch.equal(exp.old_log_probs_L, old_log_probs)
    assert torch.equal(exp.ref_log_probs_L, ref_log_probs)


@pytest.mark.unit
def test_rl_experience_stores_correct_types():
    """RLExperience stores tensors and scalar with correct types."""
    # 1. Arrange & Act
    exp = RLExperience(
        sequence_ids_L=torch.tensor([1, 2, 3], dtype=torch.long),
        action_mask_L=torch.tensor([True, False, True], dtype=torch.bool),
        advantage=1.5,
        old_log_probs_L=torch.tensor([-0.5, -0.3, -0.4], dtype=torch.float32),
        ref_log_probs_L=torch.tensor([-0.6, -0.2, -0.5], dtype=torch.float32),
    )

    # 3. Assert
    assert exp.sequence_ids_L.dtype == torch.long
    assert exp.action_mask_L.dtype == torch.bool
    assert isinstance(exp.advantage, float)
    assert exp.old_log_probs_L.dtype == torch.float32
    assert exp.ref_log_probs_L.dtype == torch.float32


# =============================================================================
# RolloutBuffer Tests
# =============================================================================


@pytest.mark.unit
def test_buffer_starts_empty():
    """RolloutBuffer initializes with length 0."""
    # 1. Arrange & 2. Act
    buffer = RolloutBuffer()

    # 3. Assert
    assert len(buffer) == 0


@pytest.mark.unit
def test_buffer_add_single_item(sample_rl_experience):
    """Adding a single experience increases buffer length to 1."""
    # 1. Arrange
    buffer = RolloutBuffer()

    # 2. Act
    buffer.add(sample_rl_experience)

    # 3. Assert
    assert len(buffer) == 1


@pytest.mark.unit
def test_buffer_add_multiple_items(sample_rl_experiences_varied_length):
    """Adding N experiences increases buffer length to N."""
    # 1. Arrange
    buffer = RolloutBuffer()
    experiences = sample_rl_experiences_varied_length

    # 2. Act
    for exp in experiences:
        buffer.add(exp)

    # 3. Assert
    assert len(buffer) == len(experiences)


@pytest.mark.unit
def test_buffer_getitem_returns_correct_experience(sample_rl_experiences_varied_length):
    """Buffer indexing returns the correct experience."""
    # 1. Arrange
    buffer = RolloutBuffer()
    experiences = sample_rl_experiences_varied_length
    for exp in experiences:
        buffer.add(exp)

    # 2. Act
    retrieved_first = buffer[0]
    retrieved_second = buffer[1]

    # 3. Assert
    assert torch.equal(retrieved_first.sequence_ids_L, experiences[0].sequence_ids_L)
    assert torch.equal(retrieved_second.sequence_ids_L, experiences[1].sequence_ids_L)
    assert retrieved_first.advantage == experiences[0].advantage
    assert retrieved_second.advantage == experiences[1].advantage


@pytest.mark.unit
def test_buffer_clear_empties_buffer(sample_rl_experiences_varied_length):
    """Buffer.clear() resets length to 0."""
    # 1. Arrange
    buffer = RolloutBuffer()
    for exp in sample_rl_experiences_varied_length:
        buffer.add(exp)
    assert len(buffer) > 0  # sanity check

    # 2. Act
    buffer.clear()

    # 3. Assert
    assert len(buffer) == 0


@pytest.mark.unit
def test_buffer_as_dataset(sample_rl_experiences_varied_length):
    """RolloutBuffer works as a PyTorch Dataset."""
    # 1. Arrange
    buffer = RolloutBuffer()
    for exp in sample_rl_experiences_varied_length:
        buffer.add(exp)

    # 2. Act
    # Create a DataLoader with custom collate (verifies Dataset protocol)
    # Use identity collate to just return the batch as-is
    loader = DataLoader(buffer, batch_size=1, shuffle=False, collate_fn=lambda batch: batch)
    batches = list(loader)

    # 3. Assert
    assert len(batches) == len(sample_rl_experiences_varied_length)
    # First batch should contain the first experience
    first_batch_exp = batches[0][0]
    assert torch.equal(first_batch_exp.sequence_ids_L, sample_rl_experiences_varied_length[0].sequence_ids_L)


# =============================================================================
# rl_collate_fn Tests
# =============================================================================


@pytest.mark.unit
def test_collate_fn_single_experience(sample_rl_experience):
    """Collate function works with batch size 1."""
    # 1. Arrange
    batch = [sample_rl_experience]
    pad_id = 0

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    assert "input_ids_NL" in result
    assert "action_mask_NL" in result
    assert "old_log_probs_NL" in result
    assert "ref_log_probs_NL" in result
    assert "advantages_N" in result

    # Check shapes (N=1, L_seq=5, L_logp=4)
    # action_mask and log_probs are for labels (next-token prediction), so L-1
    assert result["input_ids_NL"].shape == (1, 5)
    assert result["action_mask_NL"].shape == (1, 4)
    assert result["old_log_probs_NL"].shape == (1, 4)
    assert result["ref_log_probs_NL"].shape == (1, 4)
    assert result["advantages_N"].shape == (1,)


@pytest.mark.unit
def test_collate_fn_multiple_experiences(sample_rl_experiences_varied_length):
    """Collate function works with batch size > 1."""
    # 1. Arrange
    batch = sample_rl_experiences_varied_length
    pad_id = 0

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    # Check shapes (N=2, L_max_seq=6 since second sequence has length 6)
    # action_mask and log_probs are for labels (next-token prediction), so L_max-1=5
    assert result["input_ids_NL"].shape == (2, 6)
    assert result["action_mask_NL"].shape == (2, 5)
    assert result["old_log_probs_NL"].shape == (2, 5)
    assert result["ref_log_probs_NL"].shape == (2, 5)
    assert result["advantages_N"].shape == (2,)


@pytest.mark.unit
def test_collate_fn_pads_sequences_correctly(sample_rl_experiences_varied_length):
    """Collate function pads shorter sequences with pad_token_id."""
    # 1. Arrange
    batch = sample_rl_experiences_varied_length
    pad_id = 99  # Use distinctive pad value

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    # First sequence (len 4) should be padded to match second (len 6)
    # Positions 4 and 5 should contain pad_id
    assert result["input_ids_NL"][0, 4] == pad_id
    assert result["input_ids_NL"][0, 5] == pad_id

    # Second sequence should not have padding (it's the longest)
    # All positions should match original
    assert torch.equal(result["input_ids_NL"][1], sample_rl_experiences_varied_length[1].sequence_ids_L)


@pytest.mark.unit
def test_collate_fn_pads_masks_with_false(sample_rl_experiences_varied_length):
    """Collate function pads action masks with False."""
    # 1. Arrange
    batch = sample_rl_experiences_varied_length
    pad_id = 0

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    # First sequence has L=4, so mask has L-1=3, padded to L_max-1=5
    # Padded positions (3, 4) should be False
    assert not result["action_mask_NL"][0, 3]
    assert not result["action_mask_NL"][0, 4]

    # Original mask values should be preserved
    assert torch.equal(result["action_mask_NL"][1], sample_rl_experiences_varied_length[1].action_mask_L)


@pytest.mark.unit
def test_collate_fn_pads_log_probs_with_zero(sample_rl_experiences_varied_length):
    """Collate function pads log probs with 0.0."""
    # 1. Arrange
    batch = sample_rl_experiences_varied_length
    pad_id = 0

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    # First sequence has L=4, so log_probs has L-1=3, padded to L_max-1=5
    # Padded positions (3, 4) should be 0.0
    assert result["old_log_probs_NL"][0, 3] == 0.0
    assert result["old_log_probs_NL"][0, 4] == 0.0
    assert result["ref_log_probs_NL"][0, 3] == 0.0
    assert result["ref_log_probs_NL"][0, 4] == 0.0


@pytest.mark.unit
def test_collate_fn_preserves_advantages(sample_rl_experiences_varied_length):
    """Collate function creates correct advantages tensor."""
    # 1. Arrange
    batch = sample_rl_experiences_varied_length
    pad_id = 0

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    expected_advantages = torch.tensor(
        [exp.advantage for exp in sample_rl_experiences_varied_length], dtype=torch.float32
    )
    assert torch.equal(result["advantages_N"], expected_advantages)


@pytest.mark.unit
def test_collate_fn_output_shapes():
    """Collate function outputs have correct shapes (N, L_max) or (N,)."""
    # 1. Arrange
    # Create 3 experiences with sequence lengths 3, 5, 4
    # action_mask and log_probs have length L-1 (for next-token prediction)
    batch = [
        RLExperience(
            sequence_ids_L=torch.tensor([1, 2, 3]),  # L=3
            action_mask_L=torch.tensor([True, True]),  # L-1=2
            advantage=0.1,
            old_log_probs_L=torch.randn(2),  # L-1=2
            ref_log_probs_L=torch.randn(2),  # L-1=2
        ),
        RLExperience(
            sequence_ids_L=torch.tensor([1, 2, 3, 4, 5]),  # L=5
            action_mask_L=torch.tensor([True, True, True, True]),  # L-1=4
            advantage=0.2,
            old_log_probs_L=torch.randn(4),  # L-1=4
            ref_log_probs_L=torch.randn(4),  # L-1=4
        ),
        RLExperience(
            sequence_ids_L=torch.tensor([1, 2, 3, 4]),  # L=4
            action_mask_L=torch.tensor([True, True, True]),  # L-1=3
            advantage=0.3,
            old_log_probs_L=torch.randn(3),  # L-1=3
            ref_log_probs_L=torch.randn(3),  # L-1=3
        ),
    ]
    pad_id = 0

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    N = 3
    L_max_seq = 5  # longest sequence
    L_max_logp = 4  # L_max_seq - 1
    assert result["input_ids_NL"].shape == (N, L_max_seq)
    assert result["action_mask_NL"].shape == (N, L_max_logp)
    assert result["old_log_probs_NL"].shape == (N, L_max_logp)
    assert result["ref_log_probs_NL"].shape == (N, L_max_logp)
    assert result["advantages_N"].shape == (N,)


@pytest.mark.unit
def test_collate_fn_with_different_pad_tokens():
    """Collate function uses the provided pad_token_id correctly."""
    # 1. Arrange
    # action_mask and log_probs have length L-1 (for next-token prediction)
    batch = [
        RLExperience(
            sequence_ids_L=torch.tensor([10, 20]),  # L=2
            action_mask_L=torch.tensor([True]),  # L-1=1
            advantage=0.5,
            old_log_probs_L=torch.randn(1),  # L-1=1
            ref_log_probs_L=torch.randn(1),  # L-1=1
        ),
        RLExperience(
            sequence_ids_L=torch.tensor([30, 40, 50, 60]),  # L=4
            action_mask_L=torch.tensor([True, True, True]),  # L-1=3
            advantage=-0.5,
            old_log_probs_L=torch.randn(3),  # L-1=3
            ref_log_probs_L=torch.randn(3),  # L-1=3
        ),
    ]
    pad_id = 999

    # 2. Act
    result = rl_collate_fn(batch, pad_id)

    # 3. Assert
    # First sequence should be padded with 999
    assert result["input_ids_NL"][0, 2] == pad_id
    assert result["input_ids_NL"][0, 3] == pad_id
