"""
Tests for the RL reward module.

This test suite comprehensively tests the StockCheckReward class, which calculates
rewards for generated synthesis routes based on stock availability.

Test organization:
- Unit tests use mocks to isolate reward calculation logic
- Integration tests use real SMILES to test end-to-end functionality
- Contract tests verify tensor properties and interface guarantees
- Edge case tests ensure robustness
"""

from unittest.mock import patch

import pytest
import torch

from directmultistep.data.representation import RouteNode
from directmultistep.rl.reward import StockCheckReward
from directmultistep.types import SmilesStr

# =============================================================================
# Unit Tests - Binary Reward (_calculate_binary_reward)
# =============================================================================


@pytest.mark.unit
def test_binary_reward_single_leaf_in_stock(reward_binary_simple, route_node_single_leaf_A, spec_leaf_A):
    """Binary reward for single leaf in stock should be 1.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_leaf_A, route_node_single_leaf_A)
        generations = ["<sos> (target A) (leaf (mol A)) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


@pytest.mark.unit
def test_binary_reward_single_leaf_out_of_stock(reward_binary_simple, route_node_single_leaf_D, spec_simple):
    """Binary reward for single leaf not in stock should be 0.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_single_leaf_D)
        generations = ["<sos> (target D) (leaf (mol D)) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_binary_reward_1step_all_in_stock(reward_binary_simple, route_node_1step_all_in_stock, spec_simple):
    """Binary reward for 1-step route with all materials in stock should be 1.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


@pytest.mark.unit
def test_binary_reward_1step_partial_stock(reward_binary_simple, route_node_1step_partial_stock, spec_simple):
    """Binary reward for 1-step route with some materials out of stock should be 0.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_partial_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_binary_reward_1step_none_in_stock(reward_binary_simple, route_node_1step_none_in_stock, spec_simple):
    """Binary reward for 1-step route with no materials in stock should be 0.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_none_in_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_binary_reward_2step_all_in_stock(reward_binary_simple, route_node_2step_all_in_stock, spec_simple):
    """Binary reward for 2-step route with all leaves in stock should be 1.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_2step_all_in_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


@pytest.mark.unit
def test_binary_reward_2step_partial_stock(reward_binary_simple, route_node_2step_partial_stock, spec_simple):
    """Binary reward for 2-step route with some leaves out of stock should be 0.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_2step_partial_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_binary_reward_none_route():
    """Binary reward for None route should be 0.0."""
    # Arrange
    stock = {SmilesStr("A")}
    reward_calc = StockCheckReward(stock=stock, use_reward_shaping=False, device="cpu")

    # Act
    result = reward_calc._calculate_binary_reward(None)

    # Assert
    assert result == 0.0


# =============================================================================
# Unit Tests - Shaped Reward (_calculate_shaped_reward)
# =============================================================================


@pytest.mark.unit
def test_shaped_reward_single_leaf_in_stock(reward_shaped_simple, route_node_single_leaf_A, spec_leaf_A):
    """Shaped reward for single leaf in stock should be 1.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_leaf_A, route_node_single_leaf_A)
        generations = ["<sos> (target A) (leaf (mol A)) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


@pytest.mark.unit
def test_shaped_reward_single_leaf_out_of_stock(reward_shaped_simple, route_node_single_leaf_D, spec_simple):
    """Shaped reward for single leaf not in stock should be 0.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_single_leaf_D)
        generations = ["<sos> (target D) (leaf (mol D)) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_shaped_reward_1step_all_in_stock(reward_shaped_simple, route_node_1step_all_in_stock, spec_simple):
    """Shaped reward for 1-step route with all materials in stock should be 1.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


@pytest.mark.unit
def test_shaped_reward_1step_partial_stock(reward_shaped_simple, route_node_1step_partial_stock, spec_simple):
    """Shaped reward for 1-step route with partial stock should be 0.5 (1 out of 2)."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_partial_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert torch.isclose(rewards[0], torch.tensor(0.5))


@pytest.mark.unit
def test_shaped_reward_1step_none_in_stock(reward_shaped_simple, route_node_1step_none_in_stock, spec_simple):
    """Shaped reward for 1-step route with no materials in stock should be 0.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_none_in_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_shaped_reward_1step_three_leaves_partial(reward_shaped_simple, spec_simple):
    """Shaped reward for route with 3 leaves, 2 in stock should be 2/3."""
    # Arrange
    route = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B)) (leaf (mol D))))")
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert torch.isclose(rewards[0], torch.tensor(2.0 / 3.0), atol=1e-6)


@pytest.mark.unit
def test_shaped_reward_2step_all_in_stock(reward_shaped_simple, route_node_2step_all_in_stock, spec_simple):
    """Shaped reward for 2-step route with all leaves in stock should be 1.0."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_2step_all_in_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


@pytest.mark.unit
def test_shaped_reward_2step_partial_stock(reward_shaped_simple, route_node_2step_partial_stock, spec_simple):
    """Shaped reward for 2-step route with 2/3 leaves in stock should be 2/3."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_2step_partial_stock)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert torch.isclose(rewards[0], torch.tensor(2.0 / 3.0), atol=1e-6)


@pytest.mark.unit
def test_shaped_reward_3step_complex(reward_shaped_simple, spec_simple):
    """Shaped reward for 3-step complex route with 3/4 leaves in stock should be 0.75."""
    # Arrange - R <- I1M1 + I1M2; I1M1 <- A + B; I1M2 <- C + D (A,B,C in stock; D out)
    route = RouteNode.from_s_expr(
        "(reaction (mol R) (children "
        "(reaction (mol I1M1) (children (leaf (mol A)) (leaf (mol B)))) "
        "(reaction (mol I1M2) (children (leaf (mol C)) (leaf (mol D))))))"
    )
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert torch.isclose(rewards[0], torch.tensor(0.75), atol=1e-6)


@pytest.mark.unit
def test_shaped_reward_none_route():
    """Shaped reward for None route should be 0.0."""
    # Arrange
    stock = {SmilesStr("A")}
    reward_calc = StockCheckReward(stock=stock, use_reward_shaping=True, device="cpu")

    # Act
    result = reward_calc._calculate_shaped_reward(None)

    # Assert
    assert result == 0.0


@pytest.mark.unit
def test_shaped_reward_empty_route():
    """Shaped reward for route with no leaves should be 0.0."""
    # Arrange
    stock = {SmilesStr("A")}
    reward_calc = StockCheckReward(stock=stock, use_reward_shaping=True, device="cpu")
    # Create a route with no children (shouldn't happen in practice)
    route = RouteNode(smiles=SmilesStr("R"), children=())

    # Act
    result = reward_calc._calculate_shaped_reward(route)

    # Assert
    assert result == 0.0


@pytest.mark.unit
def test_shaped_reward_duplicate_leaves(reward_shaped_simple, spec_simple):
    """Route with duplicate leaf molecules should count each occurrence."""
    # Arrange - Route: R <- A + A + B, all in stock, so 3/3 = 1.0
    route = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol A)) (leaf (mol B))))")
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route)
        generations = ["<sos> (target R) (reaction ...) <eos>"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 1.0


# =============================================================================
# Integration Tests - Batch Processing with Mocks
# =============================================================================


@pytest.mark.integration
def test_batch_processing_mixed_validity(
    reward_binary_simple,
    route_node_1step_all_in_stock,
    route_node_1step_partial_stock,
    spec_simple,
):
    """Test batch with valid and invalid routes."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        # First call: valid, all in stock
        # Second call: valid, partial stock
        # Third call: invalid syntax -> None
        mock_parse.side_effect = [
            (spec_simple, route_node_1step_all_in_stock),
            (spec_simple, route_node_1step_partial_stock),
            None,
        ]
        generations = ["gen1", "gen2", "gen3_invalid"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (3,)
        assert rewards[0].item() == 1.0  # all in stock
        assert rewards[1].item() == 0.0  # partial stock (binary is strict)
        assert rewards[2].item() == 0.0  # invalid


@pytest.mark.integration
def test_batch_processing_all_valid_binary(
    reward_binary_simple,
    route_node_1step_all_in_stock,
    route_node_1step_partial_stock,
    route_node_1step_none_in_stock,
    spec_simple,
):
    """Test batch with all valid routes using binary reward."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.side_effect = [
            (spec_simple, route_node_1step_all_in_stock),
            (spec_simple, route_node_1step_partial_stock),
            (spec_simple, route_node_1step_none_in_stock),
        ]
        generations = ["gen1", "gen2", "gen3"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (3,)
        assert rewards[0].item() == 1.0
        assert rewards[1].item() == 0.0
        assert rewards[2].item() == 0.0


@pytest.mark.integration
def test_batch_processing_all_valid_shaped(
    reward_shaped_simple,
    route_node_1step_all_in_stock,
    route_node_1step_partial_stock,
    route_node_1step_none_in_stock,
    spec_simple,
):
    """Test batch with all valid routes using shaped reward."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.side_effect = [
            (spec_simple, route_node_1step_all_in_stock),  # 2/2 = 1.0
            (spec_simple, route_node_1step_partial_stock),  # 1/2 = 0.5
            (spec_simple, route_node_1step_none_in_stock),  # 0/2 = 0.0
        ]
        generations = ["gen1", "gen2", "gen3"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (3,)
        assert rewards[0].item() == 1.0
        assert torch.isclose(rewards[1], torch.tensor(0.5))
        assert rewards[2].item() == 0.0


@pytest.mark.integration
def test_batch_processing_empty_batch(reward_binary_simple):
    """Test processing an empty batch."""
    # Arrange
    generations = []

    # Act
    rewards = reward_binary_simple(generations)

    # Assert
    assert rewards.shape == (0,)


@pytest.mark.integration
def test_batch_processing_all_invalid(reward_binary_simple):
    """Test batch where all generations fail to parse."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.side_effect = [None, None, None]
        generations = ["invalid1", "invalid2", "invalid3"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (3,)
        assert torch.all(rewards == 0.0)


# =============================================================================
# Contract Tests - Interface Guarantees
# =============================================================================


@pytest.mark.contract
def test_returns_tensor(reward_binary_simple, route_node_1step_all_in_stock, spec_simple):
    """Reward calculation should return a torch.Tensor."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert isinstance(rewards, torch.Tensor)


@pytest.mark.contract
def test_tensor_shape_matches_batch_size(reward_binary_simple, route_node_1step_all_in_stock, spec_simple):
    """Returned tensor shape should match batch size."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"] * 5

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (5,)
        assert len(rewards.shape) == 1  # 1D tensor


@pytest.mark.contract
def test_tensor_dtype_is_float32(reward_binary_simple, route_node_1step_all_in_stock, spec_simple):
    """Returned tensor dtype should be float32."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.dtype == torch.float32


@pytest.mark.contract
def test_tensor_device_matches_initialized_device(stock_simple, route_node_1step_all_in_stock, spec_simple):
    """Returned tensor should be on the device specified during initialization."""
    # Arrange
    reward_calc = StockCheckReward(stock=stock_simple, use_reward_shaping=False, device="cpu")
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        rewards = reward_calc(generations)

        # Assert
        assert rewards.device.type == "cpu"


@pytest.mark.contract
def test_deterministic_output(reward_binary_simple, route_node_1step_all_in_stock, spec_simple):
    """Same input should produce identical output."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        rewards1 = reward_binary_simple(generations)
        # Reset mock to return same value
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        rewards2 = reward_binary_simple(generations)

        # Assert
        assert torch.equal(rewards1, rewards2)


@pytest.mark.contract
def test_no_gradient_tracking(reward_binary_simple, route_node_1step_all_in_stock, spec_simple):
    """Rewards should not have gradients (no_grad context)."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.requires_grad is False


# =============================================================================
# Edge Cases & Error Handling
# =============================================================================


@pytest.mark.unit
def test_handles_parse_failure_gracefully(reward_binary_simple):
    """Parse failure (returns None) should result in 0.0 reward without crashing."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = None
        generations = ["invalid_syntax"]

        # Act
        rewards = reward_binary_simple(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


@pytest.mark.unit
def test_empty_stock_all_zero(route_node_1step_all_in_stock, spec_simple):
    """With empty stock, all routes should get 0.0 reward."""
    # Arrange
    empty_stock: set[SmilesStr] = set()
    reward_calc = StockCheckReward(stock=empty_stock, use_reward_shaping=False, device="cpu")
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        rewards = reward_calc(generations)

        # Assert
        assert rewards.shape == (1,)
        assert rewards[0].item() == 0.0


# =============================================================================
# Comparison Tests - Binary vs Shaped
# =============================================================================


@pytest.mark.unit
def test_binary_vs_shaped_all_in_stock(
    reward_binary_simple, reward_shaped_simple, route_node_1step_all_in_stock, spec_simple
):
    """Binary and shaped should agree (both 1.0) when all materials are in stock."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        generations = ["gen1"]

        # Act
        binary_rewards = reward_binary_simple(generations)
        mock_parse.return_value = (spec_simple, route_node_1step_all_in_stock)
        shaped_rewards = reward_shaped_simple(generations)

        # Assert
        assert binary_rewards[0].item() == 1.0
        assert shaped_rewards[0].item() == 1.0


@pytest.mark.unit
def test_binary_vs_shaped_none_in_stock(
    reward_binary_simple, reward_shaped_simple, route_node_1step_none_in_stock, spec_simple
):
    """Binary and shaped should agree (both 0.0) when no materials are in stock."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_none_in_stock)
        generations = ["gen1"]

        # Act
        binary_rewards = reward_binary_simple(generations)
        mock_parse.return_value = (spec_simple, route_node_1step_none_in_stock)
        shaped_rewards = reward_shaped_simple(generations)

        # Assert
        assert binary_rewards[0].item() == 0.0
        assert shaped_rewards[0].item() == 0.0


@pytest.mark.unit
def test_binary_vs_shaped_partial_stock(
    reward_binary_simple, reward_shaped_simple, route_node_1step_partial_stock, spec_simple
):
    """Binary and shaped should differ when only some materials are in stock."""
    # Arrange
    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.return_value = (spec_simple, route_node_1step_partial_stock)
        generations = ["gen1"]

        # Act
        binary_rewards = reward_binary_simple(generations)
        mock_parse.return_value = (spec_simple, route_node_1step_partial_stock)
        shaped_rewards = reward_shaped_simple(generations)

        # Assert
        assert binary_rewards[0].item() == 0.0  # Binary is strict
        assert torch.isclose(shaped_rewards[0], torch.tensor(0.5))  # Shaped gives partial credit


@pytest.mark.unit
def test_shaped_reward_gradient_from_zero_to_one(reward_shaped_simple, spec_simple):
    """Shaped reward should provide gradient: 0.0 -> 0.33 -> 0.67 -> 1.0."""
    # Arrange - create routes with increasing fraction of materials in stock (A,B,C in stock; D,E,F not)
    route_0_of_3 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol D)) (leaf (mol E)) (leaf (mol F))))")
    route_1_of_3 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol E)) (leaf (mol F))))")
    route_2_of_3 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B)) (leaf (mol F))))")
    route_3_of_3 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B)) (leaf (mol C))))")

    with patch("directmultistep.rl.reward.parse_and_canonicalize") as mock_parse:
        mock_parse.side_effect = [
            (spec_simple, route_0_of_3),
            (spec_simple, route_1_of_3),
            (spec_simple, route_2_of_3),
            (spec_simple, route_3_of_3),
        ]
        generations = ["gen1", "gen2", "gen3", "gen4"]

        # Act
        rewards = reward_shaped_simple(generations)

        # Assert
        assert rewards.shape == (4,)
        assert torch.isclose(rewards[0], torch.tensor(0.0), atol=1e-6)
        assert torch.isclose(rewards[1], torch.tensor(1.0 / 3.0), atol=1e-6)
        assert torch.isclose(rewards[2], torch.tensor(2.0 / 3.0), atol=1e-6)
        assert torch.isclose(rewards[3], torch.tensor(1.0), atol=1e-6)


# =============================================================================
# Integration Tests - Real SMILES (end-to-end)
# =============================================================================


@pytest.mark.integration
def test_real_smiles_binary_all_in_stock(reward_binary_real, route_real_1step_ethanol):
    """Test with real SMILES where all materials are in stock (no mocks)."""
    # Arrange - CC and O are in stock_real_molecules
    generations = [route_real_1step_ethanol]

    # Act
    rewards = reward_binary_real(generations)

    # Assert
    assert rewards.shape == (1,)
    assert rewards[0].item() == 1.0


@pytest.mark.integration
def test_real_smiles_shaped_reward(reward_shaped_real, route_real_1step_ethanol):
    """Test shaped reward with real SMILES (no mocks)."""
    # Arrange
    generations = [route_real_1step_ethanol]

    # Act
    rewards = reward_shaped_real(generations)

    # Assert
    assert rewards.shape == (1,)
    assert rewards[0].item() == 1.0


@pytest.mark.integration
def test_real_smiles_multi_step(reward_shaped_real, route_real_2step_multi):
    """Test real SMILES with multi-step route (no mocks)."""
    # Arrange - all leaves (C, O, N) are in stock_real_molecules
    generations = [route_real_2step_multi]

    # Act
    rewards = reward_shaped_real(generations)

    # Assert
    assert rewards.shape == (1,)
    assert rewards[0].item() == 1.0


@pytest.mark.integration
def test_real_smiles_shaped_partial_stock(reward_shaped_real, route_real_1step_partial_stock):
    """Test shaped reward with real SMILES where only some materials are in stock (no mocks)."""
    # Arrange - CC (ethane) is in stock, Cl (chlorine) is NOT -> 1/2 = 0.5
    generations = [route_real_1step_partial_stock]

    # Act
    rewards = reward_shaped_real(generations)

    # Assert
    assert rewards.shape == (1,)
    assert torch.isclose(rewards[0], torch.tensor(0.5))


@pytest.mark.integration
def test_real_smiles_canonicalization_integration(reward_binary_real):
    """Test that non-canonical SMILES are properly canonicalized (no mocks)."""
    # Arrange - OCC (non-canonical) should canonicalize to CCO
    # CC and O are in stock, so this should work
    route = "(reaction (mol OCC) (children (leaf (mol CC)) (leaf (mol O))))"
    generations = [f"<sos> (target OCC) {route} <eos>"]

    # Act
    rewards = reward_binary_real(generations)

    # Assert - parsing should succeed, leaves are in stock
    assert rewards.shape == (1,)
    assert rewards[0].item() == 1.0


@pytest.mark.integration
def test_real_smiles_invalid_smiles_fails_gracefully(reward_binary_real, route_real_invalid_smiles):
    """Test that invalid SMILES fail gracefully without crashing (no mocks)."""
    # Arrange
    generations = [route_real_invalid_smiles]

    # Act
    rewards = reward_binary_real(generations)

    # Assert - should return 0.0 for invalid SMILES
    assert rewards.shape == (1,)
    assert rewards[0].item() == 0.0


@pytest.mark.integration
def test_real_smiles_batch_mixed(reward_binary_real, route_real_1step_ethanol, route_real_invalid_smiles):
    """Test batch with mix of valid and invalid real SMILES (no mocks)."""
    # Arrange
    generations = [
        route_real_1step_ethanol,  # valid, all in stock -> 1.0
        route_real_invalid_smiles,  # invalid SMILES -> 0.0
        "(invalid syntax(",  # syntax error -> 0.0
    ]

    # Act
    rewards = reward_binary_real(generations)

    # Assert
    assert rewards.shape == (3,)
    assert rewards[0].item() == 1.0
    assert rewards[1].item() == 0.0
    assert rewards[2].item() == 0.0
