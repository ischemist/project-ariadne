"""
Fixtures for RL module tests.

Naming Convention for Test Molecules:
- R = Query/root molecule
- L1M1, L1M2 = Leaf at height 1, molecule 1, 2
- I1M1, I2M1 = Intermediate at height 1, 2, molecule 1
- Simple letters A, B, C, D for basic tests

These are test identifiers, not actual SMILES. Unit tests mock parse_and_canonicalize
to avoid RDKit validation. Integration tests use real SMILES (e.g., "C", "O", "CCO").
"""

import pytest
import torch

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.rl.buffer import RLExperience
from directmultistep.rl.reward import StockCheckReward
from directmultistep.types import SmilesStr


def _generation(*, query: str, route: str) -> str:
    return f"<sos> (task (spec (query (mol {query}))) (route {route})) <eos>"


# =============================================================================
# Stock Fixtures
# =============================================================================


@pytest.fixture
def stock_simple() -> set[SmilesStr]:
    """Simple stock with test molecules A, B, C."""
    return {SmilesStr("A"), SmilesStr("B"), SmilesStr("C")}


@pytest.fixture
def stock_real_molecules() -> set[SmilesStr]:
    """Stock with real SMILES for integration tests."""
    return {
        SmilesStr("C"),  # methane
        SmilesStr("O"),  # water
        SmilesStr("N"),  # ammonia
        SmilesStr("CC"),  # ethane
    }


# =============================================================================
# Reward Calculator Fixtures
# =============================================================================


@pytest.fixture
def reward_binary_simple(stock_simple) -> StockCheckReward:
    """Binary reward calculator with simple test stock."""
    return StockCheckReward(stock=stock_simple, use_reward_shaping=False, device="cpu")


@pytest.fixture
def reward_shaped_simple(stock_simple) -> StockCheckReward:
    """Shaped reward calculator with simple test stock."""
    return StockCheckReward(stock=stock_simple, use_reward_shaping=True, device="cpu")


@pytest.fixture
def reward_binary_real(stock_real_molecules) -> StockCheckReward:
    """Binary reward calculator with real SMILES stock."""
    return StockCheckReward(stock=stock_real_molecules, use_reward_shaping=False, device="cpu")


@pytest.fixture
def reward_shaped_real(stock_real_molecules) -> StockCheckReward:
    """Shaped reward calculator with real SMILES stock."""
    return StockCheckReward(stock=stock_real_molecules, use_reward_shaping=True, device="cpu")


# =============================================================================
# RouteNode Fixtures (for mocking)
# =============================================================================


@pytest.fixture
def route_node_single_leaf_A() -> RouteNode:
    """Single leaf: A"""
    return RouteNode.from_s_expr("(leaf (mol A))")


@pytest.fixture
def route_node_single_leaf_D() -> RouteNode:
    """Single leaf: D (not in stock_simple)"""
    return RouteNode.from_s_expr("(leaf (mol D))")


@pytest.fixture
def route_node_1step_all_in_stock() -> RouteNode:
    """1-step: R <- A + B (both in stock_simple)"""
    return RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B))))")


@pytest.fixture
def route_node_1step_partial_stock() -> RouteNode:
    """1-step: R <- A + D (A in stock, D not)"""
    return RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol D))))")


@pytest.fixture
def route_node_1step_none_in_stock() -> RouteNode:
    """1-step: R <- D + E (neither in stock_simple)"""
    return RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol D)) (leaf (mol E))))")


@pytest.fixture
def route_node_2step_all_in_stock() -> RouteNode:
    """
    2-step convergent: R <- I1M1 + C
                       I1M1 <- A + B
    All leaves (A, B, C) in stock_simple.
    """
    return RouteNode.from_s_expr(
        "(reaction (mol R) (children (reaction (mol I1M1) (children (leaf (mol A)) (leaf (mol B)))) (leaf (mol C))))"
    )


@pytest.fixture
def route_node_2step_partial_stock() -> RouteNode:
    """
    2-step: R <- I1M1 + D
            I1M1 <- A + B
    Leaves: A (in), B (in), D (out) -> 2/3 in stock.
    """
    return RouteNode.from_s_expr(
        "(reaction (mol R) (children (reaction (mol I1M1) (children (leaf (mol A)) (leaf (mol B)))) (leaf (mol D))))"
    )


# =============================================================================
# SynthesisSpec Fixtures (for mocking)
# =============================================================================


@pytest.fixture
def spec_simple() -> SynthesisSpec:
    """Simple spec for query R."""
    return SynthesisSpec(query=SmilesStr("R"))


@pytest.fixture
def spec_leaf_A() -> SynthesisSpec:
    """Spec for single leaf A."""
    return SynthesisSpec(query=SmilesStr("A"))


# =============================================================================
# Real SMILES Route String Fixtures (for integration tests)
# =============================================================================


@pytest.fixture
def route_real_1step_ethanol() -> str:
    """Real chemistry: CCO (ethanol) <- CC (ethane) + O (water)."""
    route = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    return _generation(query="CCO", route=route)


@pytest.fixture
def route_real_2step_multi() -> str:
    """Real SMILES with multi-step route."""
    route = (
        "(reaction (mol CNO) (children (reaction (mol CO) (children (leaf (mol C)) (leaf (mol O)))) (leaf (mol N))))"
    )
    return _generation(query="CNO", route=route)


@pytest.fixture
def route_real_invalid_smiles() -> str:
    """Route with invalid SMILES that will fail parsing."""
    route = "(reaction (mol INVALIDSMILES123) (children (leaf (mol C))))"
    return _generation(query="INVALIDSMILES123", route=route)


# =============================================================================
# Real SMILES Route String Fixtures - Partial Stock Test
# =============================================================================


@pytest.fixture
def route_real_1step_partial_stock() -> str:
    """Real chemistry: CCN (ethylamine) <- CC (ethane, in stock) + Cl (chlorine, NOT in stock).
    Tests shaped reward with partial stock using real SMILES."""
    route = "(reaction (mol CCN) (children (leaf (mol CC)) (leaf (mol Cl))))"
    return _generation(query="CCN", route=route)


# =============================================================================
# GRPO Loss Test Fixtures
# =============================================================================


@pytest.fixture
def grpo_basic_inputs() -> dict:
    """Basic inputs for GRPO loss calculation with known properties.

    Returns a dict with:
    - log_probs_policy: shape (2, 4)
    - log_probs_reference: shape (2, 4)
    - advantages: shape (2,)
    - action_mask: shape (2, 4)
    - ppo_clip_eps: 0.2
    - kl_coeff: 0.1
    """
    import torch

    return {
        "log_probs_policy": torch.tensor(
            [
                [-0.5, -0.3, -0.4, -0.6],
                [-0.7, -0.2, -0.5, -0.3],
            ]
        ),
        "log_probs_reference": torch.tensor(
            [
                [-0.5, -0.3, -0.4, -0.6],
                [-0.7, -0.2, -0.5, -0.3],
            ]
        ),
        "advantages": torch.tensor([1.0, -0.5]),
        "action_mask": torch.ones(2, 4, dtype=torch.bool),
        "ppo_clip_eps": 0.2,
        "kl_coeff": 0.1,
    }


# =============================================================================
# RLExperience Fixtures (for buffer tests)
# =============================================================================


@pytest.fixture
def sample_rl_experience() -> RLExperience:
    """Minimal RLExperience for testing."""
    return RLExperience(
        sequence_ids_L=torch.tensor([1, 10, 20, 30, 2]),
        action_mask_L=torch.tensor([False, True, True, True]),  # Length L-1
        advantage=0.5,
        old_log_probs_L=torch.randn(4),  # Length L-1
        ref_log_probs_L=torch.randn(4),  # Length L-1
    )


@pytest.fixture
def sample_rl_experiences_varied_length() -> list[RLExperience]:
    """Multiple experiences with different sequence lengths for testing padding.

    Note: action_mask_L, old_log_probs_L, ref_log_probs_L are for labels (next token
    prediction), so they have length L-1 where L is the sequence length.
    """
    return [
        RLExperience(
            sequence_ids_L=torch.tensor([1, 10, 20, 2]),  # L=4
            action_mask_L=torch.tensor([False, True, True]),  # L-1=3
            advantage=0.3,
            old_log_probs_L=torch.randn(3),  # L-1=3
            ref_log_probs_L=torch.randn(3),  # L-1=3
        ),
        RLExperience(
            sequence_ids_L=torch.tensor([1, 15, 25, 35, 45, 2]),  # L=6
            action_mask_L=torch.tensor([False, False, True, True, True]),  # L-1=5
            advantage=-0.2,
            old_log_probs_L=torch.randn(5),  # L-1=5
            ref_log_probs_L=torch.randn(5),  # L-1=5
        ),
    ]
