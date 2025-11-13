"""
Fixtures for RL module tests.

Naming Convention for Test Molecules:
- R = Root molecule (synthesis target)
- L1M1, L1M2 = Leaf at height 1, molecule 1, 2
- I1M1, I2M1 = Intermediate at height 1, 2, molecule 1
- Simple letters A, B, C, D for basic tests

These are test identifiers, not actual SMILES. Unit tests mock parse_and_canonicalize
to avoid RDKit validation. Integration tests use real SMILES (e.g., "C", "O", "CCO").
"""

import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.rl.reward import StockCheckReward
from directmultistep.types import SmilesStr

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
    """Simple spec for target R."""
    return SynthesisSpec(target=SmilesStr("R"))


@pytest.fixture
def spec_leaf_A() -> SynthesisSpec:
    """Spec for single leaf A."""
    return SynthesisSpec(target=SmilesStr("A"))


# =============================================================================
# Real SMILES Route String Fixtures (for integration tests)
# =============================================================================


@pytest.fixture
def route_real_1step_ethanol() -> str:
    """Real chemistry: CCO (ethanol) <- CC (ethane) + O (water)."""
    route = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    return f"<sos> (target CCO) {route} <eos>"


@pytest.fixture
def route_real_2step_multi() -> str:
    """Real SMILES with multi-step route."""
    route = (
        "(reaction (mol CNO) (children (reaction (mol CO) (children (leaf (mol C)) (leaf (mol O)))) (leaf (mol N))))"
    )
    return f"<sos> (target CNO) {route} <eos>"


@pytest.fixture
def route_real_invalid_smiles() -> str:
    """Route with invalid SMILES that will fail parsing."""
    route = "(reaction (mol INVALIDSMILES123) (children (leaf (mol C))))"
    return f"<sos> (target INVALIDSMILES123) {route} <eos>"


# =============================================================================
# Real SMILES Route String Fixtures - Partial Stock Test
# =============================================================================


@pytest.fixture
def route_real_1step_partial_stock() -> str:
    """Real chemistry: CCN (ethylamine) <- CC (ethane, in stock) + Cl (chlorine, NOT in stock).
    Tests shaped reward with partial stock using real SMILES."""
    route = "(reaction (mol CCN) (children (leaf (mol CC)) (leaf (mol Cl))))"
    return f"<sos> (target CCN) {route} <eos>"
