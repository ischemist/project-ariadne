"""
tests for directmultistep.evaluation.processing module.

tests the filter_and_deduplicate_beam function which post-processes beam search
outputs into valid, unique RouteNode objects.
"""

import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.processing import filter_and_deduplicate_beam
from directmultistep.types import SmilesStr


def _generation(*, query: str = "CCO", route: str, spec_fields: str = "") -> str:
    fields = f" {spec_fields}" if spec_fields else ""
    return f"(task (spec (query (mol {query})){fields}) (route {route}))"


@pytest.fixture
def simple_route() -> RouteNode:
    """a simple one-step route: CCO -> CC + O"""
    return RouteNode.from_s_expr("(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))").canonicalize()


@pytest.fixture
def simple_spec(simple_route: RouteNode) -> SynthesisSpec:
    """spec matching the simple_route."""
    return SynthesisSpec(
        query=simple_route.smiles,
        route_depth=simple_route.route_depth,
        required_leaves=simple_route.starting_materials,
    )


@pytest.fixture
def stock() -> set[SmilesStr]:
    """a stock containing CC, O, and N."""
    return {SmilesStr("CC"), SmilesStr("O"), SmilesStr("N")}


# --- filter_and_deduplicate_beam tests ---


@pytest.mark.unit
def test_filter_valid_route_passes_through(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    valid_route_sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    generation = _generation(
        route=valid_route_sexpr,
        spec_fields="(route_depth 1) (required_leaves (mol CC) (mol O))",
    )

    # 2. act
    results = filter_and_deduplicate_beam(generations=[generation], spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 1
    assert results[0].smiles == "CCO"
    assert set(results[0].starting_materials) == {"CC", "O"}


@pytest.mark.unit
def test_filter_invalid_syntax_is_filtered(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    invalid_generations = [
        "not even close to valid",
        "(task (spec (query (mol CCO))) (route (reaction (mol CCO) (children",  # unclosed parens
        "(task (spec (query (mol CCO))))",  # missing route
        "",  # empty string
    ]

    # 2. act
    results = filter_and_deduplicate_beam(generations=invalid_generations, spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_target_mismatch_is_filtered(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    wrong_target_generation = _generation(
        query="CCC",
        route="(reaction (mol CCC) (children (leaf (mol CC)) (leaf (mol C))))",
    )

    # 2. act
    results = filter_and_deduplicate_beam(generations=[wrong_target_generation], spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_route_depth_mismatch_is_filtered(stock: set[SmilesStr]):
    # 1. arrange
    # spec expects route_depth=2, but route has length=1
    spec_with_length = SynthesisSpec.from_str(query="CCO", route_depth=2)
    one_step_route = _generation(route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))")

    # 2. act
    results = filter_and_deduplicate_beam(generations=[one_step_route], spec=spec_with_length, stock=stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_missing_required_sm_is_filtered(stock: set[SmilesStr]):
    # 1. arrange
    # spec requires N as a starting material, but route uses CC and O
    spec_with_required_sm = SynthesisSpec.from_str(query="CCO", required_leaves=["N"])
    route_without_n = _generation(route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))")

    # 2. act
    results = filter_and_deduplicate_beam(generations=[route_without_n], spec=spec_with_required_sm, stock=stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_out_of_stock_is_filtered(simple_spec: SynthesisSpec):
    # 1. arrange
    # stock only has CC, but route needs CC and O
    limited_stock = {SmilesStr("CC")}
    route_needs_o = _generation(
        route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
        spec_fields="(route_depth 1) (required_leaves (mol CC) (mol O))",
    )

    # 2. act
    results = filter_and_deduplicate_beam(generations=[route_needs_o], spec=simple_spec, stock=limited_stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_no_stock_skips_stock_validation(simple_spec: SynthesisSpec):
    # 1. arrange
    route = _generation(
        route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
        spec_fields="(route_depth 1) (required_leaves (mol CC) (mol O))",
    )

    # 2. act - no stock provided
    results = filter_and_deduplicate_beam(generations=[route], spec=simple_spec, stock=None)

    # 3. assert - route should pass through despite no stock check
    assert len(results) == 1


@pytest.mark.unit
def test_filter_deduplicates_identical_routes(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    route = _generation(
        route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
        spec_fields="(route_depth 1) (required_leaves (mol CC) (mol O))",
    )
    duplicate_generations = [route, route, route]

    # 2. act
    results = filter_and_deduplicate_beam(generations=duplicate_generations, spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 1


@pytest.mark.unit
def test_filter_deduplicates_canonically_equivalent_routes(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    # same route but children in different order (canonicalization should make them equal)
    route_order_1 = _generation(
        route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
        spec_fields="(route_depth 1) (required_leaves (mol CC) (mol O))",
    )
    route_order_2 = _generation(
        route="(reaction (mol CCO) (children (leaf (mol O)) (leaf (mol CC))))",
        spec_fields="(route_depth 1) (required_leaves (mol O) (mol CC))",
    )

    # 2. act
    results = filter_and_deduplicate_beam(generations=[route_order_1, route_order_2], spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 1


@pytest.mark.unit
def test_filter_keeps_distinct_valid_routes(stock: set[SmilesStr]):
    # 1. arrange
    # two different valid routes to the same target
    spec = SynthesisSpec.from_str(query="CCO")

    route_1 = _generation(route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))")
    # different route structure (hypothetical alternative synthesis)
    route_2 = _generation(route="(reaction (mol CCO) (children (leaf (mol C)) (leaf (mol CO))))")

    # extend stock to include all needed materials
    extended_stock = {SmilesStr("CC"), SmilesStr("O"), SmilesStr("C"), SmilesStr("CO")}

    # 2. act
    results = filter_and_deduplicate_beam(generations=[route_1, route_2], spec=spec, stock=extended_stock)

    # 3. assert
    assert len(results) == 2


@pytest.mark.unit
def test_filter_returns_empty_on_all_invalid(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    all_bad = [
        "garbage",
        _generation(query="WRONG", route="(leaf (mol WRONG))"),
        "(task (spec (query (mol CCO))) (route (reaction (mol CCO) (children",
    ]

    # 2. act
    results = filter_and_deduplicate_beam(generations=all_bad, spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_mixed_valid_and_invalid(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    valid_route = _generation(
        route="(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
        spec_fields="(route_depth 1) (required_leaves (mol CC) (mol O))",
    )
    generations = [
        "garbage",
        valid_route,
        _generation(query="WRONG", route="(leaf (mol WRONG))"),
        valid_route,  # duplicate
        "(task (spec (query (mol CCO))) (route (reaction (mol CCO) (children",  # invalid syntax
    ]

    # 2. act
    results = filter_and_deduplicate_beam(generations=generations, spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 1
    assert results[0].smiles == "CCO"


@pytest.mark.unit
def test_filter_empty_generations_list(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    empty_generations: list[str] = []

    # 2. act
    results = filter_and_deduplicate_beam(generations=empty_generations, spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 0


@pytest.mark.unit
def test_filter_invalid_smiles_is_filtered(simple_spec: SynthesisSpec, stock: set[SmilesStr]):
    # 1. arrange
    invalid_smiles_generation = _generation(
        route="(reaction (mol CCO) (children (leaf (mol INVALID_SMILES_XYZ))))",
    )

    # 2. act
    results = filter_and_deduplicate_beam(generations=[invalid_smiles_generation], spec=simple_spec, stock=stock)

    # 3. assert
    assert len(results) == 0
