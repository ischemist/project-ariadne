import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.postprocessing import (
    filter_and_deduplicate_beam,
    is_route_valid_for_spec,
    is_route_valid_for_stock,
    parse_and_canonicalize,
)


@pytest.fixture
def valid_route() -> RouteNode:
    return RouteNode.from_s_expr("(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))").canonicalize()


@pytest.fixture
def valid_spec(valid_route: RouteNode) -> SynthesisSpec:
    return SynthesisSpec(
        target=valid_route.smiles,
        route_length=valid_route.route_length,
        required_sms=valid_route.starting_materials,
    )


@pytest.fixture
def stock() -> set[str]:
    return {"CC", "O", "N"}


# --- unit tests for individual predicates ---


def test_parse_and_canonicalize():
    # 1. arrange
    valid_sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    non_canon_sexpr = "(reaction (mol OCC) (children (leaf (mol C=C)) (leaf (mol O))))"
    invalid_syntax_sexpr = "(reaction (mol CCO)"
    invalid_smiles_sexpr = "(reaction (mol FAKE) (children (leaf (mol CC))))"

    # 2. act & 3. assert
    assert parse_and_canonicalize(valid_sexpr) is not None

    parsed_non_canon = parse_and_canonicalize(non_canon_sexpr)
    assert parsed_non_canon is not None
    assert parsed_non_canon.smiles == "CCO"  # check canonicalization
    assert parsed_non_canon.children[0].smiles == "C=C"

    assert parse_and_canonicalize(invalid_syntax_sexpr) is None
    assert parse_and_canonicalize(invalid_smiles_sexpr) is None


def test_is_route_valid_for_spec(valid_route: RouteNode, valid_spec: SynthesisSpec):
    # 1. arrange
    wrong_target_spec = SynthesisSpec(target="CCC")
    wrong_length_spec = SynthesisSpec(target="CCO", route_length=5)
    wrong_sms_spec = SynthesisSpec(target="CCO", required_sms=["N"])

    # 2. act & 3. assert
    assert is_route_valid_for_spec(valid_route, valid_spec) is True
    assert is_route_valid_for_spec(valid_route, wrong_target_spec) is False
    assert is_route_valid_for_spec(valid_route, wrong_length_spec) is False
    assert is_route_valid_for_spec(valid_route, wrong_sms_spec) is False


def test_is_route_valid_for_stock(valid_route: RouteNode, stock: set[str]):
    # 1. arrange
    out_of_stock_route = RouteNode.from_s_expr("(reaction (mol CCN) (children (leaf (mol CC)) (leaf (mol N))))")

    # 2. act & 3. assert
    assert is_route_valid_for_stock(valid_route, stock) is True
    assert is_route_valid_for_stock(out_of_stock_route, stock) is True  # CC and N are in stock

    # create a route with an out-of-stock material
    route_with_c = RouteNode(smiles="C", children=())
    assert is_route_valid_for_stock(route_with_c, stock) is False


# --- integration test for the coordinator ---


def test_filter_and_deduplicate_beam(valid_spec: SynthesisSpec, stock: set[str]):
    # 1. arrange
    valid_sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    out_of_stock_sexpr = "(reaction (mol C(C)C) (children (leaf (mol C)) (leaf (mol C))))"
    wrong_target_sexpr = "(reaction (mol CCC) (children (leaf (mol CC)) (leaf (mol C))))"

    generations = [
        valid_sexpr,
        "invalid syntax(",
        valid_sexpr,  # duplicate
        out_of_stock_sexpr,
        wrong_target_sexpr,
        "(leaf (mol FAKE))",  # invalid smiles
    ]

    # 2. act
    filtered_routes = filter_and_deduplicate_beam(
        generations=generations,
        spec=valid_spec,
        stock=stock,
    )

    # 3. assert
    assert len(filtered_routes) == 1
    assert filtered_routes[0].smiles == "CCO"
    assert filtered_routes[0].children[0].smiles == "CC"
