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


@pytest.mark.unit
def test_parse_and_canonicalize():
    # 1. arrange
    route_sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    valid_full_sequence = f"<sos> (target CCO) {route_sexpr} <eos>"

    non_canon_route_sexpr = "(reaction (mol OCC) (children (leaf (mol C=C)) (leaf (mol O))))"
    non_canon_full_sequence = f"<sos> (target OCC) {non_canon_route_sexpr} <eos>"

    missing_target_sequence = f"<sos> {route_sexpr} <eos>"
    invalid_syntax_sequence = "<sos> (target CCO) (reaction (mol CCO) <eos>"
    invalid_smiles_sequence = "<sos> (target FAKE) (reaction (mol FAKE) (children (leaf (mol CC)))) <eos>"

    # 2. act & 3. assert
    assert parse_and_canonicalize(valid_full_sequence) is not None

    parsed_non_canon = parse_and_canonicalize(non_canon_full_sequence)
    assert parsed_non_canon is not None
    parsed_spec, parsed_route = parsed_non_canon
    assert isinstance(parsed_spec, SynthesisSpec)
    assert parsed_spec.target == "CCO"  # target is canonicalized from "OCC"
    assert isinstance(parsed_route, RouteNode)
    assert parsed_route.smiles == "CCO"  # check canonicalization
    assert parsed_route.children[0].smiles == "C=C"

    assert parse_and_canonicalize(missing_target_sequence) is None
    assert parse_and_canonicalize(invalid_syntax_sequence) is None
    assert parse_and_canonicalize(invalid_smiles_sequence) is None


@pytest.mark.unit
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


@pytest.mark.unit
def test_is_route_valid_for_stock(valid_route: RouteNode, stock: set[str]):
    # 1. arrange
    out_of_stock_route = RouteNode.from_s_expr("(reaction (mol CCN) (children (leaf (mol CC)) (leaf (mol N))))")

    # 2. act & 3. assert
    assert is_route_valid_for_stock(valid_route, stock) is True
    assert is_route_valid_for_stock(out_of_stock_route, stock) is True  # CC and N are in stock

    # create a route with an out-of-stock material
    route_with_c = RouteNode(smiles="C", children=())
    assert is_route_valid_for_stock(route_with_c, stock) is False


@pytest.mark.unit
def test_filter_and_deduplicate_beam(valid_spec: SynthesisSpec, stock: set[str]):
    # 1. arrange
    # the spec fixture has target="CCO", length=1, sms=["CC", "O"]
    prefix = "(target CCO) (route_length 1) (required_sms (mol CC) (mol O))"

    valid_route_sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    # this route is valid for the spec and in stock
    valid_full_sequence = f"{prefix} {valid_route_sexpr}"

    # this route is valid for the spec, but 'C' is not in stock
    out_of_stock_route_sexpr = "(reaction (mol CCO) (children (leaf (mol C)) (leaf (mol CO))))"
    out_of_stock_sequence = f"{prefix} {out_of_stock_route_sexpr}"

    # this route has the wrong target molecule
    wrong_target_route_sexpr = "(reaction (mol CCC) (children (leaf (mol CC)) (leaf (mol C))))"
    wrong_target_sequence = f"(target CCC) {wrong_target_route_sexpr}"

    generations = [
        valid_full_sequence,
        "invalid syntax(",
        valid_full_sequence,  # duplicate
        out_of_stock_sequence,
        wrong_target_sequence,
        "(target FAKE) (leaf (mol FAKE))",  # invalid smiles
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
