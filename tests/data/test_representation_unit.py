"""
unit tests for the `RouteNode` data structure.
"""

from typing import cast

import pytest

from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import RouteDict


@pytest.mark.unit
def test_route_node_from_dict_single_node(route_single_node: RouteDict):
    # 1. Arrange
    expected = RouteNode(smiles="CCO", children=())

    # 2. Act
    result = RouteNode.from_dict(route_single_node)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_dict_one_level(route_one_level: RouteDict):
    # 1. Arrange
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(smiles="CC", children=()),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_dict(route_one_level)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_dict_multi_level(route_multi_level: RouteDict):
    # 1. Arrange
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(
                smiles="CC",
                children=(RouteNode(smiles="C", children=()),),
            ),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_dict(route_multi_level)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_dict_raises_on_malformed_input():
    # 1. Arrange
    route_dict = cast(RouteDict, {"smile": "CCO"})  # incorrect key

    # 2. Act & 3. Assert
    with pytest.raises(RouteParsingError):
        RouteNode.from_dict(route_dict)


@pytest.mark.unit
def test_route_node_starting_materials(
    route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
):
    # 1. Arrange
    node_single = RouteNode.from_dict(route_single_node)
    node_one_level = RouteNode.from_dict(route_one_level)
    node_multi_level = RouteNode.from_dict(route_multi_level)

    # 2. Act
    result_single = node_single.starting_materials
    result_one_level = node_one_level.starting_materials
    result_multi_level = node_multi_level.starting_materials

    # 3. Assert
    assert result_single == ["CCO"]
    assert sorted(result_one_level) == sorted(["CC", "O"])
    assert sorted(result_multi_level) == sorted(["C", "O"])


@pytest.mark.unit
def test_route_node_route_length(
    route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
):
    # 1. Arrange
    node_single = RouteNode.from_dict(route_single_node)
    node_one_level = RouteNode.from_dict(route_one_level)
    node_multi_level = RouteNode.from_dict(route_multi_level)

    # 2. Act
    result_single = node_single.route_length
    result_one_level = node_one_level.route_length
    result_multi_level = node_multi_level.route_length

    # 3. Assert
    assert result_single == 0
    assert result_one_level == 1
    assert result_multi_level == 2


@pytest.mark.unit
def test_route_node_to_str_dict_single_node(route_single_node: RouteDict):
    # 1. Arrange
    node = RouteNode.from_dict(route_single_node)
    expected = "{'smiles':'CCO'}"

    # 2. Act
    result = node.to_str_dict()

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_to_str_dict_one_level(route_one_level: RouteDict):
    # 1. Arrange
    node = RouteNode.from_dict(route_one_level)
    expected = "{'smiles':'CCO','children':[{'smiles':'CC'},{'smiles':'O'}]}"

    # 2. Act
    result = node.to_str_dict()

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_to_str_dict_multi_level(route_multi_level: RouteDict):
    # 1. Arrange
    node = RouteNode.from_dict(route_multi_level)
    expected = "{'smiles':'CCO','children':[{'smiles':'CC','children':[{'smiles':'C'}]},{'smiles':'O'}]}"

    # 2. Act
    result = node.to_str_dict()

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_to_s_expr_single_node(route_single_node: RouteDict):
    # 1. Arrange
    node = RouteNode.from_dict(route_single_node)
    expected = "(leaf (mol CCO))"

    # 2. Act
    result = node.to_s_expr()

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_to_s_expr_one_level(route_one_level: RouteDict):
    # 1. Arrange
    node = RouteNode.from_dict(route_one_level)
    expected = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"

    # 2. Act
    result = node.to_s_expr()

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_to_s_expr_multi_level(route_multi_level: RouteDict):
    # 1. Arrange
    node = RouteNode.from_dict(route_multi_level)
    expected = "(reaction (mol CCO) (children (reaction (mol CC) (children (leaf (mol C)))) (leaf (mol O))))"

    # 2. Act
    result = node.to_s_expr()

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_s_expr_leaf():
    # 1. Arrange
    s_expr = "(leaf (mol CCO))"
    expected = RouteNode(smiles="CCO", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_s_expr_with_spaces():
    # 1. Arrange - tokenized format with spaces
    s_expr = "( reaction ( mol C C O ) ( children ( leaf ( mol C C ) ) ( leaf ( mol O ) ) ) )"
    expected = RouteNode(
        smiles="CCO",
        children=(
            RouteNode(smiles="CC", children=()),
            RouteNode(smiles="O", children=()),
        ),
    )

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_s_expr_complex_smiles():
    # 1. Arrange - SMILES with parentheses
    s_expr = "(leaf (mol CC(=O)Cl))"
    expected = RouteNode(smiles="CC(=O)Cl", children=())

    # 2. Act
    result = RouteNode.from_s_expr(s_expr)

    # 3. Assert
    assert result == expected


@pytest.mark.unit
def test_route_node_from_s_expr_roundtrip(
    route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
):
    # 1. Arrange
    nodes = [
        RouteNode.from_dict(route_single_node),
        RouteNode.from_dict(route_one_level),
        RouteNode.from_dict(route_multi_level),
    ]

    # 2. Act & 3. Assert
    for original_node in nodes:
        s_expr = original_node.to_s_expr()
        parsed_node = RouteNode.from_s_expr(s_expr)
        assert parsed_node == original_node


@pytest.mark.unit
def test_route_node_from_s_expr_invalid():
    # 1. Arrange
    invalid_cases = [
        ("", "empty S-expression"),
        ("(unknown (mol CCO))", "unknown node type"),
        ("(leaf CCO)", "expected 'mol' keyword"),
        ("(", "unexpected end of S-expression"),
    ]

    # 2. Act & 3. Assert
    for s_expr, expected_msg in invalid_cases:
        with pytest.raises(RouteParsingError, match=expected_msg):
            RouteNode.from_s_expr(s_expr)


@pytest.mark.unit
def test_route_node_parse_molecule_unexpected_end():
    # 1. Arrange
    from directmultistep.data.sexpr import Atom, List

    malformed_cases = [
        (List(elements=()), "expected 'mol' keyword"),
        (List(elements=(Atom(value="mol"),)), "expected 'mol' keyword"),
    ]

    # 2. Act & 3. Assert
    for tree, expected_msg in malformed_cases:
        with pytest.raises(RouteParsingError, match=expected_msg):
            RouteNode._parse_molecule_tree(tree)


@pytest.mark.unit
def test_route_node_parse_children_unexpected_end():
    # 1. Arrange
    from directmultistep.data.sexpr import Atom, List

    malformed_cases = [
        (List(elements=()), "children list cannot be empty"),
        (List(elements=(Atom(value="wrong"),)), "expected 'children' keyword"),
    ]

    # 2. Act & 3. Assert
    for tree, expected_msg in malformed_cases:
        with pytest.raises(RouteParsingError, match=expected_msg):
            RouteNode._parse_children_tree(tree)


class TestCanonicalize:
    """Test RouteNode.canonicalize method."""

    def test_canonicalize_simple_molecule(self):
        """Test canonicalizing a simple molecule."""
        route = RouteNode(smiles="CC(C)O", children=())
        canonical_route = route.canonicalize()

        # CC(C)O should become CC(C)O (already canonical)
        assert canonical_route.smiles == "CC(C)O"
        assert canonical_route.children == ()

    def test_canonicalize_route_with_children(self):
        """Test canonicalizing a route with children."""
        child1 = RouteNode(smiles="CCO", children=())
        child2 = RouteNode(smiles="CC(C)O", children=())
        route = RouteNode(smiles="CC(C)(C)O", children=(child1, child2))

        canonical_route = route.canonicalize()

        # All SMILES should be canonicalized
        assert canonical_route.smiles == "CC(C)(C)O"
        assert len(canonical_route.children) == 2
        assert canonical_route.children[0].smiles == "CCO"
        assert canonical_route.children[1].smiles == "CC(C)O"

    def test_canonicalize_empty_smiles(self):
        """Test canonicalizing a node with empty SMILES."""
        route = RouteNode(smiles="", children=())
        canonical_route = route.canonicalize()

        assert canonical_route.smiles == ""
        assert canonical_route.children == ()

    def test_canonicalize_preserves_structure(self):
        """Test that canonicalize preserves the route structure."""
        # Create a nested route
        leaf1 = RouteNode(smiles="CCO", children=())
        leaf2 = RouteNode(smiles="CC(C)O", children=())
        reaction = RouteNode(smiles="", children=(leaf1, leaf2))
        root = RouteNode(smiles="CC(C)(C)O", children=(reaction,))

        canonical_route = root.canonicalize()

        # Structure should be preserved
        assert canonical_route.smiles == "CC(C)(C)O"
        assert len(canonical_route.children) == 1
        reaction_child = canonical_route.children[0]
        assert reaction_child.smiles == ""
        assert len(reaction_child.children) == 2
        assert reaction_child.children[0].smiles == "CCO"
        assert reaction_child.children[1].smiles == "CC(C)O"


@pytest.mark.unit
def test_get_deepest_leaf_single_node(route_single_node: RouteDict):
    node = RouteNode.from_dict(route_single_node)

    result = node.get_deepest_leaf()

    assert result == "CCO"


@pytest.mark.unit
def test_get_deepest_leaf_one_level(route_one_level: RouteDict):
    node = RouteNode.from_dict(route_one_level)

    result = node.get_deepest_leaf()

    assert result in ["CC", "O"]


@pytest.mark.unit
def test_get_deepest_leaf_multi_level(route_multi_level: RouteDict):
    node = RouteNode.from_dict(route_multi_level)

    result = node.get_deepest_leaf()

    assert result == "C"


@pytest.mark.unit
def test_get_deepest_leaf_unbalanced_tree():
    leaf1 = RouteNode(smiles="A", children=())
    leaf2 = RouteNode(smiles="B", children=())
    level1 = RouteNode(smiles="C", children=(leaf1,))
    level2 = RouteNode(smiles="D", children=(level1,))
    root = RouteNode(smiles="E", children=(level2, leaf2))

    result = root.get_deepest_leaf()

    assert result == "A"
