"""
unit tests for the `RouteNode` data structure.
"""

from typing import cast

import pytest

from directmultistep.data.representation import PermutationStrategy, RouteNode
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import RouteDict


class TestFromDict:
    @pytest.mark.unit
    def test_route_node_from_dict_single_node(self, route_single_node: RouteDict):
        # 1. Arrange
        expected = RouteNode(smiles="CCO", children=())

        # 2. Act
        result = RouteNode.from_dict(route_single_node)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_route_node_from_dict_one_level(self, route_one_level: RouteDict):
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
    def test_route_node_from_dict_multi_level(self, route_multi_level: RouteDict):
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
    def test_route_node_from_dict_raises_on_malformed_input(self):
        # 1. Arrange
        route_dict = cast(RouteDict, {"smile": "CCO"})  # incorrect key

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError):
            RouteNode.from_dict(route_dict)

    @pytest.mark.unit
    def test_route_node_starting_materials(
        self, route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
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
        self, route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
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
    def test_route_node_to_str_dict_single_node(self, route_single_node: RouteDict):
        # 1. Arrange
        node = RouteNode.from_dict(route_single_node)
        expected = "{'smiles':'CCO'}"

        # 2. Act
        result = node.to_str_dict()

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_route_node_to_str_dict_one_level(self, route_one_level: RouteDict):
        # 1. Arrange
        node = RouteNode.from_dict(route_one_level)
        expected = "{'smiles':'CCO','children':[{'smiles':'CC'},{'smiles':'O'}]}"

        # 2. Act
        result = node.to_str_dict()

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_route_node_to_str_dict_multi_level(self, route_multi_level: RouteDict):
        # 1. Arrange
        node = RouteNode.from_dict(route_multi_level)
        expected = "{'smiles':'CCO','children':[{'smiles':'CC','children':[{'smiles':'C'}]},{'smiles':'O'}]}"

        # 2. Act
        result = node.to_str_dict()

        # 3. Assert
        assert result == expected


class ToSExpr:
    @pytest.mark.unit
    def test_route_node_to_s_expr_single_node(self, route_single_node: RouteDict):
        # 1. Arrange
        node = RouteNode.from_dict(route_single_node)
        expected = "(leaf (mol CCO))"

        # 2. Act
        result = node.to_s_expr()

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_route_node_to_s_expr_one_level(self, route_one_level: RouteDict):
        # 1. Arrange
        node = RouteNode.from_dict(route_one_level)
        expected = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"

        # 2. Act
        result = node.to_s_expr()

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_route_node_to_s_expr_multi_level(self, route_multi_level: RouteDict):
        # 1. Arrange
        node = RouteNode.from_dict(route_multi_level)
        expected = "(reaction (mol CCO) (children (reaction (mol CC) (children (leaf (mol C)))) (leaf (mol O))))"

        # 2. Act
        result = node.to_s_expr()

        # 3. Assert
        assert result == expected


def test_route_node_to_dict():
    # 1. arrange
    route_sexpr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
    route = RouteNode.from_s_expr(route_sexpr)
    expected_dict = {
        "smiles": "CCO",
        "children": [
            {"smiles": "CC"},
            {"smiles": "O"},
        ],
    }

    # 2. act
    result_dict = route.to_dict()

    # 3. assert
    assert result_dict == expected_dict


def test_route_node_to_dict_leaf():
    # 1. arrange
    route = RouteNode(smiles="C1CC1", children=())
    expected = {"smiles": "C1CC1"}

    # 2. act
    result = route.to_dict()

    # 3. assert
    assert result == expected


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


class TestPermutations:
    """tests for the get_single_permutation method and its strategies."""

    @pytest.mark.unit
    def test_permute_leaf_node_returns_self(self):
        # 1. Arrange
        leaf = RouteNode(smiles="A", children=())

        # 2. Act & 3. Assert
        assert leaf.get_single_permutation(PermutationStrategy.FULL) is leaf
        assert leaf.get_single_permutation(PermutationStrategy.ROOT_ONLY) is leaf
        assert leaf.get_single_permutation(PermutationStrategy.DEEPEST_ONLY) is leaf

    @pytest.mark.unit
    def test_permute_linear_tree_returns_self(self):
        # 1. Arrange
        linear_tree = RouteNode.from_s_expr("(reaction (mol A) (children (leaf (mol B))))")

        # 2. Act & 3. Assert
        assert linear_tree.get_single_permutation(PermutationStrategy.FULL) == linear_tree
        assert linear_tree.get_single_permutation(PermutationStrategy.ROOT_ONLY) == linear_tree
        assert linear_tree.get_single_permutation(PermutationStrategy.DEEPEST_ONLY) == linear_tree

    @pytest.mark.unit
    def test_permute_root_only_shuffles_root_children(self, root_only_permutable_route: RouteNode):
        # 1. Arrange
        original = root_only_permutable_route
        # original children: a, b, c
        expected = RouteNode.from_s_expr(
            "(reaction (mol root) (children (leaf (mol c)) (leaf (mol a)) (leaf (mol b))))"
        )

        # 2. Act
        permuted = original.get_single_permutation(PermutationStrategy.ROOT_ONLY)

        # 3. Assert
        assert permuted == expected

    @pytest.mark.unit
    def test_permute_root_only_ignores_deeper_levels(self, deep_permutable_route: RouteNode):
        # 1. Arrange
        original = deep_permutable_route
        # original root children: L1A, L1B
        # original L1A children: L2A, L2B
        expected = RouteNode.from_s_expr(
            # root children are permuted (L1B, L1A)
            # L1A children are NOT permuted (L2A, L2B)
            "(reaction (mol root) (children (leaf (mol L1B)) (reaction (mol L1A) (children (leaf (mol L2A)) (leaf (mol L2B))))))"
        )

        # 2. Act
        permuted = original.get_single_permutation(PermutationStrategy.ROOT_ONLY)

        # 3. Assert
        assert permuted == expected

    @pytest.mark.unit
    def test_permute_full_shuffles_all_levels(self, deep_permutable_route: RouteNode):
        # 1. Arrange
        original = deep_permutable_route
        expected = RouteNode.from_s_expr(
            # root children permuted: L1B, L1A
            # L1A children also permuted: L2B, L2A
            "(reaction (mol root) (children (leaf (mol L1B)) (reaction (mol L1A) (children (leaf (mol L2B)) (leaf (mol L2A))))))"
        )

        # 2. Act
        permuted = original.get_single_permutation(PermutationStrategy.FULL)

        # 3. Assert
        assert permuted == expected

    @pytest.mark.unit
    def test_permute_deepest_only_shuffles_only_deepest_level(self, deep_permutable_route: RouteNode):
        # 1. Arrange
        original = deep_permutable_route
        # deepest shuffle point is L1A (depth 1), as root is depth 0.
        expected = RouteNode.from_s_expr(
            # root children NOT permuted: L1A, L1B
            # L1A children ARE permuted: L2B, L2A
            "(reaction (mol root) (children (reaction (mol L1A) (children (leaf (mol L2B)) (leaf (mol L2A)))) (leaf (mol L1B))))"
        )

        # 2. Act
        permuted = original.get_single_permutation(PermutationStrategy.DEEPEST_ONLY)

        # 3. Assert
        assert permuted == expected

    @pytest.mark.unit
    def test_permute_deepest_only_on_flat_route_is_root_only(self, root_only_permutable_route: RouteNode):
        # 1. Arrange
        original = root_only_permutable_route
        expected_root_only = original.get_single_permutation(PermutationStrategy.ROOT_ONLY)

        # 2. Act
        permuted_deepest = original.get_single_permutation(PermutationStrategy.DEEPEST_ONLY)

        # 3. Assert
        assert permuted_deepest == expected_root_only


class TestEquality:
    @pytest.mark.unit
    def test_routenode_equality_with_identical_structure(self):
        """tests that two nodes created from the exact same structure are equal."""
        # 1. arrange
        s_expr = "(reaction (mol R) (children (leaf (mol A)) (leaf (mol B))))"
        node1 = RouteNode.from_s_expr(s_expr)
        node2 = RouteNode.from_s_expr(s_expr)

        # 2. act & 3. assert
        assert node1 == node2
        assert hash(node1) == hash(node2)

    @pytest.mark.unit
    def test_routenode_equality_is_order_agnostic_for_children(self):
        """
        tests the core requirement: equality holds if children are permuted.
        this is the primary purpose of the custom __eq__ method.
        """
        # 1. arrange
        s_expr_1 = "(reaction (mol R) (children (leaf (mol A)) (leaf (mol B)) (leaf (mol C))))"
        s_expr_2_permuted = "(reaction (mol R) (children (leaf (mol C)) (leaf (mol A)) (leaf (mol B))))"
        node1 = RouteNode.from_s_expr(s_expr_1)
        node2 = RouteNode.from_s_expr(s_expr_2_permuted)

        # 2. act & 3. assert
        assert node1 == node2
        assert hash(node1) == hash(node2)

    @pytest.mark.unit
    def test_routenode_equality_is_order_agnostic_recursively(self):
        """tests that order-agnostic comparison works on nested children."""
        # 1. arrange
        s_expr_1 = "(reaction (mol R) (children (reaction (mol L1A) (children (leaf (mol L2A)) (leaf (mol L2B)))) (leaf (mol L1B))))"
        # permute both the root children and the nested children of L1A
        s_expr_2_permuted = "(reaction (mol R) (children (leaf (mol L1B)) (reaction (mol L1A) (children (leaf (mol L2B)) (leaf (mol L2A))))))"
        node1 = RouteNode.from_s_expr(s_expr_1)
        node2 = RouteNode.from_s_expr(s_expr_2_permuted)

        # 2. act & 3. assert
        assert node1 == node2
        assert hash(node1) == hash(node2)

    @pytest.mark.unit
    def test_routenode_inequality_with_different_root_smiles(self):
        """tests that nodes with different root smiles are not equal."""
        # 1. arrange
        node1 = RouteNode.from_s_expr("(reaction (mol ROOT_A) (children (leaf (mol A))))")
        node2 = RouteNode.from_s_expr("(reaction (mol ROOT_B) (children (leaf (mol A))))")

        # 2. act & 3. assert
        assert node1 != node2

    @pytest.mark.unit
    def test_routenode_inequality_with_different_number_of_children(self):
        """tests that nodes with a different number of children are not equal."""
        # 1. arrange
        node1 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B))))")
        node2 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A))))")

        # 2. act & 3. assert
        assert node1 != node2

    @pytest.mark.unit
    def test_routenode_inequality_with_different_children(self):
        """tests that nodes with different children (but same count) are not equal."""
        # 1. arrange
        node1 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B))))")
        node2 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol C))))")

        # 2. act & 3. assert
        assert node1 != node2
        # hashes *should* be different. a collision is astronomically unlikely.
        assert hash(node1) != hash(node2)

    @pytest.mark.unit
    def test_routenode_equality_handles_duplicate_children_correctly(self):
        """
        tests that multiset comparison works. a node with (A, A, B) is not
        equal to a node with (A, B, B). a naive set comparison would fail this test.
        """
        # 1. arrange
        node1 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol A)) (leaf (mol B))))")
        node2 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B)) (leaf (mol B))))")
        node3 = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol B)) (leaf (mol A)) (leaf (mol A))))")

        # 2. act & 3. assert
        assert node1 != node2
        assert node1 == node3
        assert hash(node1) == hash(node3)

    @pytest.mark.unit
    def test_routenode_works_as_member_of_set_and_dict_key(self):
        """
        verifies that __eq__ and __hash__ are implemented correctly for use in
        hash-based collections like sets and dictionaries.
        """
        # 1. arrange
        # create three routes, where two are semantically identical but textually permuted
        route_a = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol B))))")
        route_b_permuted = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol B)) (leaf (mol A))))")
        route_c_different = RouteNode.from_s_expr("(reaction (mol R) (children (leaf (mol A)) (leaf (mol C))))")

        # 2. act
        route_set = {route_a, route_b_permuted, route_c_different}
        route_dict = {route_a: "val_a", route_b_permuted: "val_b", route_c_different: "val_c"}

        # 3. assert
        # the set should only contain two unique routes
        assert len(route_set) == 2
        assert route_a in route_set
        assert route_b_permuted in route_set
        assert route_c_different in route_set

        # the dict should have overwritten the key for the identical route
        assert len(route_dict) == 2
        assert route_dict[route_a] == "val_b"  # b overwrites a because they are "the same key"
        assert route_dict[route_c_different] == "val_c"

    @pytest.mark.unit
    def test_routenode_equality_requires_canonical_smiles_as_designed(self):
        """
        documents the chosen behavior: equality checks do NOT perform
        on-the-fly canonicalization. callers must ensure nodes are canonical.
        """
        # 1. arrange
        # CCO and OCC are chemically identical but textually different
        node_canonical = RouteNode(smiles="CCO", children=())
        node_non_canonical = RouteNode(smiles="OCC", children=())

        # 2. act & 3. assert
        assert node_canonical != node_non_canonical
        assert node_canonical.canonicalize() == node_non_canonical.canonicalize()

    @pytest.mark.unit
    def test_routenode_inequality_with_other_types(self):
        """
        tests that a routenode is not equal to an object of a different type.
        this specifically covers the `isinstance` check and NotImplemented return.
        """
        # 1. arrange
        node = RouteNode.from_s_expr("(leaf (mol CCO))")
        not_a_node = "this is a string"

        # 2. act & 3. assert
        # this invokes node.__eq__(not_a_node), which returns NotImplemented.
        # python then tries not_a_node.__eq__(node), which also fails.
        # the final result of the `==` expression is False.
        assert (node == not_a_node) is False
        assert (not_a_node == node) is False
