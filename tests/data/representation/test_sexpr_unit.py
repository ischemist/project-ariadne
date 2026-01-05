"""
unit tests for RouteNode.from_s_expr method.
"""

import pytest

from directmultistep.data.representation import RouteNode
from directmultistep.data.sexpr import Atom, List
from directmultistep.exceptions import RouteParsingError
from directmultistep.types import RouteDict, SmilesStr


class TestFromSExpr:
    @pytest.mark.unit
    def test_from_s_expr_leaf_canonical(self):
        # 1. Arrange
        s_expr = "(leaf (mol CCO))"
        expected = RouteNode(smiles=SmilesStr("CCO"), children=())

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_leaf_with_spaces(self):
        # 1. Arrange
        s_expr = " (  leaf   ( mol  CCO )  ) "
        expected = RouteNode(smiles=SmilesStr("CCO"), children=())

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_leaf_tokenized_format(self):
        # 1. Arrange - as from SExpressionTokenizer._detokenize
        s_expr = "( leaf ( mol C C O ) )"
        expected = RouteNode(smiles=SmilesStr("CCO"), children=())

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_reaction_one_level_canonical(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"
        expected = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(
                RouteNode(smiles=SmilesStr("CC"), children=()),
                RouteNode(smiles=SmilesStr("O"), children=()),
            ),
        )

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_reaction_one_level_with_spaces(self):
        # 1. Arrange
        s_expr = " ( reaction  ( mol  CCO )  ( children  ( leaf ( mol CC ) ) ( leaf ( mol O ) ) ) ) "
        expected = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(
                RouteNode(smiles=SmilesStr("CC"), children=()),
                RouteNode(smiles=SmilesStr("O"), children=()),
            ),
        )

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_reaction_one_level_tokenized(self):
        # 1. Arrange - as from SExpressionTokenizer._detokenize
        s_expr = "( reaction ( mol C C O ) ( children ( leaf ( mol C C ) ) ( leaf ( mol O ) ) ) )"
        expected = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(
                RouteNode(smiles=SmilesStr("CC"), children=()),
                RouteNode(smiles=SmilesStr("O"), children=()),
            ),
        )

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_multi_level_canonical(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) (children (reaction (mol CC) (children (leaf (mol C)))) (leaf (mol O))))"
        expected = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(
                RouteNode(
                    smiles=SmilesStr("CC"),
                    children=(RouteNode(smiles=SmilesStr("C"), children=()),),
                ),
                RouteNode(smiles=SmilesStr("O"), children=()),
            ),
        )

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_multi_level_tokenized(self):
        # 1. Arrange - as from SExpressionTokenizer._detokenize
        s_expr = "( reaction ( mol C C O ) ( children ( reaction ( mol C C ) ( children ( leaf ( mol C ) ) ) ) ( leaf ( mol O ) ) ) )"
        expected = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(
                RouteNode(
                    smiles=SmilesStr("CC"),
                    children=(RouteNode(smiles=SmilesStr("C"), children=()),),
                ),
                RouteNode(smiles=SmilesStr("O"), children=()),
            ),
        )

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_complex_smiles(self):
        # 1. Arrange - complex SMILES with parentheses and special chars
        s_expr = "(leaf (mol CC(=O)Cl))"
        expected = RouteNode(smiles=SmilesStr("CC(=O)Cl"), children=())

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_complex_smiles_tokenized(self):
        # 1. Arrange - complex SMILES split into chars
        s_expr = "( leaf ( mol C C ( = O ) C l ) )"
        expected = RouteNode(smiles=SmilesStr("CC(=O)Cl"), children=())

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected

    @pytest.mark.unit
    def test_from_s_expr_invalid_missing_mol(self):
        # 1. Arrange
        s_expr = "(leaf CCO)"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match=r"leaf node missing \(mol \.\.\.\)"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_missing_children(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match=r"reaction node missing \(children \.\.\.\)"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_unknown_node_type(self):
        # 1. Arrange
        s_expr = "(unknown (mol CCO))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unknown node type"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_empty(self):
        # 1. Arrange
        s_expr = ""

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="empty S-expression"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_unbalanced_parens(self):
        # 1. Arrange
        s_expr = "(leaf (mol CCO)"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected end of S-expression"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_roundtrip(
        self, route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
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
    def test_from_s_expr_vonoprazan_example(self):
        # 1. Arrange - example from s_expr_spec.md
        s_expr = """(reaction
        (mol CNCc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1)
        (children
            (reaction
            (mol O=Cc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1)
            (children
                (leaf (mol O=Cc1c[nH]c(-c2ccccc2F)c1))
                (leaf (mol O=S(=O)(Cl)c1cccnc1))
            )
            )
            (leaf (mol CN))
        )
        )"""

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result.smiles == "CNCc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1"
        assert len(result.children) == 2
        assert result.children[0].smiles == "O=Cc1cc(-c2ccccc2F)n(S(=O)(=O)c2cccnc2)c1"
        assert result.children[1].smiles == "CN"
        assert len(result.children[0].children) == 2
        assert result.route_length == 2

    @pytest.mark.unit
    def test_from_s_expr_invalid_unexpected_tokens_after(self):
        # 1. Arrange
        s_expr = "(leaf (mol CCO)) extra"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_missing_closing_paren_reaction(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) (children (leaf (mol CC))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected end of S-expression"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_unbalanced_smiles(self):
        # 1. Arrange
        s_expr = "(leaf (mol CC("

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_extra_tokens_in_children(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) (children (leaf (mol CC)) extra))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected non-empty List for node, got: Atom"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_missing_opening_paren(self):
        # 1. Arrange
        s_expr = "leaf (mol CCO))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_missing_children_keyword(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) ( extra ))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match=r"reaction node missing \(children \.\.\.\)"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_unexpected_end_in_children(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) (children (leaf (mol CC)))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_missing_closing_paren_molecule(self):
        # 1. Arrange
        s_expr = "(leaf (mol CC"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected end of S-expression, unclosed '\\('"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    def test_from_s_expr_invalid_extra_closing_paren(self):
        # 1. Arrange
        s_expr = "(reaction (mol CCO) (children (leaf (mol CC)))))"

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unexpected tokens after complete S-expression"):
            RouteNode.from_s_expr(s_expr)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("s_expr", "description"),
        [
            (
                "(reaction (children (leaf (mol CC)) (leaf (mol O))) (mol CCO))",
                "children before mol",
            ),
            (
                "(reaction (mol CCO) (note 'test_note') (children (leaf (mol CC)) (leaf (mol O))))",
                "metadata between mol and children",
            ),
            (
                "(reaction (delta_e -10.5) (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))",
                "metadata before mol",
            ),
        ],
    )
    def test_from_s_expr_is_robust_to_ordering_and_metadata(self, s_expr: str, description: str):
        # 1. Arrange
        expected = RouteNode(
            smiles=SmilesStr("CCO"),
            children=(
                RouteNode(smiles=SmilesStr("CC"), children=()),
                RouteNode(smiles=SmilesStr("O"), children=()),
            ),
        )

        # 2. Act
        result = RouteNode.from_s_expr(s_expr)

        # 3. Assert
        assert result == expected


class TestFromSExprTree:
    @pytest.mark.unit
    def test_from_s_expr_tree_invalid_not_list(self):
        # 1. Arrange
        tree = Atom("invalid")

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected non-empty List for node, got: Atom"):
            RouteNode.from_s_expr_tree(tree)

    @pytest.mark.unit
    def test_from_s_expr_tree_invalid_empty_list(self):
        # 1. Arrange
        tree = List(elements=())

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected non-empty List for node, got: List"):
            RouteNode.from_s_expr_tree(tree)

    @pytest.mark.unit
    def test_from_s_expr_tree_invalid_node_type_not_atom(self):
        # 1. Arrange
        tree = List(elements=(List(elements=(Atom("nested"),)), Atom("mol"), Atom("CCO")))

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected Atom for node type, got: List"):
            RouteNode.from_s_expr_tree(tree)

    @pytest.mark.unit
    def test_from_s_expr_tree_invalid_unknown_node_type(self):
        # 1. Arrange
        tree = List(elements=(Atom("unknown"), Atom("mol"), Atom("CCO")))

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="unknown node type: unknown"):
            RouteNode.from_s_expr_tree(tree)

    @pytest.mark.unit
    def test_parse_leaf_tree_invalid_element_count(self):
        # 1. Arrange
        tree = List(elements=(Atom("leaf"),))  # Only 1 element

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match=r"leaf node missing \(mol \.\.\.\)"):
            RouteNode._parse_leaf_tree(tree)

    @pytest.mark.unit
    def test_parse_leaf_tree_invalid_element_count_three(self):
        # 1. Arrange
        tree = List(elements=(Atom("leaf"), Atom("mol"), Atom("CCO"), Atom("extra")))  # 4 elements

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match=r"leaf node missing \(mol \.\.\.\)"):
            RouteNode._parse_leaf_tree(tree)

    @pytest.mark.unit
    def test_parse_children_tree_invalid_not_list(self):
        # 1. Arrange
        tree = Atom("invalid")

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected List for children, got: Atom"):
            RouteNode._parse_children_tree(tree)

    @pytest.mark.unit
    def test_parse_children_tree_invalid_empty_list(self):
        # 1. Arrange
        tree = List(elements=())

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="children list cannot be empty"):
            RouteNode._parse_children_tree(tree)

    @pytest.mark.unit
    def test_parse_children_tree_invalid_keyword_not_atom(self):
        # 1. Arrange
        tree = List(elements=(List(elements=(Atom("nested"),)), Atom("child1")))

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected 'children' keyword, got:"):
            RouteNode._parse_children_tree(tree)

    @pytest.mark.unit
    def test_parse_children_tree_invalid_wrong_keyword(self):
        # 1. Arrange
        tree = List(elements=(Atom("wrong"), Atom("child1")))

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected 'children' keyword, got: Atom"):
            RouteNode._parse_children_tree(tree)

    @pytest.mark.unit
    def test_parse_molecule_tree_invalid_keyword_not_atom(self):
        # 1. Arrange
        tree = List(elements=(List(elements=(Atom("nested"),)), Atom("CCO")))

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected 'mol' keyword, got:"):
            RouteNode._parse_molecule_tree(tree)

    @pytest.mark.unit
    def test_parse_molecule_tree_invalid_wrong_keyword(self):
        # 1. Arrange
        tree = List(elements=(Atom("wrong"), Atom("CCO")))

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected 'mol' keyword, got: Atom"):
            RouteNode._parse_molecule_tree(tree)

    @pytest.mark.unit
    def test_parse_molecule_tree_invalid_not_list(self):
        # 1. Arrange: call the method with an Atom instead of a List
        tree = Atom("this_is_not_a_list")

        # 2. Act & 3. Assert
        with pytest.raises(RouteParsingError, match="expected \\(mol ...\\) list for molecule"):
            # a type ignore is fine here bc we're explicitly testing bad input
            RouteNode._parse_molecule_tree(tree)  # type: ignore


class TestSExprRoundTrip:
    """Test integration between RouteNode and s-expression conversion."""

    @pytest.mark.unit
    def test_route_node_from_s_expr_roundtrip(
        self, route_single_node: RouteDict, route_one_level: RouteDict, route_multi_level: RouteDict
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
    def test_round_trip_simple_leaf_from_dict(self) -> None:
        """Test round-trip for a simple leaf node starting from dictionary."""
        # Start with dictionary
        route_dict = {"smiles": "CCO", "children": []}
        original_node = RouteNode.from_dict(route_dict)

        # Convert to s-expression
        s_expr = original_node.to_s_expr()

        # Create RouteNode from s-expression
        final_node = RouteNode.from_s_expr(s_expr)

        # Assert round-trip success
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.unit
    def test_round_trip_reaction_from_dict(self) -> None:
        """Test round-trip for a reaction node with children starting from dictionary."""
        # Start with dictionary
        route_dict = {
            "smiles": "CCO",
            "children": [
                {"smiles": "CC", "children": []},
                {"smiles": "CO", "children": []},
            ],
        }
        original_node = RouteNode.from_dict(route_dict)

        # Convert to s-expression
        s_expr = original_node.to_s_expr()

        # Create RouteNode from s-expression
        final_node = RouteNode.from_s_expr(s_expr)

        # Assert round-trip success
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.unit
    def test_round_trip_from_s_expr(self) -> None:
        """Test round-trip starting from s-expression."""
        # Start with s-expression
        s_expr = "(reaction (mol C C O) (children (leaf (mol C C)) (leaf (mol C O))))"
        original_node = RouteNode.from_s_expr(s_expr)

        # Convert to s-expression (already have it)
        # Create RouteNode from s-expression (already done)
        final_node = RouteNode.from_s_expr(s_expr)

        # Assert round-trip success
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.unit
    def test_round_trip_complex_route(self) -> None:
        """Test round-trip for a more complex nested route."""
        # Start with dictionary for a complex route
        route_dict = {
            "smiles": "CC(=O)OC",
            "children": [
                {
                    "smiles": "CC(=O)O",
                    "children": [
                        {"smiles": "CCO", "children": []},
                        {"smiles": "CO", "children": []},
                    ],
                },
                {"smiles": "C", "children": []},
            ],
        }
        original_node = RouteNode.from_dict(route_dict)

        # Convert to s-expression
        s_expr = original_node.to_s_expr()

        # Create RouteNode from s-expression
        final_node = RouteNode.from_s_expr(s_expr)

        # Assert round-trip success
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.unit
    def test_s_expr_parsing_edge_cases(self) -> None:
        """Test parsing of various s-expression formats."""
        # Test leaf node
        s_expr_leaf = "(leaf (mol CCO))"
        node = RouteNode.from_s_expr(s_expr_leaf)
        assert node.smiles == "CCO"
        assert len(node.children) == 0

        # Test reaction node
        s_expr_reaction = "(reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol CO))))"
        node = RouteNode.from_s_expr(s_expr_reaction)
        assert node.smiles == "CCO"
        assert len(node.children) == 2
        assert node.children[0].smiles == "CC"
        assert node.children[1].smiles == "CO"

    @pytest.mark.unit
    def test_dict_to_s_expr_consistency(self) -> None:
        """Test that conversion from dict to s-expression is consistent."""
        route_dict = {
            "smiles": "CC(=O)OC",
            "children": [
                {"smiles": "CCO", "children": []},
                {"smiles": "CO", "children": []},
            ],
        }
        node = RouteNode.from_dict(route_dict)
        s_expr = node.to_s_expr()

        # Ensure s-expression contains expected elements
        assert "CC(=O)OC" in s_expr
        assert "CCO" in s_expr
        assert "CO" in s_expr
        assert "reaction" in s_expr
        assert "leaf" in s_expr

    @pytest.mark.unit
    def test_round_trip_pharma_1step_aspirin(self, route_1step_aspirin) -> None:
        """Test round-trip for 1-step pharma route (aspirin)."""
        original_node = RouteNode.from_dict(route_1step_aspirin)
        s_expr = original_node.to_s_expr()
        final_node = RouteNode.from_s_expr(s_expr)
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.unit
    def test_round_trip_pharma_2step_vonoprazan1(self, route_2step_vonoprazan1) -> None:
        """Test round-trip for 2-step pharma route (vonoprazan-1)."""
        original_node = RouteNode.from_dict(route_2step_vonoprazan1)
        s_expr = original_node.to_s_expr()
        final_node = RouteNode.from_s_expr(s_expr)
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.unit
    def test_round_trip_pharma_4step_vonoprazan2(self, route_4step_vonoprazan2) -> None:
        """Test round-trip for 4-step pharma route (vonoprazan-2)."""
        original_node = RouteNode.from_dict(route_4step_vonoprazan2)
        s_expr = original_node.to_s_expr()
        final_node = RouteNode.from_s_expr(s_expr)
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()
