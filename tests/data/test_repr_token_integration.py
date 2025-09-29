"""
Integration tests for RouteNode representation and s-expression conversion.
Tests the round-trip conversion between dictionary and s-expression.
Also tests tokenization with dummy vocab to ensure detokenized s-expressions are handled correctly.
"""

import pytest

from directmultistep.configs import SpecialTokensConfig, VocabConfig
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer


class TestRouteNodeSExpressionIntegration:
    """Test integration between RouteNode and s-expression conversion."""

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

    def test_tokenization_detokenization_round_trip(self) -> None:
        """Test that RouteNode can handle detokenized s-expressions with spaces in SMILES."""
        # Create a dummy vocab that includes s-expression keywords and SMILES characters
        dummy_vocab = {
            # S-expression keywords
            "(": 0,
            ")": 1,
            "leaf": 2,
            "reaction": 3,
            "mol": 4,
            "children": 5,
            # SMILES characters
            "C": 6,
            "O": 7,
            "=": 8,
            # Special tokens
            "<SOS>": 9,
            "?": 10,
            " ": 11,
        }
        dummy_special_tokens = SpecialTokensConfig(sos_token="<SOS>", eos_token="?", pad_token=" ")
        dummy_vocab_config = VocabConfig(
            version=1.0,
            description="Dummy vocab for testing",
            special_tokens=dummy_special_tokens,
            vocab=dummy_vocab,
        )

        tokenizer = SExpressionTokenizer(dummy_vocab_config)

        # Test with a simple leaf node
        original_s_expr = "(leaf (mol CCO))"
        tokens = tokenizer._tokenize(original_s_expr)
        detokenized_s_expr = tokenizer._detokenize(tokens)

        # The detokenized version should have spaces between characters
        expected_detokenized = "( leaf ( mol C C O ) )"
        assert detokenized_s_expr == expected_detokenized

        # Now test that RouteNode can parse the detokenized version
        parsed_node = RouteNode.from_s_expr(detokenized_s_expr)
        expected_node = RouteNode.from_s_expr(original_s_expr)

        assert parsed_node == expected_node

        # Test with a reaction node
        original_s_expr = "(reaction (mol CC(=O)OC) (children (leaf (mol CCO)) (leaf (mol CO))))"
        tokens = tokenizer._tokenize(original_s_expr)
        detokenized_s_expr = tokenizer._detokenize(tokens)

        # Parse the detokenized version
        parsed_node = RouteNode.from_s_expr(detokenized_s_expr)
        expected_node = RouteNode.from_s_expr(original_s_expr)

        assert parsed_node == expected_node

    @pytest.mark.integration
    def test_round_trip_pharma_1step_aspirin(self, route_1step_aspirin) -> None:
        """Test round-trip for 1-step pharma route (aspirin)."""
        original_node = RouteNode.from_dict(route_1step_aspirin)
        s_expr = original_node.to_s_expr()
        final_node = RouteNode.from_s_expr(s_expr)
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.integration
    def test_round_trip_pharma_2step_vonoprazan1(self, route_2step_vonoprazan1) -> None:
        """Test round-trip for 2-step pharma route (vonoprazan-1)."""
        original_node = RouteNode.from_dict(route_2step_vonoprazan1)
        s_expr = original_node.to_s_expr()
        final_node = RouteNode.from_s_expr(s_expr)
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()

    @pytest.mark.integration
    def test_round_trip_pharma_4step_vonoprazan2(self, route_4step_vonoprazan2) -> None:
        """Test round-trip for 4-step pharma route (vonoprazan-2)."""
        original_node = RouteNode.from_dict(route_4step_vonoprazan2)
        s_expr = original_node.to_s_expr()
        final_node = RouteNode.from_s_expr(s_expr)
        assert original_node == final_node
        assert original_node.to_s_expr() == final_node.to_s_expr()
