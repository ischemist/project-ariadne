import pytest

from directmultistep.configs import VocabConfig
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer


@pytest.mark.contract
def test_tokenization_detokenization_round_trip() -> None:
    """Test that RouteNode can handle detokenized s-expressions with spaces in SMILES."""
    dummy_vocab = {
        "(": 0,
        ")": 1,
        "leaf": 2,
        "reaction": 3,
        "mol": 4,
        "children": 5,
        "C": 6,
        "O": 7,
        "=": 8,
        "<sos>": 9,
        "<eos>": 10,
        "<pad>": 11,
    }
    dummy_vocab_config = VocabConfig(
        version=1.0,
        description="Dummy vocab for testing",
        vocab=dummy_vocab,
    )

    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(dummy_vocab_config)

    # Test with a simple leaf node
    original_s_expr = "(leaf (mol CCO))"
    tokens = tokenizer.tokenize(original_s_expr)
    detokenized_s_expr = tokenizer.detokenize(tokens)

    # The detokenized version should have spaces between characters
    expected_detokenized = "( leaf ( mol C C O ) )"
    assert detokenized_s_expr == expected_detokenized

    # Now test that RouteNode can parse the detokenized version
    parsed_node = RouteNode.from_s_expr(detokenized_s_expr)
    expected_node = RouteNode.from_s_expr(original_s_expr)

    assert parsed_node == expected_node

    # Test with a reaction node
    original_s_expr = "(reaction (mol CC(=O)OC) (children (leaf (mol CCO)) (leaf (mol CO))))"
    tokens = tokenizer.tokenize(original_s_expr)
    detokenized_s_expr = tokenizer.detokenize(tokens)

    # Parse the detokenized version
    parsed_node = RouteNode.from_s_expr(detokenized_s_expr)
    expected_node = RouteNode.from_s_expr(original_s_expr)

    assert parsed_node == expected_node
