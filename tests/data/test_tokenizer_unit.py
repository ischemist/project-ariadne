import json

import pytest

from directmultistep.data.io import load_vocab_config
from directmultistep.data.tokenizer import LegacyDictTokenizer, SExpressionTokenizer
from directmultistep.exceptions import TokenizationError


@pytest.fixture
def v1_vocab_config():
    return load_vocab_config("v1_dms")


@pytest.fixture
def legacy_tokenizer(v1_vocab_config):
    return LegacyDictTokenizer(v1_vocab_config)


@pytest.fixture
def sexpr_tokenizer(v1_vocab_config):
    return SExpressionTokenizer(v1_vocab_config)


class TestLegacyDictTokenizer:
    """Unit tests for LegacyDictTokenizer."""

    def test_tokenize_simple_dict_string(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'CCO','children':[{'smiles':'CC'}]}"

        # Act
        tokens = legacy_tokenizer._tokenize(route_str)

        # Assert
        # fmt:off
        expected=["{", "'smiles':", "'", "C", "C", "O", "'", ",", "'children':", "[", "{", "'smiles':", "'", "C", "C", "'", "}", "]", "}", ]
        # fmt:on
        assert tokens == expected

    def test_detokenize_simple_tokens(self, legacy_tokenizer):
        # Arrange
        tokens = ["{'smiles':", "'CCO'", ",", "'children':", "[", "{'smiles':", "'CC'", "}", "]", "}"]

        # Act
        result = legacy_tokenizer._detokenize(tokens)

        # Assert
        expected = "{'smiles':'CCO','children':[{'smiles':'CC'}]}"
        assert result == expected

    def test_encode_decode_roundtrip(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'CCO','children':[{'smiles':'CC'}]}"

        # Act
        encoded = legacy_tokenizer.encode(route_str)
        decoded = legacy_tokenizer.decode(encoded)

        # Assert
        assert decoded == route_str

    def test_encode_with_special_tokens(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'CCO'}"

        # Act
        encoded = legacy_tokenizer.encode(route_str, add_special_tokens=True)

        # Assert
        # Should start with SOS and end with EOS
        assert encoded[0] == legacy_tokenizer.vocab[legacy_tokenizer.sos_token]
        assert encoded[-1] == legacy_tokenizer.vocab[legacy_tokenizer.eos_token]

    def test_decode_strip_special_tokens(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'CCO'}"
        encoded = legacy_tokenizer.encode(route_str, add_special_tokens=True)

        # Act
        decoded = legacy_tokenizer.decode(encoded, strip_special_tokens=True)

        # Assert
        assert decoded == route_str

    def test_decode_strip_special_tokens_missing_tokens(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'CCO'}"
        encoded = legacy_tokenizer.encode(route_str, add_special_tokens=False)

        # Act
        decoded = legacy_tokenizer.decode(encoded, strip_special_tokens=True)

        # Assert
        # Should handle missing sos/eos by starting from 0 and ending at len
        assert decoded == route_str

    def test_encode_unknown_token_raises_error(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'U'}"

        # Act & Assert
        with pytest.raises(TokenizationError, match="token 'U' not found in vocabulary"):
            legacy_tokenizer.encode(route_str)

    def test_tokenize_from_fixture(self, legacy_tokenizer, route_single_node):
        # Arrange
        route_str = json.dumps(route_single_node)

        # Act
        tokens = legacy_tokenizer._tokenize(route_str)

        # Assert
        # Check that _tokenize output is human readable and matches expected pattern
        assert isinstance(tokens, list)
        assert all(isinstance(token, str) for token in tokens)
        # Verify specific characters are present
        assert "s" in tokens
        assert "m" in tokens
        assert "i" in tokens
        assert "l" in tokens
        assert "e" in tokens


class TestSExpressionTokenizer:
    """Unit tests for SExpressionTokenizer."""

    def test_tokenize_simple_sexpr(self, sexpr_tokenizer):
        # Arrange
        route_str = "(leaf (mol C=O))"

        # Act
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Assert
        expected = ["(", "leaf", "(", "mol", "C", "=", "O", ")", ")"]
        assert tokens == expected

    def test_detokenize_simple_tokens(self, sexpr_tokenizer):
        # Arrange
        route_str = "(leaf (mol C=O))"
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Act
        result = sexpr_tokenizer._detokenize(tokens)

        # Assert
        expected = "( leaf ( mol C = O ) )"
        assert result == expected

    def test_tokenize_complex_sexpr(self, sexpr_tokenizer):
        # Arrange
        route_str = "(reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl))))"

        # Act
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Assert
        # fmt:off
        expected=["(", "reaction", "(", "mol", "C", "C", "l", ")", "(", "children", "(", "leaf", "(", "mol", "C", "C", ")", ")", "(", "leaf", "(", "mol", "C", "l", "C", "l", ")", ")", ")", ")", ]
        # fmt:on
        assert tokens == expected

    def test_detokenize_complex_tokens(self, sexpr_tokenizer):
        # Arrange
        route_str = "(reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl))))"
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Act
        result = sexpr_tokenizer._detokenize(tokens)

        # Assert
        expected = "( reaction ( mol C C l ) ( children ( leaf ( mol C C ) ) ( leaf ( mol C l C l ) ) ) )"
        assert result == expected

    def test_encode_unknown_token_raises_error(self, sexpr_tokenizer):
        # Arrange
        route_str = "(unknown (mol C=O))"

        # Act & Assert
        with pytest.raises(TokenizationError, match="token 'k' not found in vocabulary"):
            sexpr_tokenizer.encode(route_str)

    def test_tokenize_with_target_metadata(self, sexpr_tokenizer):
        # Arrange
        route_str = "(target CCO) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"

        # Act
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Assert
        assert "target" in tokens
        assert tokens.count("target") == 1
        assert "C" in tokens
        assert "O" in tokens

    def test_tokenize_with_route_length_metadata(self, sexpr_tokenizer):
        # Arrange
        route_str = "(target CCO) (route_length 1) (reaction (mol CCO) (children (leaf (mol CC))))"

        # Act
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Assert
        assert "route_length" in tokens
        assert "1" in tokens

    def test_tokenize_with_available_sms_metadata(self, sexpr_tokenizer):
        # Arrange
        route_str = "(target CCO) (available_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC))))"

        # Act
        tokens = sexpr_tokenizer._tokenize(route_str)

        # Assert
        assert "available_sms" in tokens
        assert tokens.count("mol") == 4

    # def test_encode_decode_roundtrip_with_metadata(self, sexpr_tokenizer):
    #     # Arrange
    #     route_str = "(target CCO) (route_length 1) (available_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC)) (leaf (mol O))))"

    #     # Act
    #     encoded = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
    #     decoded = sexpr_tokenizer.decode(encoded, strip_special_tokens=False)

    #     # Assert
    #     decoded_clean = decoded.replace(" ", "")
    #     route_str_clean = route_str.replace(" ", "")
    #     assert decoded_clean == route_str_clean
