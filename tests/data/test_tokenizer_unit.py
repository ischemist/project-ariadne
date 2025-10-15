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
    tokenizer = LegacyDictTokenizer()
    tokenizer.set_vocab(v1_vocab_config)
    return tokenizer


@pytest.fixture
def v2_vocab_config():
    return load_vocab_config("v2_sexp_dms")


@pytest.fixture
def sexpr_tokenizer(v2_vocab_config):
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(v2_vocab_config)
    return tokenizer


class TestLegacyDictTokenizer:
    """Unit tests for LegacyDictTokenizer."""

    def test_tokenize_simple_dict_string(self, legacy_tokenizer):
        # Arrange
        route_str = "{'smiles':'CCO','children':[{'smiles':'CC'}]}"

        # Act
        tokens = legacy_tokenizer.tokenize(route_str)

        # Assert
        # fmt:off
        expected=["{", "'smiles':", "'", "C", "C", "O", "'", ",", "'children':", "[", "{", "'smiles':", "'", "C", "C", "'", "}", "]", "}", ]
        # fmt:on
        assert tokens == expected

    def test_detokenize_simple_tokens(self, legacy_tokenizer):
        # Arrange
        tokens = ["{'smiles':", "'CCO'", ",", "'children':", "[", "{'smiles':", "'CC'", "}", "]", "}"]

        # Act
        result = legacy_tokenizer.detokenize(tokens)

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
        tokens = legacy_tokenizer.tokenize(route_str)

        # Assert
        # Check that tokenize output is human readable and matches expected pattern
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
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        expected = ["(", "leaf", "(", "mol", "C", "=", "O", ")", ")"]
        assert tokens == expected

    def test_detokenize_simple_tokens(self, sexpr_tokenizer):
        # Arrange
        route_str = "(leaf (mol C=O))"
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Act
        result = sexpr_tokenizer.detokenize(tokens)

        # Assert
        expected = "( leaf ( mol C = O ) )"
        assert result == expected

    def test_tokenize_complex_sexpr(self, sexpr_tokenizer):
        # Arrange
        route_str = "(reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl))))"

        # Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        # fmt:off
        expected=["(", "reaction", "(", "mol", "C", "C", "l", ")", "(", "children", "(", "leaf", "(", "mol", "C", "C", ")", ")", "(", "leaf", "(", "mol", "C", "l", "C", "l", ")", ")", ")", ")", ]
        # fmt:on
        assert tokens == expected

    def test_detokenize_complex_tokens(self, sexpr_tokenizer):
        # Arrange
        route_str = "(reaction (mol CCl) (children (leaf (mol CC)) (leaf (mol ClCl))))"
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Act
        result = sexpr_tokenizer.detokenize(tokens)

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
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        assert "target" in tokens
        assert tokens.count("target") == 1
        assert "C" in tokens
        assert "O" in tokens

    def test_tokenize_with_route_length_metadata(self, sexpr_tokenizer):
        # Arrange
        route_str = "(target CCO) (route_length 1) (reaction (mol CCO) (children (leaf (mol CC))))"

        # Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        assert "route_length" in tokens
        assert "1" in tokens

    def test_tokenize_with_required_sms_metadata(self, sexpr_tokenizer):
        # Arrange
        route_str = "(target CCO) (required_sms (mol CC) (mol O)) (reaction (mol CCO) (children (leaf (mol CC))))"

        # Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        assert "required_sms" in tokens
        assert tokens.count("mol") == 4

    def test_tokenize_special_tokens_as_atomic_units(self, sexpr_tokenizer):
        # Arrange
        route_str = "<sos> (target COC(=O)c1cc2c(cc1[N+](=O)[O-])OCCO2) <eos>"

        # Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        assert "<sos>" in tokens
        assert "<eos>" in tokens
        assert tokens.count("<sos>") == 1
        assert tokens.count("<eos>") == 1
        assert tokens[0] == "<sos>"
        assert tokens[-1] == "<eos>"

    def test_encode_decode_roundtrip_with_special_tokens_in_input(self, sexpr_tokenizer):
        # Arrange
        route_str = "<sos> (leaf (mol CCO)) <eos>"

        # Act
        encoded = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
        decoded = sexpr_tokenizer.decode(encoded, strip_special_tokens=False)

        # Assert
        assert "<sos>" in decoded
        assert "<eos>" in decoded

    def test_tokenize_preserves_all_special_tokens(self, sexpr_tokenizer):
        # Arrange
        route_str_with_sos_eos = "<sos> (leaf (mol C=O)) <eos>"
        route_str_with_pad = "(leaf (mol C=O)) <pad>"

        # Act
        tokens1 = sexpr_tokenizer.tokenize(route_str_with_sos_eos)
        tokens2 = sexpr_tokenizer.tokenize(route_str_with_pad)

        # Assert
        assert "<sos>" in tokens1
        assert "<eos>" in tokens1
        assert "<pad>" in tokens2
        assert all(
            token
            in [
                "<sos>",
                "<eos>",
                "<pad>",
                "(",
                ")",
                "leaf",
                "mol",
                "C",
                "=",
                "O",
            ]
            for token in tokens1
        )

    def test_tokenize_special_tokens_not_character_split(self, sexpr_tokenizer):
        # Arrange
        route_str = "<sos> (leaf (mol C)) <eos> <pad>"

        # Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # Assert
        assert "<" not in [t for t in tokens if t in ["<", ">", "s", "o", "e", "p", "a", "d"]]
        assert ">" not in [t for t in tokens if t in ["<", ">", "s", "o", "e", "p", "a", "d"]]

    def test_find_prompt_end_index_finds_correct_position(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "<sos> (target CCO) (reaction (mol CCO)) <eos>"
        token_ids = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
        # tokens: ['<sos>', '(', 'target', 'C', 'C', 'O', ')', '(', 'reaction', ...]
        # index:      0      1      2       3    4    5    6    7      8
        # The prompt ends right before the `(` at index 7. The length is 7.
        expected_index = 7

        # 2. Act
        result_index = sexpr_tokenizer.find_prompt_end_index(token_ids)

        # 3. Assert
        assert result_index == expected_index

    def test_find_prompt_end_index_handles_no_delimiter(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "<sos> (target CCO) (route_length 1) <eos>"
        token_ids = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
        # If no delimiter is found, it should return the full length of the token list.
        expected_index = len(token_ids)

        # 2. Act
        result_index = sexpr_tokenizer.find_prompt_end_index(token_ids)

        # 3. Assert
        assert result_index == expected_index

    def test_find_prompt_end_index_handles_delimiter_at_start(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "(reaction (mol CCO))"
        token_ids = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
        # The `(` of the reaction is at index 0. The prompt length is 0.
        expected_index = 0

        # 2. Act
        result_index = sexpr_tokenizer.find_prompt_end_index(token_ids)

        # 3. Assert
        assert result_index == expected_index

    def test_find_prompt_end_index_raises_error_if_vocab_not_set(self):
        # 1. Arrange
        tokenizer = SExpressionTokenizer()  # No vocab set
        token_ids = [1, 2, 3]

        # 2. Act & Assert
        with pytest.raises(TokenizationError, match="vocabulary not set"):
            tokenizer.find_prompt_end_index(token_ids)
