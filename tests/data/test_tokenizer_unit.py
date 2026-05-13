import pytest

from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.exceptions import TokenizationError
from tests.vocab import make_v21_vocab_config


@pytest.fixture
def sexpr_tokenizer():
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(make_v21_vocab_config())
    return tokenizer


class TestSExpressionTokenizer:
    @pytest.mark.unit
    def test_tokenize_canonical_v21_prompt(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = (
            "(task (spec (query (mol CCO)) (route_depth 1)) (route (reaction (mol CCO) (children (leaf (mol CC))))))"
        )

        # 2. Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # 3. Assert
        assert "task" in tokens
        assert "spec" in tokens
        assert "query" in tokens
        assert "route_depth" in tokens
        assert "route" in tokens
        assert "reaction" in tokens

    @pytest.mark.unit
    def test_tokenize_required_leaves_and_stock_as_atomic_keywords(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "(spec (query (mol CCO)) (stock buyables) (required_leaves (mol CC) (mol O)))"

        # 2. Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # 3. Assert
        assert "stock" in tokens
        assert "required_leaves" in tokens
        assert tokens.count("mol") == 3

    @pytest.mark.unit
    def test_tokenize_special_tokens_as_atomic_units(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "<sos> (task (spec (query (mol COC(=O)c1ccccc1)))) <eos>"

        # 2. Act
        tokens = sexpr_tokenizer.tokenize(route_str)

        # 3. Assert
        assert tokens[0] == "<sos>"
        assert tokens[-1] == "<eos>"
        assert tokens.count("<sos>") == 1
        assert tokens.count("<eos>") == 1

    @pytest.mark.unit
    def test_encode_decode_roundtrip(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "<sos> (task (spec (query (mol CCO)))) <eos>"

        # 2. Act
        encoded = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
        decoded = sexpr_tokenizer.decode(encoded, strip_special_tokens=False)

        # 3. Assert
        assert decoded == "<sos> ( task ( spec ( query ( mol C C O ) ) ) ) <eos>"

    @pytest.mark.unit
    def test_find_prompt_end_index_uses_route_wrapper(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "<sos> (task (spec (query (mol CCO))) (route (reaction (mol CCO)))) <eos>"
        token_ids = sexpr_tokenizer.encode(route_str, add_special_tokens=False)
        expected_index = token_ids.index(sexpr_tokenizer.vocab["route"]) - 1

        # 2. Act
        result_index = sexpr_tokenizer.find_prompt_end_index(token_ids)

        # 3. Assert
        assert result_index == expected_index

    @pytest.mark.unit
    def test_find_prompt_end_index_returns_full_length_when_route_missing(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "<sos> (task (spec (query (mol CCO)))) <eos>"
        token_ids = sexpr_tokenizer.encode(route_str, add_special_tokens=False)

        # 2. Act
        result_index = sexpr_tokenizer.find_prompt_end_index(token_ids)

        # 3. Assert
        assert result_index == len(token_ids)

    @pytest.mark.unit
    def test_encode_unknown_token_raises_error(self, sexpr_tokenizer):
        # 1. Arrange
        route_str = "(spec (query (mol Xx)))"

        # 2. Act & 3. Assert
        with pytest.raises(TokenizationError, match="token 'X' not found in vocabulary") as exc_info:
            sexpr_tokenizer.encode(route_str)
        assert exc_info.value.code == "tokenizer.token_missing"
        assert exc_info.value.context == {"token": "X"}

    @pytest.mark.unit
    def test_find_prompt_end_index_raises_error_if_vocab_not_set(self):
        # 1. Arrange
        tokenizer = SExpressionTokenizer()
        token_ids = [1, 2, 3]

        # 2. Act & 3. Assert
        with pytest.raises(TokenizationError, match="vocabulary not set") as exc_info:
            tokenizer.find_prompt_end_index(token_ids)
        assert exc_info.value.code == "tokenizer.vocab_unset"
