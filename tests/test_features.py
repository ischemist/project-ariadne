import pytest

from directmultistep.features import locate_query_tokens


@pytest.mark.unit
def test_locate_query_tokens_handles_smiles_parentheses(tokenizer):
    # 1. Arrange
    prompt = "<sos> (task (spec (query (mol CC(=O)O))))"
    token_strings = tokenizer.tokenize(prompt)

    # 2. Act
    span = locate_query_tokens(prompt, tokenizer)

    # 3. Assert
    assert token_strings[span.token_start : span.token_end + 1] == ["C", "C", "(", "=", "O", ")", "O"]
    assert token_strings[span.mol_close_paren_idx] == ")"
    assert token_strings[span.query_close_paren_idx] == ")"
    assert span.mol_close_paren_idx == span.token_end + 1
