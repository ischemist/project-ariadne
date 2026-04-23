from directmultistep.configs import VocabConfig
from directmultistep.data.tokenizer import SExpressionTokenizer


def make_v21_vocab_config() -> VocabConfig:
    """build a minimal generated-style v2.1 vocab for tests."""
    special_tokens = [
        SExpressionTokenizer.sos_token,
        SExpressionTokenizer.eos_token,
        SExpressionTokenizer.pad_token,
    ]
    smiles_tokens = [
        "#",
        "+",
        "-",
        "/",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "=",
        "@",
        "B",
        "C",
        "F",
        "H",
        "I",
        "K",
        "L",
        "M",
        "N",
        "O",
        "P",
        "S",
        "Z",
        "[",
        "\\",
        "]",
        "a",
        "c",
        "e",
        "g",
        "i",
        "l",
        "n",
        "o",
        "p",
        "r",
        "s",
        "u",
    ]
    ordered_tokens = special_tokens + sorted(SExpressionTokenizer.STRUCTURAL_TOKENS) + smiles_tokens
    vocab = {token: idx for idx, token in enumerate(ordered_tokens)}
    return VocabConfig(
        version=2.1,
        description="test v2.1 s-expression vocabulary",
        vocab=vocab,
    )
