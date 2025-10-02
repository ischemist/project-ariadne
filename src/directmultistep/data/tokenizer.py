"""tokenizers for converting RouteNode objects into sequences of integers."""

import re
from abc import ABC, abstractmethod

from directmultistep.configs import VocabConfig
from directmultistep.exceptions import TokenizationError


class Tokenizer(ABC):
    """
    abstract base class for tokenizers. its core responsibility is the
    bidirectional conversion between a domain-specific string representation
    and a sequence of integer ids suitable for a model.
    """

    def __init__(self, vocab_config: VocabConfig) -> None:
        self.vocab = vocab_config.vocab
        self.inv_vocab = {v: k for k, v in vocab_config.vocab.items()}

        self.sos_token: str = vocab_config.special_tokens.sos_token
        self.eos_token: str = vocab_config.special_tokens.eos_token
        self.pad_token: str = vocab_config.special_tokens.pad_token

    def encode(self, route_str: str, add_special_tokens: bool = True) -> list[int]:
        """
        encodes a route string into a sequence of token integer ids.
        this is the primary method for preparing data for the model.
        """
        tokens: list[str] = self._tokenize(route_str)
        if add_special_tokens:
            tokens = [self.sos_token] + tokens + [self.eos_token]
        try:
            return [self.vocab[token] for token in tokens]
        except KeyError as e:
            raise TokenizationError(f"token '{e.args[0]}' not found in vocabulary.") from e

    def decode(self, token_ids: list[int], strip_special_tokens: bool = True) -> str:
        """
        decodes a sequence of token integer ids back into a route string.
        this is the primary method for interpreting model output.
        """
        tokens = [self.inv_vocab[idx] for idx in token_ids]
        if strip_special_tokens:
            tokens = self._strip_special_tokens(tokens)
        return self._detokenize(tokens)

    def _strip_special_tokens(self, tokens: list[str]) -> list[str]:
        try:
            start = tokens.index(self.sos_token) + 1
        except ValueError:
            start = 0
        try:
            end = tokens.index(self.eos_token)
        except ValueError:
            end = len(tokens)
        return tokens[start:end]

    @abstractmethod
    def _tokenize(self, route_str: str) -> list[str]:
        """
        (internal) converts a route string into a list of token strings.
        """
        raise NotImplementedError

    @abstractmethod
    def _detokenize(self, tokens: list[str]) -> str:
        """
        (internal) joins a list of token strings back into a single route string.
        """
        raise NotImplementedError


class SExpressionTokenizer(Tokenizer):
    """tokenizer for the v2 s-expression format."""

    KEYWORDS: set[str] = {"(", ")", "leaf", "reaction", "mol", "children", "target", "route_length", "required_sms"}

    @staticmethod
    def tokenize_sexpr(route_str: str) -> list[str]:
        """converts an s-expression string into its constituent tokens."""
        processed_str = route_str.replace("(", " ( ").replace(")", " ) ")
        tokens = [token for token in processed_str.split() if token]
        new_tokens = []
        for token in tokens:
            if token in SExpressionTokenizer.KEYWORDS:
                new_tokens.append(token)
            else:
                new_tokens.extend(list(token))
        return new_tokens

    def _tokenize(self, route_str: str) -> list[str]:
        """converts an s-expression string into its constituent tokens."""
        return self.tokenize_sexpr(route_str)

    def _detokenize(self, tokens: list[str]) -> str:
        """reconstructs an s-expression string from its tokens."""
        return " ".join(tokens)


class LegacyDictTokenizer(Tokenizer):
    """tokenizer for the v1 stringified dict format."""

    # pattern to match single quotes, quoted strings, and commas
    _pattern = re.compile(r"('smiles':|'children':|\[|\]|{|}|.)")

    def _tokenize(self, route_str: str) -> list[str]:
        """splits a legacy dict string into its idiosyncratic tokens."""
        return self._pattern.findall(route_str)

    def _detokenize(self, tokens: list[str]) -> str:
        """reconstructs a legacy dict string by simple concatenation."""
        return "".join(tokens)


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config

    tokenizer = LegacyDictTokenizer(load_vocab_config("v1_dms"))
    ps = "{'smiles':'CCO','children':[{'smiles':'CC'}]}"

    tokens = tokenizer._tokenize(ps)
    print(tokens)

    reconstructed_str = tokenizer._detokenize(tokens)
    print(reconstructed_str)
