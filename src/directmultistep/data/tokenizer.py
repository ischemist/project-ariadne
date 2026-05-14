"""tokenizers for converting RouteNode objects into sequences of integers."""

from abc import ABC, abstractmethod

from directmultistep.configs import VocabConfig
from directmultistep.exceptions import TokenizationError


class Tokenizer(ABC):
    """
    abstract base class for tokenizers. its core responsibility is the
    bidirectional conversion between a domain-specific string representation
    and a sequence of integer ids suitable for a model.
    """

    sos_token: str
    eos_token: str
    pad_token: str

    @property
    def sos_token_id(self) -> int:
        if self.vocab is None:
            raise TokenizationError(
                "vocabulary not set. call set_vocab() before encoding.",
                code="tokenizer.vocab_unset",
            )
        return self.vocab[self.sos_token]

    @property
    def eos_token_id(self) -> int:
        if self.vocab is None:
            raise TokenizationError(
                "vocabulary not set. call set_vocab() before encoding.",
                code="tokenizer.vocab_unset",
            )
        return self.vocab[self.eos_token]

    @property
    def pad_token_id(self) -> int:
        if self.vocab is None:
            raise TokenizationError(
                "vocabulary not set. call set_vocab() before encoding.",
                code="tokenizer.vocab_unset",
            )
        return self.vocab[self.pad_token]

    def __init__(self) -> None:
        self.vocab: dict[str, int] | None = None
        self.inv_vocab: dict[int, str] | None = None

    def set_vocab(self, vocab_config: VocabConfig) -> None:
        """
        sets the vocabulary for encoding/decoding operations.
        must be called before using encode() or decode().
        """
        self.vocab = vocab_config.vocab
        self.inv_vocab = {v: k for k, v in vocab_config.vocab.items()}

    def encode(self, route_str: str, add_special_tokens: bool = True) -> list[int]:
        """
        encodes a route string into a sequence of token integer ids.
        this is the primary method for preparing data for the model.
        requires set_vocab() to be called first.
        """
        if self.vocab is None:
            raise TokenizationError(
                "vocabulary not set. call set_vocab() before encoding.",
                code="tokenizer.vocab_unset",
            )

        tokens: list[str] = self.tokenize(route_str)
        if add_special_tokens:
            tokens = [self.sos_token] + tokens + [self.eos_token]
        try:
            return [self.vocab[token] for token in tokens]
        except KeyError as e:
            raise TokenizationError(
                f"token '{e.args[0]}' not found in vocabulary.",
                code="tokenizer.token_missing",
                context={"token": e.args[0]},
            ) from e

    def decode(self, token_ids: list[int], strip_special_tokens: bool = True) -> str:
        """
        decodes a sequence of token integer ids back into a route string.
        this is the primary method for interpreting model output.
        requires set_vocab() to be called first.
        """
        if self.inv_vocab is None:
            raise TokenizationError(
                "vocabulary not set. call set_vocab() before decoding.",
                code="tokenizer.vocab_unset",
            )

        tokens = [self.inv_vocab[idx] for idx in token_ids]
        if strip_special_tokens:
            tokens = self._strip_special_tokens(tokens)
        return self.detokenize(tokens)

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
    def tokenize(self, route_str: str) -> list[str]:
        """
        converts a route string into a list of token strings.
        this is a pure string operation and does not require vocabulary.
        """
        raise NotImplementedError

    @abstractmethod
    def detokenize(self, tokens: list[str]) -> str:
        """
        joins a list of token strings back into a single route string.
        this is a pure string operation and does not require vocabulary.
        """
        raise NotImplementedError


class PromptAwareTokenizer(Tokenizer, ABC):
    """
    an extension of the base tokenizer for models that use prefix lm.
    it adds the capability to locate the boundary between the prompt (prefix)
    and the sequence to be generated.
    """

    @abstractmethod
    def find_prompt_end_index(self, token_ids: list[int]) -> int:
        """
        locates the index marking the end of the prompt portion of a token sequence.

        for a sequence `t_1, t_2, ..., t_p, t_p+1, ... t_n` where `t_1..t_p` is
        the prompt, this method should return `p`.

        returns:
            the index of the last token of the prompt.
        """
        raise NotImplementedError


class SExpressionTokenizer(PromptAwareTokenizer):
    """tokenizer for the wrapper-based s-expression format."""

    STRUCTURAL_TOKENS: set[str] = {
        "(",
        ")",
        "task",
        "spec",
        "route",
        "leaf",
        "reaction",
        "mol",
        "blob",
        "children",
        "query",
        "stock",
        "route_depth",
        "route_steps",
        "depth_class",
        "steps_class",
        "required_leaves",
        "in_stock",
        "short",
        "medium",
        "long",
    }

    sos_token: str = "<sos>"
    eos_token: str = "<eos>"
    pad_token: str = "<pad>"
    prompt_delimiter: tuple[str, str] = ("(", "route")

    def find_prompt_end_index(self, token_ids: list[int]) -> int:
        """
        finds the index that marks the end of the prompt.
        the prompt ends right before the route subtree begins.
        """
        if self.vocab is None or self.inv_vocab is None:
            raise TokenizationError(
                "vocabulary not set. call set_vocab() before using this method.",
                code="tokenizer.vocab_unset",
            )

        try:
            left_delimiter_id = self.vocab[self.prompt_delimiter[0]]
            right_delimiter_id = self.vocab[self.prompt_delimiter[1]]
        except KeyError as e:
            raise TokenizationError(
                f"prompt delimiter tokens '{self.prompt_delimiter}' not in vocabulary.",
                code="tokenizer.prompt_delimiter_missing",
                context={"delimiter_tokens": list(self.prompt_delimiter)},
            ) from e

        for i in range(len(token_ids) - 1):
            if token_ids[i] == left_delimiter_id and token_ids[i + 1] == right_delimiter_id:
                return i
        return len(token_ids)  # if not found, the whole thing is a prompt

    def tokenize(self, route_str: str) -> list[str]:
        """converts an s-expression string into its constituent tokens."""
        processed_str = route_str.replace("(", " ( ").replace(")", " ) ")
        tokens = [token for token in processed_str.split() if token]
        new_tokens = []
        special_tokens = {self.sos_token, self.eos_token, self.pad_token}
        for token in tokens:
            if token in SExpressionTokenizer.STRUCTURAL_TOKENS or token in special_tokens:
                new_tokens.append(token)
            else:
                new_tokens.extend(list(token))
        return new_tokens

    def detokenize(self, tokens: list[str]) -> str:
        """reconstructs an s-expression string from its tokens."""
        return " ".join(tokens)


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config

    tokenizer = SExpressionTokenizer()
    ps = "(task (spec (query (mol CCO))) (route (leaf (mol CCO))))"

    tokens = tokenizer.tokenize(ps)
    print(tokens)

    reconstructed_str = tokenizer.detokenize(tokens)
    print(reconstructed_str)

    tokenizer.set_vocab(load_vocab_config("v2_1_sexp_dms"))
    token_ids = tokenizer.encode(ps)
    print(token_ids)
