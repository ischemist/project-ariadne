from pydantic import BaseModel, model_validator


class SpecialTokensConfig(BaseModel):
    """defines the set of special tokens for a vocabulary."""

    sos_token: str
    eos_token: str
    pad_token: str


class VocabConfig(BaseModel):
    """
    a validated configuration model for a vocabulary file.
    this class is the single source of truth for what constitutes a valid vocab.
    """

    version: float
    description: str
    special_tokens: SpecialTokensConfig
    vocab: dict[str, int]

    @model_validator(mode="after")
    def check_special_tokens_in_vocab(self) -> "VocabConfig":
        """
        post-validation check to ensure all defined special tokens
        are actually present as keys in the vocabulary mapping.
        """
        defined_tokens = vars(self.special_tokens).values()
        for token in defined_tokens:
            if token not in self.vocab:
                raise ValueError(f"special token '{token}' is defined but not found in the vocab mapping.")
        return self
