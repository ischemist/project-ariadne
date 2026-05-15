from pydantic import BaseModel


class VocabConfig(BaseModel):
    """
    a validated configuration model for a vocabulary file.
    this class is the single source of truth for what constitutes a valid vocab.
    """

    version: float
    description: str
    vocab: dict[str, int]
