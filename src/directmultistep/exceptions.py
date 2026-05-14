"""structured exception types for the directmultistep project."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar


class DMSException(Exception):
    """base exception for project-specific failures with stable machine meaning."""

    default_code: ClassVar[str] = "dms.error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: Mapping[str, Any] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code or self.default_code
        self.context = dict(context or {})
        self.retryable = retryable

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """return the structured form for logging, metrics, or persistence."""
        return {
            "code": self.code,
            "message": self.message,
            "context": self.context,
            "retryable": self.retryable,
        }


class ConfigurationError(DMSException):
    """raised for errors related to model or experiment configuration."""

    default_code = "config.invalid"


class ModelConfigurationError(ConfigurationError):
    """raised for errors in model architecture configuration like invalid dimensions."""

    default_code = "model.config_invalid"


class DataError(DMSException):
    """base exception for data-related errors."""

    default_code = "data.error"


class ParsingError(DataError):
    """a generic parsing error."""

    default_code = "data.parse_error"


class RouteParsingError(ParsingError):
    """raised when parsing route or prompt syntax fails."""

    default_code = "route.parse_error"


class TokenizationError(DataError):
    """raised for errors during tokenization, like missing vocab or unknown tokens."""

    default_code = "tokenizer.error"


class VocabularyError(DataError):
    """raised for errors during vocabulary creation or validation."""

    default_code = "vocab.invalid"


class FileIOError(DataError):
    """raised for file I/O operations like read, write, or missing files."""

    default_code = "io.error"


class FileFormatError(DataError):
    """raised when file content or compression doesn't match the expected format."""

    default_code = "io.invalid_format"


class ChemError(DMSException):
    """base exception for chemistry-related boundary failures."""

    default_code = "chem.error"


class InvalidSmilesError(ChemError):
    """raised when a smiles string is malformed or cannot be processed."""

    default_code = "chem.invalid_smiles"


class ChemRuntimeError(ChemError):
    """raised when the chemistry backend fails unexpectedly."""

    default_code = "chem.runtime_error"


class InferenceError(DMSException):
    """raised for errors during model inference, like beam search failures."""

    default_code = "inference.error"


class ModelRuntimeError(DMSException):
    """raised for internal model execution errors and invalid runtime state."""

    default_code = "model.runtime_error"
