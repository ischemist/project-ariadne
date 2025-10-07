"""custom exception types for the directmultistep project."""


class DMSException(Exception):
    """base exception for all project-specific errors."""

    pass


class InvalidSmilesError(DMSException):
    """Raised when a SMILES string is malformed or cannot be processed."""

    pass


class ConfigurationError(DMSException):
    """raised for errors related to model or experiment configuration."""

    pass


class ModelConfigurationError(ConfigurationError):
    """raised for errors in model architecture configuration like invalid dimensions."""

    pass


class DataError(DMSException):
    """base exception for data-related errors."""

    pass


class ParsingError(DataError):
    """a generic parsing error"""

    pass


class RouteParsingError(ParsingError):
    """raised when parsing a route dictionary fails."""

    pass


class TokenizationError(DataError):
    """raised for errors during the tokenization process, like unknown tokens."""

    pass


class VocabularyError(DataError):
    """raised for errors during vocabulary creation or validation."""

    pass


class FileIOError(DataError):
    """raised for file I/O operations (read/write/not found)."""

    pass


class FileFormatError(DataError):
    """raised when file content doesn't match expected format."""

    pass


class InferenceError(DMSException):
    """raised for errors during model inference, like beam search failures."""

    pass


class ModelRuntimeError(DMSException):
    """raised for internal model execution errors and invalid runtime state."""

    pass
