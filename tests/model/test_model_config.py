from typing import TypedDict

import pytest
from pydantic import ValidationError

from directmultistep.model import ModelConfig


class ModelConfigParams(TypedDict, total=False):
    """TypedDict for ModelConfig parameters."""

    vocab_dim: int
    hid_dim: int
    n_layers: int
    n_heads: int
    ff_mult: int
    dropout: float
    n_experts: int
    top_k: int


@pytest.mark.unit
def test_config_creates_successfully_with_valid_params():
    """tests that ModelConfig can be created with valid parameters."""
    # 1. Arrange
    valid_params: ModelConfigParams = {
        "vocab_dim": 100,
        "hid_dim": 128,  # divisible by 8
        "n_layers": 2,
        "n_heads": 8,
        "ff_mult": 4,
    }

    # 2. Act
    config = ModelConfig(**valid_params)

    # 3. Assert
    assert config.vocab_dim == 100
    assert config.hid_dim == 128
    assert config.n_layers == 2
    assert config.n_heads == 8
    assert config.ff_mult == 4


@pytest.mark.unit
def test_config_raises_error_on_indivisible_dims():
    """tests that hid_dim must be divisible by n_heads."""
    # 1. Arrange
    invalid_params: ModelConfigParams = {
        "vocab_dim": 100,
        "hid_dim": 100,  # not divisible by 8
        "n_layers": 2,
        "n_heads": 8,
        "ff_mult": 4,
    }

    # 2. Act & 3. Assert
    with pytest.raises(ValidationError, match="must be divisible"):
        ModelConfig(**invalid_params)


@pytest.mark.unit
def test_config_raises_error_on_invalid_moe_params():
    """tests that top_k must be set if n_experts is set."""
    # 1. Arrange
    invalid_params: ModelConfigParams = {
        "vocab_dim": 100,
        "hid_dim": 128,
        "n_layers": 2,
        "n_heads": 8,
        "ff_mult": 4,
        "n_experts": 4,
        "top_k": 0,  # THIS is the error
    }

    # 2. Act & 3. Assert
    with pytest.raises(ValidationError, match="top_k must also be > 0"):
        ModelConfig(**invalid_params)


@pytest.mark.unit
def test_config_raises_error_when_top_k_exceeds_experts():
    """tests that top_k cannot be greater than n_experts."""
    # 1. Arrange
    invalid_params: ModelConfigParams = {
        "vocab_dim": 100,
        "hid_dim": 128,
        "n_layers": 2,
        "n_heads": 8,
        "ff_mult": 4,
        "n_experts": 4,
        "top_k": 5,  # the invalid configuration
    }

    # 2. Act & 3. Assert
    with pytest.raises(ValidationError, match="cannot be greater than"):
        ModelConfig(**invalid_params)
