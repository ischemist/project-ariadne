from unittest.mock import mock_open, patch

import pytest

from directmultistep.configs import SpecialTokensConfig, VocabConfig
from directmultistep.data.io import load_vocab_config
from directmultistep.exceptions import ConfigurationError


@pytest.mark.unit
def test_load_vocab_config_success():
    # Arrange: Define a valid YAML config string
    valid_yaml = """
version: 1.0
description: "Test vocabulary"
special_tokens:
  sos_token: "<s>"
  eos_token: "</s>"
  pad_token: "<pad>"
vocab:
  "<s>": 0
  "</s>": 1
  "<pad>": 2
  "C": 3
  "O": 4
"""
    expected_config = VocabConfig(
        version=1.0,
        description="Test vocabulary",
        special_tokens=SpecialTokensConfig(sos_token="<s>", eos_token="</s>", pad_token="<pad>"),
        vocab={"<s>": 0, "</s>": 1, "<pad>": 2, "C": 3, "O": 4},
    )

    # Act: Mock the file opening and load the config
    with patch("directmultistep.data.io.resources.files") as mock_files:
        mock_file = mock_open(read_data=valid_yaml)
        mock_files.return_value.joinpath.return_value.open.return_value.__enter__.return_value = mock_file()
        result = load_vocab_config("v1_dms")

    # Assert: Check that the correct config is returned
    assert result == expected_config


@pytest.mark.unit
def test_load_vocab_config_file_not_found():
    # Arrange & Act & Assert: Mock open to raise FileNotFoundError
    with patch("directmultistep.data.io.resources.files") as mock_files:
        mock_files.return_value.joinpath.return_value.open.side_effect = FileNotFoundError("File not found")

        with pytest.raises(ConfigurationError, match="vocab config 'v1_dms_vocab.yaml' not found"):
            load_vocab_config("v1_dms")


@pytest.mark.unit
def test_load_vocab_config_validation_error():
    # Arrange: Define an invalid YAML config string (missing required field)
    invalid_yaml = """
version: 1.0
description: "Invalid vocabulary"
special_tokens:
  sos_token: "<s>"
  eos_token: "</s>"
  # Missing pad_token
vocab:
  "<s>": 0
  "</s>": 1
  "C": 3
"""

    # Act & Assert: Mock the file and expect ConfigurationError due to validation
    with patch("directmultistep.data.io.resources.files") as mock_files:
        mock_file = mock_open(read_data=invalid_yaml)
        mock_files.return_value.joinpath.return_value.open.return_value.__enter__.return_value = mock_file()
        with pytest.raises(ConfigurationError, match="vocab config 'v1_dms_vocab.yaml' is invalid"):
            load_vocab_config("v1_dms")


@pytest.mark.unit
def test_load_vocab_config_special_token_not_in_vocab():
    # Arrange: YAML with special token not in vocab
    yaml_with_missing_token = """
version: 1.0
description: "Test vocabulary with missing special token"
special_tokens:
  sos_token: "<s>"
  eos_token: "</s>"
  pad_token: "<pad>"
vocab:
  "<s>": 0
  "</s>": 1
  # Missing "<pad>": 2
  "C": 3
  "O": 4
"""

    # Act & Assert: Should raise ConfigurationError due to missing special token
    with patch("directmultistep.data.io.resources.files") as mock_files:
        mock_file = mock_open(read_data=yaml_with_missing_token)
        mock_files.return_value.joinpath.return_value.open.return_value.__enter__.return_value = mock_file()
        with pytest.raises(ConfigurationError, match="vocab config 'v1_dms_vocab.yaml' is invalid"):
            load_vocab_config("v1_dms")
