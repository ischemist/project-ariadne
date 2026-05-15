import gzip
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from directmultistep.configs import VocabConfig
from directmultistep.data.io import (
    load_jsonl,
    load_routes_from_sexpr,
    load_stock,
    load_vocab_config,
    load_yaml,
    save_jsonl,
    save_lines_gz,
    save_yaml,
    stream_routes_from_sexpr,
    stream_sequence_from_sexpr,
)
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import ConfigurationError, FileFormatError, FileIOError
from directmultistep.logging import logger as dms_logger


@pytest.mark.unit
def test_load_vocab_config_success():
    # Arrange: Define a valid YAML config string
    valid_yaml = """
version: 1.0
description: "Test vocabulary"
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
        vocab={"<s>": 0, "</s>": 1, "<pad>": 2, "C": 3, "O": 4},
    )

    # Act: Mock the file opening and load the config
    with patch("directmultistep.data.io.data.resources.files") as mock_files:
        mock_file = mock_open(read_data=valid_yaml)
        mock_files.return_value.joinpath.return_value.open.return_value.__enter__.return_value = mock_file()
        result = load_vocab_config("v2_1_sexp_dms")

    # Assert: Check that the correct config is returned
    assert result == expected_config


@pytest.mark.unit
def test_save_lines_gz_writes_deterministic_gzip_bytes(tmp_path: Path):
    first_path = tmp_path / "first.sexpr.gz"
    second_path = tmp_path / "second.sexpr.gz"
    lines = ["line one", "line two", "line three"]

    for path in (first_path, second_path):
        save_lines_gz(lines, path)

    assert first_path.read_bytes() == second_path.read_bytes()


@pytest.mark.unit
def test_save_jsonl_round_trips_gzip(tmp_path: Path):
    path = tmp_path / "records.jsonl.gz"
    rows = [{"a": 1}, {"b": [1, 2, 3]}]

    save_jsonl(rows, path)

    assert load_jsonl(path) == rows


@pytest.mark.unit
def test_save_yaml_round_trips_gzip(tmp_path: Path):
    path = tmp_path / "config.yaml.gz"
    payload = {"version": 1, "description": "test", "enabled": True}

    save_yaml(payload, path, sort_keys=False)

    assert load_yaml(path) == payload


@pytest.mark.unit
def test_load_vocab_config_file_not_found():
    # Arrange & Act & Assert: Mock open to raise FileNotFoundError
    with patch("directmultistep.data.io.data.resources.files") as mock_files:
        mock_files.return_value.joinpath.return_value.open.side_effect = FileNotFoundError("File not found")

        with pytest.raises(ConfigurationError, match="vocab config 'v2_1_sexp_dms_vocab.yaml' not found") as exc_info:
            load_vocab_config("v2_1_sexp_dms")

    assert exc_info.value.code == "config.vocab_not_found"
    assert exc_info.value.context == {
        "resource_path": "v2_1_sexp_dms_vocab.yaml",
        "version": "v2_1_sexp_dms",
    }
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)


@pytest.mark.unit
def test_load_vocab_config_validation_error():
    # Arrange: Define an invalid YAML config string (missing required field)
    invalid_yaml = """
version: 1.0
vocab:
  "<s>": 0
  "</s>": 1
  "C": 3
"""

    # Act & Assert: Mock the file and expect ConfigurationError due to validation
    with patch("directmultistep.data.io.data.resources.files") as mock_files:
        mock_file = mock_open(read_data=invalid_yaml)
        mock_files.return_value.joinpath.return_value.open.return_value.__enter__.return_value = mock_file()
        with pytest.raises(ConfigurationError, match="vocab config 'v2_1_sexp_dms_vocab.yaml' is invalid"):
            load_vocab_config("v2_1_sexp_dms")


@pytest.mark.unit
def test_load_vocab_config_invalid_vocab_type():
    # Arrange: YAML with invalid vocab type
    yaml_with_invalid_vocab = """
version: 1.0
description: "Test vocabulary with invalid vocab type"
vocab:
  "<s>": "zero"
  "</s>": 1
  "C": 3
  "O": 4
"""

    # Act & Assert: Should raise ConfigurationError due to invalid vocab value type
    with patch("directmultistep.data.io.data.resources.files") as mock_files:
        mock_file = mock_open(read_data=yaml_with_invalid_vocab)
        mock_files.return_value.joinpath.return_value.open.return_value.__enter__.return_value = mock_file()
        with pytest.raises(ConfigurationError, match="vocab config 'v2_1_sexp_dms_vocab.yaml' is invalid"):
            load_vocab_config("v2_1_sexp_dms")


# a simple mock fixture for a valid s-expression
@pytest.fixture
def valid_sexpr():
    return "(reaction (mol C) (children (leaf (mol O)) (leaf (mol N))))"


# mock a RouteNode class for isolated testing
@pytest.fixture()
def mock_routenode(mocker, valid_sexpr):
    mock = mocker.patch("directmultistep.data.io.RouteNode")

    # mock the class method `from_s_expr`
    mock.from_s_expr.return_value = mocker.MagicMock(spec=RouteNode)
    mock.from_s_expr.side_effect = lambda x: (
        mocker.MagicMock(spec=RouteNode, sexpr=x)
        if x == valid_sexpr
        else mocker.MagicMock(side_effect=ValueError("bad sexpr"))
    )
    return mock


@pytest.mark.unit
class TestStreamRoutesFromSexpr:
    def test_streams_from_gzipped_file(self, tmp_path: Path, valid_sexpr):
        # 1. arrange
        p = tmp_path / "test.sexpr.gz"
        with gzip.open(p, "wt") as f:
            f.write(valid_sexpr + "\n")
            f.write(valid_sexpr + "\n")

        # 2. act
        routes = list(stream_routes_from_sexpr(p))

        # 3. assert
        assert len(routes) == 2
        assert all(isinstance(r, RouteNode) for r in routes)

    def test_streams_from_uncompressed_file(self, tmp_path: Path, valid_sexpr):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        p.write_text(valid_sexpr + "\n" + valid_sexpr)

        # 2. act
        routes = list(stream_routes_from_sexpr(p))

        # 3. assert
        assert len(routes) == 2

    def test_handles_empty_and_whitespace_lines(self, tmp_path: Path, valid_sexpr):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        content = f"{valid_sexpr}\n\n   \n{valid_sexpr}\n"
        p.write_text(content)

        # 2. act
        routes = list(stream_routes_from_sexpr(p))

        # 3. assert
        assert len(routes) == 2

    def test_handles_empty_file(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "empty.sexpr.gz"
        p.touch()

        # 2. act
        routes = list(stream_routes_from_sexpr(p))

        # 3. assert
        assert len(routes) == 0

    def test_raises_on_missing_file(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "nonexistent.sexpr.gz"

        # 2. act & 3. assert
        with pytest.raises(FileIOError, match="file not found"):
            list(stream_routes_from_sexpr(p))

    def test_raises_on_bad_sexpr(self, tmp_path: Path, valid_sexpr):
        # 1. arrange
        p = tmp_path / "bad.sexpr.gz"
        with gzip.open(p, "wt") as f:
            f.write(valid_sexpr + "\n")
            f.write("this is not valid\n")

        # 2. act & 3. assert
        stream = stream_routes_from_sexpr(p)
        assert isinstance(next(stream), RouteNode)  # first one is good
        with pytest.raises(FileFormatError, match="failed to parse route on line 2") as exc_info:
            next(stream)

        assert exc_info.value.code == "io.route_parse_failed"
        assert exc_info.value.context["path"] == str(p)
        assert exc_info.value.context["line_number"] == 2
        assert isinstance(exc_info.value.__cause__, Exception)

    def test_raises_file_io_error_on_os_error(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        p.touch()
        m = mock_open()
        m.return_value.__iter__.side_effect = OSError("something broke")

        # 2. act & 3. assert
        with patch("builtins.open", m):  # noqa: SIM117
            with pytest.raises(FileIOError, match=f"unexpected error reading from {p}") as exc_info:
                list(stream_routes_from_sexpr(p))

        assert exc_info.value.code == "io.read_failed"
        assert exc_info.value.context == {"path": str(p)}
        assert isinstance(exc_info.value.__cause__, OSError)

    def test_programmer_errors_propagate(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        p.touch()
        m = mock_open()
        m.return_value.__iter__.side_effect = RuntimeError("something broke")

        # 2. act & 3. assert
        with patch("builtins.open", m):  # noqa: SIM117
            with pytest.raises(RuntimeError, match="something broke"):
                list(stream_routes_from_sexpr(p))


@pytest.mark.unit
class TestLoadRoutesFromSexpr:
    def test_loads_all_routes_at_once(self, tmp_path: Path, valid_sexpr):
        # 1. arrange
        p = tmp_path / "test.sexpr.gz"
        with gzip.open(p, "wt") as f:
            f.write(valid_sexpr + "\n")
            f.write(valid_sexpr + "\n")
            f.write(valid_sexpr + "\n")

        # 2. act
        routes = load_routes_from_sexpr(p)

        # 3. assert
        assert isinstance(routes, list)
        assert len(routes) == 3


@pytest.mark.unit
class TestStreamSequenceFromSexpr:
    def test_streams_from_gzipped_file(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr.gz"
        content = "line one\nline two\n"
        with gzip.open(p, "wt") as f:
            f.write(content)

        # 2. act
        sequences = list(stream_sequence_from_sexpr(p))

        # 3. assert
        assert sequences == ["line one", "line two"]

    def test_streams_from_uncompressed_file(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        content = "line one\nline two"
        p.write_text(content)

        # 2. act
        sequences = list(stream_sequence_from_sexpr(p))

        # 3. assert
        assert sequences == ["line one", "line two"]

    def test_handles_empty_and_whitespace_lines(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        content = "line one\n\n  \nline two\n"
        p.write_text(content)

        # 2. act
        sequences = list(stream_sequence_from_sexpr(p))

        # 3. assert
        assert sequences == ["line one", "line two"]

    def test_handles_empty_file(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "empty.sexpr"
        p.touch()

        # 2. act
        sequences = list(stream_sequence_from_sexpr(p))

        # 3. assert
        assert len(sequences) == 0

    def test_raises_on_missing_file(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "nonexistent.sexpr.gz"

        # 2. act & 3. assert
        with pytest.raises(FileIOError, match="file not found"):
            list(stream_sequence_from_sexpr(p))

    def test_raises_file_io_error_on_os_error(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        p.touch()
        m = mock_open()
        m.return_value.__iter__.side_effect = OSError("something broke")

        # 2. act & 3. assert
        with patch("builtins.open", m):  # noqa: SIM117
            with pytest.raises(FileIOError, match=f"unexpected error reading from {p}") as exc_info:
                list(stream_sequence_from_sexpr(p))

        assert exc_info.value.code == "io.read_failed"
        assert exc_info.value.context == {"path": str(p)}
        assert isinstance(exc_info.value.__cause__, OSError)

    def test_programmer_errors_propagate(self, tmp_path: Path):
        # 1. arrange
        p = tmp_path / "test.sexpr"
        p.touch()
        m = mock_open()
        m.return_value.__iter__.side_effect = RuntimeError("something broke")

        # 2. act & 3. assert
        with patch("builtins.open", m):  # noqa: SIM117
            with pytest.raises(RuntimeError, match="something broke"):
                list(stream_sequence_from_sexpr(p))


def test_load_stock_assumes_canonical(tmp_path: Path, mocker):
    # 1. arrange
    stock_file = tmp_path / "stock.smi"
    # note: OCC is non-canonical and should be preserved as-is
    stock_smiles = ["C", "O", "N", "OCC"]
    stock_file.write_text("\n".join(stock_smiles))

    # spy on the logger to ensure the warning is issued
    log_spy = mocker.spy(dms_logger, "warning")

    # 2. act
    stock_set = load_stock(stock_file)

    # 3. assert
    # should contain exactly what's in the file, no canonicalization
    expected_set = {"C", "O", "N", "OCC"}
    assert stock_set == expected_set
    assert "CCO" not in stock_set

    log_spy.assert_called_once_with("loading stock without canonicalization. ensure stock file is pre-canonicalized.")


def test_load_stock_with_header(tmp_path: Path):
    # 1. arrange
    stock_file = tmp_path / "stock.smi"
    stock_file.write_text("SMILES\nC\nO")

    # 2. act
    stock_set = load_stock(stock_file, skip_header=True)

    # 3. assert
    assert stock_set == {"C", "O"}
    assert "SMILES" not in stock_set


def test_load_stock_from_gzipped_file(tmp_path: Path):
    stock_file = tmp_path / "stock.smi.gz"
    with gzip.open(stock_file, "wt") as f:
        f.write("C\nO\n")

    stock_set = load_stock(stock_file)

    assert stock_set == {"C", "O"}


@pytest.mark.unit
def test_load_stock_strips_whitespace_and_skips_blank_lines(tmp_path: Path):
    stock_file = tmp_path / "stock.smi"
    stock_file.write_text("  C  \n\n\t \nO\r\n")

    stock_set = load_stock(stock_file)

    assert stock_set == {"C", "O"}
