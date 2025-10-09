import csv
from pathlib import Path

import pytest

# assuming your code lives in a src-layout
from directmultistep.training.logging import CSVLogger


@pytest.mark.unit
def test_logger_creates_directory_if_not_exists(tmp_path: Path):
    # 1. Arrange
    log_dir = tmp_path / "new_logs"
    assert not log_dir.exists()

    # 2. Act
    _ = CSVLogger(log_dir=log_dir)

    # 3. Assert
    assert log_dir.exists()
    assert log_dir.is_dir()


@pytest.mark.unit
def test_logger_creates_first_log_file_in_empty_dir(tmp_path: Path):
    # 1. Arrange
    # an empty tmp_path is provided by the fixture

    # 2. Act
    logger = CSVLogger(log_dir=tmp_path)

    # 3. Assert
    expected_file = tmp_path / "iter_0.csv"
    assert logger.log_file == expected_file


@pytest.mark.unit
def test_logger_increments_log_file_index_correctly(tmp_path: Path):
    # 1. Arrange
    (tmp_path / "iter_0.csv").touch()
    (tmp_path / "iter_1.csv").touch()

    # 2. Act
    logger = CSVLogger(log_dir=tmp_path)

    # 3. Assert
    expected_file = tmp_path / "iter_2.csv"
    assert logger.log_file == expected_file


@pytest.mark.unit
def test_logger_handles_gaps_in_log_file_indices(tmp_path: Path):
    # 1. Arrange
    (tmp_path / "iter_0.csv").touch()
    (tmp_path / "iter_3.csv").touch()  # create a gap

    # 2. Act
    logger = CSVLogger(log_dir=tmp_path)

    # 3. Assert
    # it should find the max index (3) and add 1
    expected_file = tmp_path / "iter_4.csv"
    assert logger.log_file == expected_file


@pytest.mark.unit
def test_logger_ignores_non_matching_files_in_log_dir(tmp_path: Path):
    # 1. Arrange
    (tmp_path / "iter_0.csv").touch()
    (tmp_path / "config.yaml").touch()
    (tmp_path / "random_file.txt").touch()
    (tmp_path / "iter_but_wrong_ext.log").touch()

    # 2. Act
    logger = CSVLogger(log_dir=tmp_path)

    # 3. Assert
    expected_file = tmp_path / "iter_1.csv"
    assert logger.log_file == expected_file


@pytest.mark.unit
def test_log_writes_header_and_first_row(tmp_path: Path):
    # 1. Arrange
    logger = CSVLogger(log_dir=tmp_path)
    data = {"step": 0, "loss": 0.1234, "lr": 1e-4}

    # 2. Act
    logger.log(data)

    # 3. Assert
    log_file = tmp_path / "iter_0.csv"
    assert log_file.exists()
    with open(log_file) as f:
        content = f.readlines()

    assert len(content) == 2
    assert content[0].strip() == "step,loss,lr"
    assert content[1].strip() == "0,0.1234,0.0001"


@pytest.mark.unit
def test_log_appends_subsequent_rows_correctly(tmp_path: Path):
    # 1. Arrange
    logger = CSVLogger(log_dir=tmp_path)
    data1 = {"step": 0, "loss": 0.5}
    data2 = {"step": 1, "loss": 0.4}

    # 2. Act
    logger.log(data1)
    logger.log(data2)

    # 3. Assert
    with open(logger.log_file) as f:
        content = f.read().strip().split("\n")

    assert len(content) == 3
    assert content[0] == "step,loss"
    assert content[1] == "0,0.5"
    assert content[2] == "1,0.4"


@pytest.mark.unit
def test_log_handles_missing_keys_in_subsequent_logs(tmp_path: Path):
    # 1. Arrange
    logger = CSVLogger(log_dir=tmp_path)
    data_full = {"step": 0, "loss": 0.5, "lr": 1e-4}
    data_partial = {"step": 1, "loss": 0.4}  # 'lr' is missing

    # 2. Act
    logger.log(data_full)
    logger.log(data_partial)

    # 3. Assert
    with open(logger.log_file, newline="") as f:
        reader = csv.reader(f)
        lines = list(reader)

    assert lines[0] == ["step", "loss", "lr"]
    assert lines[1] == ["0", "0.5", "0.0001"]
    assert lines[2] == ["1", "0.4", ""]  # asserts missing key results in empty field


@pytest.mark.unit
def test_log_ignores_extra_keys_in_subsequent_logs(tmp_path: Path):
    # 1. Arrange
    logger = CSVLogger(log_dir=tmp_path)
    data_initial = {"step": 0, "loss": 0.5}
    data_extra = {"step": 1, "loss": 0.4, "extra_metric": 99}

    # 2. Act
    logger.log(data_initial)
    logger.log(data_extra)

    # 3. Assert
    with open(logger.log_file, newline="") as f:
        reader = csv.reader(f)
        lines = list(reader)

    # header is fixed on first log, extra keys are ignored
    assert lines[0] == ["step", "loss"]
    assert len(lines[0]) == 2
    assert lines[1] == ["0", "0.5"]
    assert lines[2] == ["1", "0.4"]
    assert len(lines[2]) == 2
