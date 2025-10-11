import csv
from pathlib import Path

import pytest

from directmultistep.training.logging import CSVLogger

# ---- tests for file and directory handling ----


@pytest.mark.unit
def test_logger_creates_directory_if_not_exists(tmp_path: Path):
    # 1. arrange
    log_dir = tmp_path / "new_logs"
    assert not log_dir.exists()
    # 2. act
    _ = CSVLogger(log_dir=log_dir)
    # 3. assert
    assert log_dir.exists()
    assert log_dir.is_dir()


@pytest.mark.unit
def test_logger_increments_log_file_index_correctly(tmp_path: Path):
    # 1. arrange
    (tmp_path / "iter_0.csv").touch()
    (tmp_path / "iter_1.csv").touch()
    # 2. act
    logger = CSVLogger(log_dir=tmp_path)
    # 3. assert
    assert logger.log_file == tmp_path / "iter_2.csv"


@pytest.mark.unit
def test_logger_handles_gaps_in_log_file_indices(tmp_path: Path):
    # 1. arrange
    (tmp_path / "iter_0.csv").touch()
    (tmp_path / "iter_3.csv").touch()
    # 2. act
    logger = CSVLogger(log_dir=tmp_path)
    # 3. assert
    assert logger.log_file == tmp_path / "iter_4.csv"


# ---- tests for logging behavior ----


@pytest.mark.unit
def test_log_writes_sorted_header_and_first_row(tmp_path: Path):
    # 1. arrange
    logger = CSVLogger(log_dir=tmp_path)
    data = {"step": 0, "loss": 0.1234, "lr": 1e-4}
    # 2. act
    logger.log(data)
    # 3. assert
    log_file = tmp_path / "iter_0.csv"
    assert log_file.exists()
    with open(log_file) as f:
        reader = csv.reader(f)
        lines = list(reader)
    assert lines[0] == ["loss", "lr", "step"]  # sorted header
    assert lines[1] == ["0.1234", "0.0001", "0"]  # sorted values


@pytest.mark.unit
def test_log_handles_missing_keys_by_writing_empty_field(tmp_path: Path):
    # 1. arrange
    logger = CSVLogger(log_dir=tmp_path)
    data_full = {"step": 0, "loss": 0.5, "lr": 1e-4}
    data_partial = {"step": 1, "loss": 0.4}
    # 2. act
    logger.log(data_full)
    logger.log(data_partial)
    # 3. assert
    with open(logger.log_file, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == ["loss", "lr", "step"]  # sorted
    assert rows[0] == {"loss": "0.5", "lr": "0.0001", "step": "0"}
    # DictReader correctly reads the empty field for 'lr' as '' or None depending on version,
    # so we check the specific values we know are there.
    assert rows[1]["loss"] == "0.4"
    assert rows[1]["step"] == "1"
    assert rows[1]["lr"] == ""


@pytest.mark.unit
def test_logger_rewrites_file_with_new_header_on_new_key(tmp_path: Path):
    """
    this is the critical test for the new dynamic header behavior.
    it replaces the old, incorrect `test_log_ignores_extra_keys` test.
    """
    # 1. arrange
    logger = CSVLogger(log_dir=tmp_path)
    data_train = {"step": 1, "train_loss": 0.5}
    data_val = {"step": 1, "val_loss": 0.1}  # new key introduced

    # 2. act
    logger.log(data_train)  # first log, establishes header: ['step', 'train_loss']
    logger.log(data_val)  # second log, triggers rewrite

    # 3. assert
    with open(logger.log_file, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # assert 1: the header was correctly updated and sorted
    expected_header = ["step", "train_loss", "val_loss"]
    assert reader.fieldnames == expected_header

    # assert 2: the data from before the rewrite is preserved and padded
    assert len(rows) == 2
    assert rows[0]["step"] == "1"
    assert rows[0]["train_loss"] == "0.5"
    assert rows[0]["val_loss"] == ""  # padded correctly

    # assert 3: the new data is present and padded
    assert rows[1]["step"] == "1"
    assert rows[1]["train_loss"] == ""  # padded correctly
    assert rows[1]["val_loss"] == "0.1"


@pytest.mark.unit
def test_logger_reads_header_from_existing_file_on_first_log(tmp_path: Path):
    """
    tests the specific code path where the log file already exists when .log()
    is called for the first time on a new logger instance. this covers the
    case where the logger needs to learn the schema from the file.
    """
    # 1. arrange
    # manually create a log file to simulate a pre-existing state.
    log_file = tmp_path / "iter_0.csv"
    pre_existing_header = ["loss", "step"]
    with open(log_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pre_existing_header)
        writer.writeheader()
        writer.writerow({"step": 0, "loss": 0.5})

    # now, create a NEW logger instance. its __init__ will determine the
    # log file should be "iter_1.csv", but we will force it to use the
    # existing file to test the header-reading logic.
    logger = CSVLogger(log_dir=tmp_path)
    logger.log_file = log_file  # force it to use the file we just made

    # this is the crucial pre-condition for the test: the logger object
    # hasn't logged anything yet, so its fieldnames are unknown.
    assert logger.fieldnames is None

    new_data = {"step": 1, "loss": 0.4}

    # 2. act
    # this call will find the file exists, see that self.fieldnames is None,
    # and trigger the code path to read the header from the file.
    logger.log(new_data)

    # 3. assert
    # assert 1: the logger correctly learned the fieldnames from the file.
    assert logger.fieldnames == pre_existing_header

    # assert 2: the new data was correctly appended.
    with open(log_file, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0] == {"loss": "0.5", "step": "0"}
    assert rows[1] == {"loss": "0.4", "step": "1"}
