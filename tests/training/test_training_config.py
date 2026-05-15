from pathlib import Path

import pytest

from icariadne.model.config import ModelConfig
from icariadne.training.config import (
    CheckpointConfig,
    DataConfig,
    LossEvalSetConfig,
    OptimizerConfig,
    TrainConfig,
)


@pytest.mark.unit
def test_data_config_derives_correct_paths():
    # arrange: added bucket_boundaries to satisfy the model
    config = DataConfig(
        logbook_dir=Path("/tmp/logbook"),
        dataset_dir=Path("/tmp/dataset"),
        train_file="training-sequences-t-tl/training-augmented.sexpr",
        val_files={"validation": "validation-query.sexpr.gz"},
        test_sequences_dir=Path("/tmp/test-sequences"),
        test_files={"benchmark": "mkt-cnv-160-query.sexpr.gz"},
        eval_sets={
            "holdout": LossEvalSetConfig(
                sequences_dir=Path("/tmp/holdout-sequences"),
                files={"query": "holdout-query.sexpr.gz"},
            )
        },
        vocab_name="v1",
        bucket_boundaries=[100, 200, 300],
    )

    # act & assert
    assert config.train_path == Path("/tmp/dataset/training-sequences-t-tl/training-augmented.sexpr")
    assert config.train_file_gz == Path("/tmp/dataset/training-sequences-t-tl/training-augmented.sexpr.gz")
    assert config.val_paths == {"validation": Path("/tmp/dataset/validation-sequences/validation-query.sexpr.gz")}
    assert config.test_paths == {"benchmark": Path("/tmp/test-sequences/mkt-cnv-160-query.sexpr.gz")}
    assert config.loss_eval_paths == {
        "val": {"validation": Path("/tmp/dataset/validation-sequences/validation-query.sexpr.gz")},
        "test": {"benchmark": Path("/tmp/test-sequences/mkt-cnv-160-query.sexpr.gz")},
        "holdout": {"query": Path("/tmp/holdout-sequences/holdout-query.sexpr.gz")},
    }
    assert config.train_manifest == Path("/tmp/dataset/training-sequences-t-tl/training-augmented.manifest.json")
    assert config.val_manifest == Path("/tmp/dataset/validation-sequences/validation.manifest.json")


@pytest.mark.unit
def test_data_config_requires_test_sequences_dir_with_test_files():
    config = DataConfig(
        logbook_dir=Path("/tmp/logbook"),
        dataset_dir=Path("/tmp/dataset"),
        train_file="training.sexpr",
        test_files={"query": "benchmark-query.sexpr.gz"},
        vocab_name="v1",
        bucket_boundaries=[100],
    )

    with pytest.raises(ValueError, match="test_sequences_dir must be set"):
        _ = config.test_paths


@pytest.mark.unit
@pytest.mark.parametrize("reserved_split_name", ["val", "test"])
def test_data_config_rejects_reserved_eval_set_names(reserved_split_name: str):
    config = DataConfig(
        logbook_dir=Path("/tmp/logbook"),
        dataset_dir=Path("/tmp/dataset"),
        train_file="training.sexpr",
        eval_sets={
            reserved_split_name: LossEvalSetConfig(
                sequences_dir=Path("/tmp/eval-sequences"),
                files={"query": "query.sexpr.gz"},
            )
        },
        vocab_name="v1",
        bucket_boundaries=[100],
    )

    with pytest.raises(ValueError, match=f"eval_sets key '{reserved_split_name}' is reserved"):
        _ = config.loss_eval_paths


@pytest.mark.unit
def test_train_config_derives_correct_paths():
    """
    verifies that the checkpoint_dir and metrics_dir properties
    construct the correct paths from the base configuration.
    """
    # 1. arrange: construct a minimal but valid config object.
    # added bucket_boundaries to the nested DataConfig.
    config = TrainConfig(
        run_name="test-run-123",
        data=DataConfig(
            logbook_dir=Path("/tmp/logbook"),
            dataset_dir=Path("/tmp/folder"),
            train_file="training-sequences-t-tl/training-augmented.sexpr",
            val_files={"validation": "validation-query.sexpr.gz"},
            vocab_name="",
            bucket_boundaries=[100],
        ),
        model=ModelConfig(vocab_dim=53, hid_dim=128, n_layers=2, n_heads=4, ff_mult=4),
        optimizer=OptimizerConfig(),
        checkpoint=CheckpointConfig(save_dir=Path("/tmp/runs")),
    )
    expected_checkpoint_dir = Path("/tmp/logbook/test-run-123/training/checkpoints")
    expected_metrics_dir = Path("/tmp/logbook/test-run-123/training/metrics")

    # 2. act: access the properties being tested.
    checkpoint_dir = config.checkpoint_dir
    metrics_dir = config.metrics_dir

    # 3. assert: check that the derived paths match expectations.
    assert checkpoint_dir == expected_checkpoint_dir
    assert metrics_dir == expected_metrics_dir
