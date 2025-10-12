from pathlib import Path

import pytest

from directmultistep.model.config import ModelConfig
from directmultistep.training.config import (
    CheckpointConfig,
    DataConfig,
    OptimizerConfig,
    TrainConfig,
)


@pytest.mark.unit
def test_data_config_derives_correct_paths():
    # arrange: added bucket_boundaries to satisfy the model
    config = DataConfig(
        dataset_folder="/tmp/dataset",
        train_file="train.sexpr.gz",
        val_file="val.sexpr.gz",
        vocab_name="v1",
        bucket_boundaries=[100, 200, 300],
    )
    expected_train_path = Path("/tmp/dataset/train.sexpr.gz")
    expected_val_path = Path("/tmp/dataset/val.sexpr.gz")
    expected_train_manifest = Path("/tmp/dataset/train-augmented.manifest.json")
    expected_val_manifest = Path("/tmp/dataset/val.manifest.json")

    # act
    train_path = config.train_path
    val_path = config.val_path
    train_manifest = config.train_manifest
    val_manifest = config.val_manifest

    # assert
    assert train_path == expected_train_path
    assert val_path == expected_val_path
    assert train_manifest == expected_train_manifest
    assert val_manifest == expected_val_manifest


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
            dataset_folder="/tmp/folder",
            train_file="train.sexpr.gz",
            val_file="val.sexpr.gz",
            vocab_name="",
            bucket_boundaries=[100],
        ),
        model=ModelConfig(vocab_dim=53, hid_dim=128, n_layers=2, n_heads=4, ff_mult=4),
        optimizer=OptimizerConfig(),
        checkpoint=CheckpointConfig(save_dir=Path("/tmp/runs")),
    )
    expected_checkpoint_dir = Path("/tmp/runs/test-run-123/checkpoints")
    expected_metrics_dir = Path("/tmp/runs/test-run-123/metrics")

    # 2. act: access the properties being tested.
    checkpoint_dir = config.checkpoint_dir
    metrics_dir = config.metrics_dir

    # 3. assert: check that the derived paths match expectations.
    assert checkpoint_dir == expected_checkpoint_dir
    assert metrics_dir == expected_metrics_dir
