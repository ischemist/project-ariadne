from pathlib import Path

import numpy as np
import pytest

from directmultistep.training.config import TrainConfig
from directmultistep.training.utils import (
    find_latest_checkpoint,
    smooth_warmup_and_cosine_decay,
    vibe_check_config_and_path,
    warmup_and_cosine_decay,
)

# === find_latest_checkpoint tests ===


@pytest.mark.unit
def test_find_latest_checkpoint_returns_none_for_nonexistent_dir():
    # 1. arrange
    nonexistent_dir = Path("/this/Path/is/a/figment/of/your/imagination")

    # 2. act
    result = find_latest_checkpoint(nonexistent_dir)

    # 3. assert
    assert result is None


@pytest.mark.unit
def test_find_latest_checkpoint_returns_none_for_empty_dir(tmp_path: Path):
    # 1. arrange: tmp_path is an empty directory provided by the fixture.

    # 2. act
    result = find_latest_checkpoint(tmp_path)

    # 3. assert
    assert result is None


@pytest.mark.unit
def test_find_latest_checkpoint_finds_highest_step_number(tmp_path: Path):
    # 1. arrange
    (tmp_path / "step_10").mkdir()
    (tmp_path / "step_100").mkdir()
    (tmp_path / "step_20").mkdir()
    expected = tmp_path / "step_100"

    # 2. act
    result = find_latest_checkpoint(tmp_path)

    # 3. assert
    assert result == expected


@pytest.mark.unit
def test_find_latest_checkpoint_finds_highest_epoch_number(tmp_path: Path):
    # 1. arrange
    (tmp_path / "epoch_1").mkdir()
    (tmp_path / "epoch_5").mkdir()
    (tmp_path / "epoch_2").mkdir()
    expected = tmp_path / "epoch_5"

    # 2. act
    result = find_latest_checkpoint(tmp_path)

    # 3. assert
    assert result == expected


@pytest.mark.unit
def test_find_latest_checkpoint_handles_mixed_step_and_epoch(tmp_path: Path):
    # 1. arrange
    (tmp_path / "step_500").mkdir()
    (tmp_path / "epoch_3").mkdir()
    (tmp_path / "step_499").mkdir()
    expected = tmp_path / "step_500"

    # 2. act
    result = find_latest_checkpoint(tmp_path)

    # 3. assert
    assert result == expected


@pytest.mark.unit
def test_find_latest_checkpoint_ignores_files_and_malformed_dirs(tmp_path: Path):
    # 1. arrange
    (tmp_path / "step_10").mkdir()
    (tmp_path / "step_20.txt").touch()  # is a file
    (tmp_path / "not_a_checkpoint").mkdir()
    (tmp_path / "step_nan").mkdir()
    (tmp_path / "epoch_").mkdir()
    expected = tmp_path / "step_10"

    # 2. act
    result = find_latest_checkpoint(tmp_path)

    # 3. assert
    assert result == expected


# === lr scheduler tests ===

warmup_steps = 100
decay_steps = 200
decay_factor = 0.1
total_steps = warmup_steps + decay_steps


@pytest.mark.unit
def test_warmup_and_cosine_decay_linear_warmup_phase():
    # 1. arrange
    scheduler = warmup_and_cosine_decay(warmup_steps, decay_steps, decay_factor)

    # 2. act & 3. assert
    assert scheduler(0) == pytest.approx(0.0)
    assert scheduler(warmup_steps // 2) == pytest.approx(0.5)
    assert scheduler(warmup_steps) == pytest.approx(1.0)


@pytest.mark.unit
def test_smooth_warmup_and_cosine_decay_sine_warmup_phase():
    # 1. arrange
    scheduler = smooth_warmup_and_cosine_decay(warmup_steps, decay_steps, decay_factor)

    # 2. act & 3. assert
    assert scheduler(0) == pytest.approx(0.0)
    # sin(0.5 * pi * progress) where progress = 0.5
    assert scheduler(warmup_steps // 2) == pytest.approx(np.sin(np.pi / 4))
    assert scheduler(warmup_steps) == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.parametrize("scheduler_fn", [warmup_and_cosine_decay, smooth_warmup_and_cosine_decay])
def test_scheduler_cosine_decay_phase(scheduler_fn):
    # 1. arrange
    scheduler = scheduler_fn(warmup_steps, decay_steps, decay_factor)

    # 2. act
    lr_start = scheduler(warmup_steps)
    lr_mid = scheduler(warmup_steps + decay_steps / 2)
    lr_end = scheduler(total_steps)

    # 3. assert
    expected_mid = (1 - decay_factor) * 0.5 + decay_factor
    assert lr_start == pytest.approx(1.0)
    assert lr_mid == pytest.approx(expected_mid)
    assert lr_end == pytest.approx(decay_factor)


@pytest.mark.unit
@pytest.mark.parametrize("scheduler_fn", [warmup_and_cosine_decay, smooth_warmup_and_cosine_decay])
def test_scheduler_final_phase_is_flat(scheduler_fn):
    # 1. arrange
    scheduler = scheduler_fn(warmup_steps, decay_steps, decay_factor)

    # 2. act
    lr1 = scheduler(total_steps + 1)
    lr2 = scheduler(total_steps + 1000)

    # 3. assert
    assert lr1 == pytest.approx(decay_factor)
    assert lr2 == pytest.approx(decay_factor)


# a minimal, valid config object fixture
@pytest.fixture
def base_config() -> TrainConfig:
    # pydantic requires all fields, so we need to mock a lot.
    # this is annoying but it's the price of static types.
    mock_config_dict = {
        "run_name": "placeholder",
        "data": {
            "logbook_dir": "a",
            "dataset_dir": "b",
            "train_file": "c",
            "val_files": {},
            "vocab_name": "d",
            "bucket_boundaries": [],
        },
        "checkpoint": {"save_dir": "e"},
        "model": {
            "vocab_dim": 56,
            "hid_dim": 256,
            "n_layers": 96,
            "n_heads": 8,
            "ff_mult": 3,
            "n_experts": 0,
            "top_k": 0,
        },
        "optimizer": {"muon_lr": 1e-3, "adam_lrs": {"default": 1e-4}},
    }
    return TrainConfig.model_validate(mock_config_dict)


@pytest.mark.unit
def test_vibe_check_passes_on_consistent_name_and_params(base_config):
    # 1. Arrange
    run_name = "r2-96x3-0x0-256-TLSe-muon-lr=1e-3"

    # create a new config object with the desired parameters instead of mutating a frozen one
    updated_model_config = base_config.model.model_copy(
        update={"n_layers": 96, "ff_mult": 3, "top_k": 0, "n_experts": 0, "hid_dim": 256}
    )
    updated_optimizer_config = base_config.optimizer.model_copy(update={"muon_lr": 1e-3})
    config = base_config.model_copy(
        update={"run_name": run_name, "model": updated_model_config, "optimizer": updated_optimizer_config}
    )
    run_folder = Path(f"/fake/path/{run_name}")

    # 2. Act & 3. Assert (should not raise)
    vibe_check_config_and_path(config, run_folder)


@pytest.mark.unit
def test_vibe_check_raises_value_error_on_name_mismatch(base_config):
    # 1. Arrange
    config = base_config.model_copy(update={"run_name": "i-am-the-config"})
    run_folder = Path("/fake/path/i-am-the-folder")

    # 2. Act & 3. Assert
    with pytest.raises(ValueError, match="run_name mismatch"):
        vibe_check_config_and_path(config, run_folder)


@pytest.mark.unit
def test_vibe_check_skips_param_check_on_unmatched_name(base_config, capfd):
    # 1. Arrange
    run_name = "some-other-naming-convention-that-does-not-match"
    config = base_config.model_copy(update={"run_name": run_name})
    run_folder = Path(f"/fake/path/{run_name}")

    # 2. Act (should not raise)
    vibe_check_config_and_path(config, run_folder)

    # 3. Assert a warning was printed
    out, _ = capfd.readouterr()
    assert "⚠️  could not parse hyperparameters from folder name" in out


@pytest.mark.unit
@pytest.mark.parametrize(
    "param_path, bad_value, expected_msg",
    [
        (("model", "n_layers"), 12, "n_layers mismatch"),
        (("model", "ff_mult"), 4, "ff_mult mismatch"),
        (("model", "top_k"), 1, "top_k mismatch"),
        (("model", "n_experts"), 2, "n_experts mismatch"),
        (("model", "hid_dim"), 512, "hid_dim mismatch"),
        (("optimizer", "muon_lr"), 1e-4, "muon_lr mismatch"),
    ],
)
def test_vibe_check_raises_assertion_error_on_param_mismatch(base_config, param_path, bad_value, expected_msg):
    # 1. Arrange
    run_name = "r2-96x3-0x0-256-TLSe-muon-lr=1e-3"

    # start with a fully correct config
    config = base_config.model_copy(
        update={
            "run_name": run_name,
            "model": base_config.model.model_copy(
                update={"n_layers": 96, "ff_mult": 3, "top_k": 0, "n_experts": 0, "hid_dim": 256}
            ),
            "optimizer": base_config.optimizer.model_copy(update={"muon_lr": 1e-3}),
        }
    )

    # now, introduce the specific mismatch for this test case
    outer_key, inner_key = param_path
    if outer_key == "model":
        mismatched_model = config.model.model_copy(update={inner_key: bad_value})
        final_config = config.model_copy(update={"model": mismatched_model})
    else:  # optimizer
        mismatched_optimizer = config.optimizer.model_copy(update={inner_key: bad_value})
        final_config = config.model_copy(update={"optimizer": mismatched_optimizer})

    run_folder = Path(f"/fake/path/{run_name}")

    # 2. Act & 3. Assert
    with pytest.raises(AssertionError, match=expected_msg):
        vibe_check_config_and_path(final_config, run_folder)
