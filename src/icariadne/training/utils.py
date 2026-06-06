import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

from icariadne.training.config import TrainConfig


def find_latest_checkpoint(checkpoint_dir: Path) -> Path | None:
    """
    finds the path to the latest checkpoint in a directory.
    accelerate saves checkpoints as directories named 'step_N' or 'epoch_N'.
    this function finds the one with the highest N.
    """
    if not checkpoint_dir.exists():
        return None

    max_num = -1
    latest_ckpt = None

    for ckpt_path in checkpoint_dir.iterdir():
        if ckpt_path.is_dir():
            match = re.match(r".*_(\d+)", ckpt_path.name)
            if match:
                num = int(match.group(1))
                if num > max_num:
                    max_num = num
                    latest_ckpt = ckpt_path
    return latest_ckpt


def warmup_and_cosine_decay(warmup_steps: int, decay_steps: int, decay_factor: float) -> Callable[[int], float]:
    """creates a learning rate schedule with warmup and cosine decay."""

    def _get_new_lr(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        elif step < warmup_steps + decay_steps:
            progress = (step - warmup_steps) / decay_steps
            factor = 0.5 * (1 + np.cos(np.pi * progress))
            return float((1 - decay_factor) * factor + decay_factor)
        else:
            return decay_factor

    return _get_new_lr


def smooth_warmup_and_cosine_decay(warmup_steps: int, decay_steps: int, decay_factor: float) -> Callable[[int], float]:
    """creates a C1-continuous lr schedule with sin warmup and cosine decay."""

    def _get_new_lr(step: int) -> float:
        if step < warmup_steps:
            # sine warmup: sin(x) from x=0 to x=pi/2
            progress = step / warmup_steps
            return float(np.sin(0.5 * np.pi * progress))
        elif step < warmup_steps + decay_steps:
            # cosine decay
            progress = (step - warmup_steps) / decay_steps
            factor = 0.5 * (1 + np.cos(np.pi * progress))
            return float((1 - decay_factor) * factor + decay_factor)
        else:
            return decay_factor

    return _get_new_lr


def vibe_check_config_and_path(config: TrainConfig, run_folder_path: Path) -> None:
    """
    ensures the run_name in the config matches the folder it's in,
    and that key hyperparameters parsed from the folder name match the config.
    this is a vibes-based assertion, it's not meant to be foolproof.
    """
    run_folder_name = run_folder_path.name

    # check 1: basic name consistency
    if config.run_name != run_folder_name:
        raise ValueError(
            f"run_name mismatch. folder is '{run_folder_name}' but "
            f"config.run_name is '{config.run_name}'. fix your life."
        )

    # check 2: hyperparam consistency via regex. this is fragile af, be warned.
    # format: {n_layers}x{ff_mult}-{top_k}x{n_experts}-{hid_dim}-...-lr={peak_lr}
    pattern = re.compile(r".*?(\d+)x(\d+)-(\d+)x(\d+)-(\d+)-.*-lr=([0-9.e-]+).*")
    match = pattern.match(run_folder_name)

    if not match:
        # if it doesn't match, we just warn and move on. could be a different naming scheme.
        print(f"⚠️  could not parse hyperparameters from folder name '{run_folder_name}'. skipping detailed check.")
        return

    n_layers, ff_mult, top_k, n_experts, hid_dim, lr_str = match.groups()
    parsed_params = {
        "n_layers": int(n_layers),
        "ff_mult": int(ff_mult),
        "top_k": int(top_k),
        "n_experts": int(n_experts),
        "hid_dim": int(hid_dim),
        "lr": float(lr_str),
    }

    # now we assert. if these fail, something is definitely wrong.
    assert parsed_params["n_layers"] == config.model.n_layers, "n_layers mismatch"
    assert parsed_params["ff_mult"] == config.model.ff_mult, "ff_mult mismatch"
    assert parsed_params["top_k"] == config.model.top_k, "top_k mismatch"
    assert parsed_params["n_experts"] == config.model.n_experts, "n_experts mismatch"
    assert parsed_params["hid_dim"] == config.model.hid_dim, "hid_dim mismatch"
    expected_lr = config.optimizer.muon_lr if config.optimizer.use_muon else config.optimizer.adam_lrs["default"]
    assert parsed_params["lr"] == expected_lr, "lr mismatch"
