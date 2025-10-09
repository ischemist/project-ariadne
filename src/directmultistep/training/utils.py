from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np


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
            name = ckpt_path.name
            if name.startswith("step_") or name.startswith("epoch_"):
                try:
                    num = int(name.split("_")[1])
                    if num > max_num:
                        max_num = num
                        latest_ckpt = ckpt_path
                except (ValueError, IndexError):
                    continue  # ignore malformed directory names
    return latest_ckpt


def warmup_and_cosine_decay(warmup_steps: int, decay_steps: int, decay_factor: float) -> Callable[[int], float]:
    """creates a learning rate schedule with warmup and cosine decay."""

    def _get_new_lr(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        elif step < warmup_steps + decay_steps:
            progress = (step - warmup_steps) / decay_steps
            factor = 0.5 * (1 + np.cos(np.pi * progress))
            return cast(float, (1 - decay_factor) * factor + decay_factor)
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
