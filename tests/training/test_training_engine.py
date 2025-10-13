# <tests/training/test_training_engine.py>
import csv
import math
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from directmultistep.data.dataset import BucketSampler, collate_synthesis_routes
from directmultistep.model.config import ModelConfig
from directmultistep.training.config import (
    CheckpointConfig,
    DataConfig,
    LRFinderConfig,
    OptimizerConfig,
    TrainConfig,
)
from directmultistep.training.engine import TrainingStateTracker, find_lr, train
from directmultistep.training.logging import CSVLogger

# mark all tests in this file as 'integration'
pytestmark = pytest.mark.integration


# ---- test components ----


class RepeatingPatternToyDataset(Dataset[dict[str, torch.Tensor]]):
    """
    a dataset that returns sequences of a repeating, learnable pattern.
    this is a deterministic dataset with variable lengths, perfect for testing
    if the training loop can actually learn something.
    """

    def __init__(self, num_samples: int = 128, max_len: int = 15, vocab_size: int = 10):
        self.num_samples = num_samples
        self.sequences: list[dict[str, torch.Tensor]] = []
        pattern = torch.tensor([5, 6, 7], dtype=torch.long)
        assert vocab_size > pattern.max()

        for i in range(num_samples):
            seq_len = (i % max_len) + 1
            full_pattern = pattern.repeat((seq_len + len(pattern) - 1) // len(pattern))
            self.sequences.append({"input_ids": full_pattern[:seq_len]})

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.sequences[idx]


class ToyModel(nn.Module):
    """a tiny model that can learn the toy sequence."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids_BL, **kwargs):
        return self.head(self.embedding(input_ids_BL))


# ---- fixtures ----


@pytest.fixture
def toy_config(tmp_path) -> TrainConfig:
    """provides a fully-formed, real TrainConfig object for a test run."""
    run_dir = tmp_path / "runs"
    return TrainConfig(
        run_name="test_run",
        log_every_n_steps=1,
        max_epochs=100,  # set high, we control execution with max_steps
        data=DataConfig(
            dataset_folder=".",
            train_file="",
            val_files={"val": ""},
            vocab_name="",
            batch_size=4,
            bucket_boundaries=[5, 10, 15],  # boundaries for toy dataset
        ),
        model=ModelConfig(vocab_dim=100, hid_dim=8, n_layers=1, n_heads=1, ff_mult=2),
        optimizer=OptimizerConfig(grad_clip=1.0, lr=1e-2),
        checkpoint=CheckpointConfig(save_dir=run_dir, save_every_n_steps=None),
    )


@pytest.fixture
def toy_training_components(toy_config):
    """provides a dict of all objects needed for a training run."""
    torch.manual_seed(42)

    # data
    pad_token_id = 99  # arbitrary pad token outside of vocab
    dataset = RepeatingPatternToyDataset(vocab_size=toy_config.model.vocab_dim, max_len=15)

    # create samplers and dataloaders that mirror the real training setup
    lengths = [len(seq["input_ids"]) for seq in dataset]
    train_sampler = BucketSampler(lengths, toy_config.data.bucket_boundaries, toy_config.data.batch_size)
    val_sampler = BucketSampler(lengths, toy_config.data.bucket_boundaries, toy_config.data.batch_size)
    collate_fn = partial(collate_synthesis_routes, pad_token_id=pad_token_id)

    train_loader = DataLoader(dataset, batch_sampler=train_sampler, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(dataset, batch_sampler=val_sampler, collate_fn=collate_fn, num_workers=0)

    # model and training objects
    model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)
    optimizer = AdamW(model.parameters(), lr=toy_config.optimizer.lr)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)  # constant lr
    logger = CSVLogger(log_dir=toy_config.metrics_dir)
    training_state = TrainingStateTracker()

    return {
        "config": toy_config,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "logger": logger,
        "training_state": training_state,
        "pad_token_id": pad_token_id,
    }


def test_train_engine_runs_and_reduces_loss(toy_training_components):
    """verifies the core loop runs and loss decreases on a toy problem."""
    # 1. arrange
    # setup is handled by the fixture
    accelerator = Accelerator(cpu=True)

    # unpack and prepare components
    components = toy_training_components
    config = components["config"]
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        components["val_loader"],
    )

    # 2. act
    # with a learnable task, we should see a clear trend in fewer steps.
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_token_id=components["pad_token_id"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=20,  # reduced from the flaky 30
    )

    # 3. assert
    log_file = config.metrics_dir / "iter_0.csv"
    assert log_file.exists()

    with open(log_file) as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader if row.get("train_loss")]

    assert len(rows) > 15
    initial_loss = float(rows[0]["train_loss"])
    final_loss = float(rows[-1]["train_loss"])

    # now that the task is learnable, we can use a stronger assertion.
    # the loss should drop significantly.
    assert final_loss < initial_loss * 0.6, (
        f"loss did not decrease substantially: initial={initial_loss}, final={final_loss}"
    )


def test_train_engine_saves_checkpoints_on_schedule(toy_training_components):
    """verifies checkpoints are saved at the correct step interval."""
    # 1. arrange
    accelerator = Accelerator(cpu=True)
    components = toy_training_components
    config = components["config"]

    # set specific checkpointing rules for this test
    config.checkpoint.save_every_n_steps = 3

    # prepare components
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        components["val_loader"],
    )

    # 2. act
    # run for 5 steps. a checkpoint should be saved at step 3.
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_token_id=components["pad_token_id"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=5,
    )

    # 3. assert
    checkpoint_dir = config.checkpoint_dir
    assert (checkpoint_dir / "step_3").exists(), "checkpoint at step 3 was not created"
    assert not (checkpoint_dir / "step_5").exists(), "checkpoint at step 5 should not exist"


def test_train_engine_resumes_from_checkpoint(toy_training_components):
    """verifies that resuming training continues from the correct global step."""
    # ---- phase 1: run and stop, creating a checkpoint ----

    # 1. arrange (phase 1)
    accelerator = Accelerator(cpu=True)
    components = toy_training_components
    config = components["config"]
    config.checkpoint.save_every_n_steps = 5  # save at step 5
    accelerator.register_for_checkpointing(components["training_state"])
    # prepare components
    model, opt, sched, tl, vl = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        components["val_loader"],
    )

    # 2. act (phase 1)
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        val_loader=vl,
        pad_token_id=components["pad_token_id"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=5,
    )

    # 3. assert (phase 1)
    checkpoint_path = config.checkpoint_dir / "step_5"
    assert checkpoint_path.exists(), "checkpoint from first run was not created"

    # ---- phase 2: resume from the checkpoint ----

    # 1. arrange (phase 2)
    # create a fresh accelerator and state tracker for the new run
    resume_accelerator = Accelerator(cpu=True)
    resumed_training_state = TrainingStateTracker()
    resume_logger = CSVLogger(log_dir=config.metrics_dir)

    # manually load the state to simulate what runner.py does.
    # this isolates the test to the engine's resume logic.
    resume_accelerator.register_for_checkpointing(resumed_training_state)
    resume_accelerator.load_state(str(checkpoint_path))

    assert resumed_training_state.global_step == 5, "state did not load correctly"

    # prepare components again for the new run
    model, opt, sched, tl, vl = resume_accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        components["val_loader"],
    )

    # 2. act (phase 2)
    # the engine should start at step 5 and run until step 10
    train(
        config=config,
        accelerator=resume_accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        val_loader=vl,
        pad_token_id=components["pad_token_id"],
        logger=resume_logger,
        training_state=resumed_training_state,
        max_steps=10,
    )

    # 3. assert (phase 2)
    assert resumed_training_state.global_step == 10, "training did not run for the correct number of additional steps"

    # check that the new logger created a new file and logged the correct steps
    log_file = config.metrics_dir / "iter_1.csv"
    assert log_file.exists(), "second log file was not created"

    with open(log_file) as f:
        reader = csv.DictReader(f)
        steps = [int(row["step"]) for row in reader if row.get("step")]

    # the training loop logs at step `i`, then increments step to `i+1`.
    # so it resumes at step 5, logs, increments to 6... logs at step 9, increments to 10.
    assert steps == [5, 6, 7, 8, 9]


def test_train_engine_runs_evaluation_and_epoch_checkpointing(toy_training_components):
    """
    verifies that the end-of-epoch logic (evaluation and checkpointing) is triggered.
    this specifically covers the `evaluate` function and the epoch-based saving branch.
    """
    # 1. arrange
    accelerator = Accelerator(cpu=True)
    components = toy_training_components
    config = components["config"]

    # configure for end-of-epoch actions, disabling step-based actions
    config.max_epochs = 1
    config.checkpoint.save_every_n_steps = None
    config.checkpoint.save_every_n_epochs = 1
    accelerator.register_for_checkpointing(components["training_state"])

    # prepare components
    model, opt, sched, tl, vl = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        components["val_loader"],
    )

    # determine the exact number of steps for one epoch
    steps_per_epoch = len(components["train_loader"])
    assert steps_per_epoch > 0  # sanity check

    # 2. act
    # run the training engine for exactly one epoch
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        val_loader=vl,
        pad_token_id=components["pad_token_id"],
        logger=components["logger"],
        training_state=components["training_state"],
    )

    # 3. assert
    # assert 1: an epoch-based checkpoint was saved
    epoch_ckpt_path = config.checkpoint_dir / "epoch_1"
    assert epoch_ckpt_path.exists(), "checkpoint at end of epoch 1 was not created"
    assert epoch_ckpt_path.is_dir()

    # assert 2: the evaluation function ran and logged its result
    log_file = config.metrics_dir / "iter_0.csv"
    assert log_file.exists()

    with open(log_file) as f:
        reader = csv.DictReader(f)
        # the validation log is the very last entry for the epoch
        *_, last_log = reader

    assert "val_loss" in last_log, "val_loss was not logged"
    assert last_log["val_loss"] is not None and last_log["val_loss"] != ""
    val_loss = float(last_log["val_loss"])
    assert isinstance(val_loss, float), "logged val_loss could not be cast to float"


@pytest.mark.contract
def test_find_lr_runs_and_logs_exponentially(toy_training_components):
    """verifies the find_lr function runs, logs to a csv, and uses an exponential scheduler."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    config.lr_finder = LRFinderConfig(start_lr=1e-5, end_lr=1e-2, num_steps=10)

    accelerator = Accelerator(cpu=True)
    model, train_loader = accelerator.prepare(components["model"], components["train_loader"])

    # 2. act
    find_lr(
        config=config,
        accelerator=accelerator,
        model=model,
        train_loader=train_loader,
        pad_token_id=components["pad_token_id"],
    )

    # 3. assert
    log_file = config.metrics_dir / "lr_finder_results.csv"
    assert log_file.exists(), "lr finder did not create its log file"

    with open(log_file) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == config.lr_finder.num_steps
    assert set(rows[0].keys()) == {"step", "lr", "smoothed_loss"}

    lrs = [float(row["lr"]) for row in rows]

    # fix: the logged lr at step `i` is the rate for optimizer step `i+1`.
    # so the series of logged rates starts after one step and ends at the target end_lr.
    gamma = (config.lr_finder.end_lr / config.lr_finder.start_lr) ** (1 / config.lr_finder.num_steps)

    # the first logged lr (at step 0 in the loop) is for the *next* optimizer step
    assert lrs[0] == pytest.approx(config.lr_finder.start_lr * gamma)

    # the final logged lr (at step num_steps-1) is start_lr * gamma**num_steps
    assert lrs[-1] == pytest.approx(config.lr_finder.end_lr, rel=1e-5)

    assert all(lrs[i] < lrs[i + 1] for i in range(len(lrs) - 1)), "lr did not increase monotonically"


@pytest.mark.contract
def test_find_lr_stops_when_loss_explodes(toy_training_components):
    """verifies the find_lr function terminates early if the loss becomes nan."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    # use a large number of steps so the test would time out if not for the early exit
    config.lr_finder = LRFinderConfig(start_lr=1e-5, end_lr=1.0, num_steps=50)

    accelerator = Accelerator(cpu=True)
    model, train_loader = accelerator.prepare(components["model"], components["train_loader"])

    # patch the training step to return NaN after a few iterations
    original_train_step = "directmultistep.training.engine.train_step"
    with patch(original_train_step) as mock_train_step:
        # fix: the mocked tensors need requires_grad=True to be used in backward()
        mock_train_step.side_effect = [
            torch.tensor(10.0, requires_grad=True),
            torch.tensor(9.0, requires_grad=True),
            torch.tensor(8.0, requires_grad=True),
            torch.tensor(float("nan"), requires_grad=True),
        ]

        # 2. act
        find_lr(
            config=config,
            accelerator=accelerator,
            model=model,
            train_loader=train_loader,
            pad_token_id=components["pad_token_id"],
        )

    # 3. assert
    log_file = config.metrics_dir / "lr_finder_results.csv"
    assert log_file.exists()

    with open(log_file) as f:
        rows = list(csv.DictReader(f))

    # it should run for 4 steps (0, 1, 2, 3), log the nan loss for step 3, then break
    assert len(rows) == 4, "did not terminate early when loss exploded"
    assert mock_train_step.call_count == 4

    # check that the last logged loss is indeed not a number
    last_loss = float(rows[-1]["smoothed_loss"])
    assert math.isnan(last_loss), "the exploding (nan) loss was not logged correctly"
