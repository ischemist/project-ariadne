# tests/test_training_engine.py
import csv

import pytest
import torch
import torch.nn as nn
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from directmultistep.model.config import ModelConfig
from directmultistep.training.config import (
    CheckpointConfig,
    DataConfig,
    OptimizerConfig,
    TrainConfig,
)
from directmultistep.training.engine import TrainingStateTracker, train
from directmultistep.training.logging import CSVLogger

# mark all tests in this file as 'integration'
pytestmark = pytest.mark.integration


# ---- test components ----


class ToyDataset(Dataset):
    """a dataset that always returns the same sequence."""

    def __init__(self, num_samples: int = 128, seq_len: int = 5):
        self.data = torch.arange(seq_len, dtype=torch.long)
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data


class ToyModel(nn.Module):
    """a tiny model that can learn the toy sequence."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids_BL, **kwargs):
        return self.head(self.embedding(input_ids_BL))


def toy_collate_fn(batch):
    """simple collate for the toy dataset."""
    stacked = torch.stack(batch)
    return {"input_ids": stacked, "attention_mask": torch.ones_like(stacked)}


# ---- fixtures ----


@pytest.fixture
def toy_config(tmp_path) -> TrainConfig:
    """provides a fully-formed, real TrainConfig object for a test run."""
    run_dir = tmp_path / "runs"
    return TrainConfig(
        run_name="test_run",
        log_every_n_steps=1,
        max_epochs=100,  # set high, we control execution with max_steps
        data=DataConfig(dataset_folder=".", train_file="", val_file="", vocab_name=""),
        model=ModelConfig(vocab_dim=10, hid_dim=8, n_layers=1, n_heads=1, ff_mult=2),
        optimizer=OptimizerConfig(grad_clip=1.0, lr=1e-2),
        checkpoint=CheckpointConfig(save_dir=run_dir, save_every_n_steps=None),
    )


@pytest.fixture
def toy_training_components(toy_config):
    """provides a dict of all objects needed for a training run."""
    torch.manual_seed(42)

    # data
    dataset = ToyDataset()
    train_loader = DataLoader(dataset, batch_size=4, collate_fn=toy_collate_fn)
    val_loader = DataLoader(dataset, batch_size=4, collate_fn=toy_collate_fn)

    # model and training objects
    model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)
    optimizer = AdamW(model.parameters(), lr=toy_config.optimizer.lr)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)  # constant lr
    logger = CSVLogger(log_dir=toy_config.metrics_dir)
    training_state = TrainingStateTracker()
    pad_token_id = -1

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
    # run for just a few steps to see an effect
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
        max_steps=10,
    )

    # 3. assert
    log_file = config.metrics_dir / "iter_0.csv"
    assert log_file.exists()

    with open(log_file) as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader if row.get("train_loss")]

    assert len(rows) > 5
    initial_loss = float(rows[0]["train_loss"])
    final_loss = float(rows[-1]["train_loss"])
    assert final_loss < initial_loss * 0.9, "loss did not decrease"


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
