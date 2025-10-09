# tests/test_training_engine.py
import pytest
import torch
import torch.nn as nn
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from directmultistep.training.engine import train
from directmultistep.training.logging import CSVLogger

# ---- Toy Components for a Deterministic Test ----


# a dataset that always returns the same sequence
class ToyDataset(Dataset):
    def __init__(self, num_samples: int = 16):
        # target sequence: <sos> 1 2 3 <eos> -> (0, 1, 2, 3, 4)
        self.data = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # collate_fn will handle the dict wrapping
        return self.data


# a simple rnn that should be able to overfit the toy sequence
class ToyModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.rnn = nn.RNN(d_model, d_model, batch_first=True)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids_BL, **kwargs):
        # ignores padding_mask_BL for this simple test
        embedded_BLD = self.embedding(input_ids_BL)
        hidden_BLD, _ = self.rnn(embedded_BLD)
        logits_BLV = self.head(hidden_BLD)
        return logits_BLV


# ---- The Actual Test ----


# this is a heavier test, so we give it a custom marker.
# it's not a 'unit' test, and not a 'regression' test in the golden-tensor sense.
# it's an integration test of the core training logic.
@pytest.mark.integration
def test_train_engine_reduces_loss_and_creates_artifacts(tmp_path):
    """
    verifies that the train engine correctly reduces loss on a toy problem,
    logs metrics, and saves a checkpoint. this is a functional test of the
    entire training loop.
    """
    # 1. Arrange
    # create a temporary directory for logs and checkpoints
    run_dir = tmp_path / "runs" / "test_run"
    metrics_dir = run_dir / "metrics"
    ckpt_dir = run_dir / "checkpoints"
    metrics_dir.mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    # config for a short training run
    # note: we aren't using the full TrainConfig here to keep the test focused
    # on the engine, not the config parsing.
    class MockConfig:
        max_epochs = 1
        log_every_n_steps = 1
        optimizer = type("Opt", (), {"grad_clip": 1.0})()
        checkpoint = type(
            "Ckpt",
            (),
            {
                "save_every_n_steps": 2,
                "save_every_n_epochs": None,
            },
        )()
        checkpoint_dir = ckpt_dir

    config = MockConfig()
    pad_token_id = -1  # not used in this toy problem
    vocab_size = 5
    d_model = 8
    batch_size = 4

    # deterministic setup
    torch.manual_seed(42)
    accelerator = Accelerator(cpu=True)
    model = ToyModel(vocab_size, d_model)
    optimizer = AdamW(model.parameters(), lr=1e-2)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)  # constant LR
    logger = CSVLogger(log_dir=metrics_dir)

    # toy data loader that yields the same batch over and over
    dataset = ToyDataset(num_samples=batch_size * 10)  # 10 steps

    # we need a simple collate that just stacks tensors
    def collate_fn(batch):
        return {"input_ids": torch.stack(batch), "attention_mask": torch.ones_like(torch.stack(batch))}

    train_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
    val_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)

    # prepare everything
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, val_loader
    )

    # 2. Act
    # run the training engine. we need to capture the logs.
    # we can't easily get the loss values out, so we'll read them from the csv logger.
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_token_id=pad_token_id,
        logger=logger,
    )

    # 3. Assert
    # assert 1: the loss was reduced
    import csv

    log_file = metrics_dir / "iter_0.csv"
    assert log_file.exists(), "log file was not created"

    train_losses = []
    with open(log_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # use .get() to safely handle rows that might not have this key
            # (e.g., the validation log line)
            loss_val = row.get("train_loss")
            if loss_val:
                train_losses.append(float(loss_val))

    assert len(train_losses) > 5, "not enough log steps to compare loss"
    initial_loss = train_losses[0]
    final_loss = train_losses[-1]
    assert final_loss < initial_loss * 0.9, f"loss did not decrease significantly: {initial_loss=} -> {final_loss=}"

    # assert 2: a checkpoint was saved
    # we ran for 3 steps, save_every_n_steps=2, so a step_2 checkpoint should exist
    checkpoint_path = ckpt_dir / "step_2"
    assert checkpoint_path.exists()
    assert checkpoint_path.is_dir()
