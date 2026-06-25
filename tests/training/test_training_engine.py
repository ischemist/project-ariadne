import csv
import math
from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from icariadne.data.dataset import BucketSampler, collate_synthesis_routes
from icariadne.data.tokenizer import PromptAwareTokenizer
from icariadne.exceptions import ConfigurationError
from icariadne.model.config import ModelConfig
from icariadne.training.config import (
    CheckpointConfig,
    DataConfig,
    LRFinderConfig,
    OptimizerConfig,
    TrainConfig,
)
from icariadne.training.engine import (
    TrainingStateTracker,
    _compute_moe_aux_loss,
    build_direct_spec_field_labels,
    build_prompt_ce_labels,
    build_route_prefix_ce_labels,
    compute_numeric_spec_field_aux_loss,
    find_lr,
    train,
)
from icariadne.training.logging import CSVLogger
from icariadne.training.optimizer import Muon
from icariadne.training.runner import launch_training, partition_parameters

# mark all tests in this file as 'integration'
pytestmark = pytest.mark.integration


# ---- test components ----


class MockPromptTokenizer(PromptAwareTokenizer):
    """a mock tokenizer for testing that can find a hardcoded prompt boundary."""

    def __init__(self, prompt_len: int = 3):
        super().__init__()
        self.prompt_len = prompt_len

    def tokenize(self, route_str: str) -> list[str]:
        return []

    def detokenize(self, tokens: list[str]) -> str:
        return ""

    def find_prompt_end_index(self, token_ids: list[int]) -> int:
        # for this toy setup, the prompt is always the first `prompt_len` tokens.
        # the function should return the length of the prompt.
        return self.prompt_len


class RepeatingPatternToyDataset(Dataset[dict[str, torch.Tensor]]):
    """a dataset that returns sequences of a repeating, learnable pattern."""

    def __init__(self, num_samples: int = 128, max_len: int = 15, vocab_size: int = 10, prompt_len: int = 3):
        self.num_samples = num_samples
        self.sequences: list[dict[str, torch.Tensor]] = []
        pattern = torch.tensor([5, 6, 7], dtype=torch.long)
        prompt = torch.arange(prompt_len, dtype=torch.long) + 1  # e.g., [1, 2, 3]
        assert vocab_size > pattern.max()
        assert vocab_size > prompt.max()

        for i in range(num_samples):
            seq_len = (i % max_len) + 1
            full_pattern = pattern.repeat((seq_len + len(pattern) - 1) // len(pattern))
            self.sequences.append({"input_ids": torch.cat([prompt, full_pattern[:seq_len]])})

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.sequences[index]


class StaticBatchDataset(Dataset[dict[str, torch.Tensor | int]]):
    """a tiny dataset that just replays prebuilt batch dictionaries."""

    def __init__(self, batches: list[dict[str, torch.Tensor | int]]):
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        return self.batches[index]


class ToyModel(nn.Module):
    """a tiny model with a 2d 'hidden' layer for muon to optimize."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.tok_embedding = nn.Embedding(vocab_size, d_model)
        # this is the layer muon will target
        self.mlp = nn.Linear(d_model, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids_BL, **kwargs):
        x = self.tok_embedding(input_ids_BL)
        x = self.mlp(x)
        logits = self.lm_head(x)
        return logits, None, [], None


def test_build_direct_spec_field_labels_targets_direct_depth_value_only():
    input_ids = torch.tensor(
        [
            [0, 3, 23, 3, 20, 3, 13, 3, 12, 41, 4, 4, 3, 17, 32, 4, 4, 1],
            [0, 3, 23, 3, 20, 3, 13, 3, 12, 41, 4, 4, 3, 17, 32, 4, 3, 16],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    prompt_lengths = torch.tensor([18, 12], dtype=torch.long)

    labels = build_direct_spec_field_labels(
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        field_token_ids={17},
        right_paren_token_id=4,
        direct_prompts_only=True,
    )

    expected = torch.full_like(input_ids[:, 1:], -100)
    expected[0, 13] = 32
    assert labels.tolist() == expected.tolist()


def test_build_direct_spec_field_labels_targets_multidigit_steps_value():
    input_ids = torch.tensor([[0, 3, 23, 3, 20, 3, 13, 3, 12, 41, 4, 4, 3, 18, 29, 28, 4, 4, 1]])
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    prompt_lengths = torch.tensor([19], dtype=torch.long)

    labels = build_direct_spec_field_labels(
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        field_token_ids={18},
        right_paren_token_id=4,
        direct_prompts_only=True,
    )

    expected = torch.full_like(input_ids[:, 1:], -100)
    expected[0, 13] = 29
    expected[0, 14] = 28
    assert labels.tolist() == expected.tolist()


def test_build_prompt_ce_labels_targets_masked_prompt_without_route_delimiter():
    input_ids = torch.tensor(
        [
            [0, 3, 23, 3, 20, 3, 13, 3, 12, 41, 4, 4, 3, 16, 9, 1],
            [0, 3, 23, 3, 20, 3, 13, 3, 12, 41, 4, 4, 1, 2, 2, 2],
        ],
        dtype=torch.long,
    )
    attention_mask = input_ids != 2
    prompt_lengths = torch.tensor([12, 13], dtype=torch.long)

    labels = build_prompt_ce_labels(
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        pad_token_id=2,
        include_direct_prompts=False,
        include_route_delimiter=False,
    )

    expected = torch.full_like(input_ids[:, 1:], -100)
    expected[0, :11] = input_ids[0, 1:12]
    assert labels.tolist() == expected.tolist()


def test_build_route_prefix_ce_labels_targets_first_route_tokens_only():
    input_ids = torch.tensor([[0, 3, 23, 3, 20, 3, 13, 3, 12, 41, 4, 4, 3, 16, 9, 1]])
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    prompt_lengths = torch.tensor([12], dtype=torch.long)

    labels = build_route_prefix_ce_labels(
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        pad_token_id=2,
        n_tokens=2,
    )

    expected = torch.full_like(input_ids[:, 1:], -100)
    expected[0, 12] = 16
    expected[0, 13] = 9
    assert labels.tolist() == expected.tolist()


def test_compute_numeric_spec_field_aux_loss_uses_single_digit_candidates():
    input_ids = torch.tensor([[0, 3, 23, 3, 20, 3, 17, 32, 4, 4, 1]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    prompt_lengths = torch.tensor([11], dtype=torch.long)
    logits = torch.zeros((1, input_ids.size(1) - 1, 40), dtype=torch.float)
    logits[0, 6, 32] = 8.0

    loss, examples = compute_numeric_spec_field_aux_loss(
        logits_BLV=logits,
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        field_token_ids={"route_depth": 17},
        digit_token_ids={1: 29, 2: 30, 3: 31, 4: 32, 5: 33},
        right_paren_token_id=4,
        fields=["route_depth"],
        values_by_field={"route_depth": [1, 2, 3, 4, 5]},
        direct_prompts_only=True,
        categorical_ce_weight=1.0,
        soft_ordinal_ce_weight=0.5,
        soft_ordinal_tau=1.0,
        expected_value_mse_weight=0.5,
        cumulative_bce_weight=0.5,
        pairwise_margin_weight=0.1,
        pairwise_margin=0.25,
    )

    assert examples == 1
    assert torch.isfinite(loss)
    assert loss.item() > 0


# ---- fixtures ----


@pytest.fixture
def toy_config(tmp_path) -> TrainConfig:
    """provides a fully-formed TrainConfig for a step-based test run."""
    run_dir = tmp_path / "runs"
    return TrainConfig(
        run_name="test_run",
        log_every_n_tokens=1,
        total_tokens_to_train=10000,  # default budget, can be ignored by tests
        gradient_accumulation_steps=1,
        val_every_n_tokens=100_000,
        data=DataConfig(
            logbook_dir=tmp_path / "logbook",
            dataset_dir=tmp_path / "dataset",
            train_file="dummy_train.bin",  # FIX: provide a non-empty filename
            val_files={"val_set_1": "dummy_val.bin"},  # FIX: provide a non-empty filename
            vocab_name="",
            batch_size=4,
            num_workers=0,  # good practice for tests
            bucket_boundaries=[5, 10, 15],
        ),
        model=ModelConfig(vocab_dim=100, hid_dim=8, n_layers=1, n_heads=1, ff_mult=2),
        optimizer=OptimizerConfig(
            adam_lrs={"default": 1e-2, "embed": 1e-2, "head": 1e-2},
            muon_lr=0.1,  # higher lr for toy problem
            warmup_tokens=500,
            decay_tokens=8000,
            weight_decay=0.0,
            grad_clip=1.0,
            aux_loss_weight=0.0,
        ),
        checkpoint=CheckpointConfig(save_dir=run_dir, save_every_n_tokens=None),
    )


@pytest.fixture
def toy_training_components(toy_config):
    """provides components for a training run using the MuonV2 optimizer."""
    torch.manual_seed(42)
    pad_token_id = 99
    structural_token_ids = {88, 89}
    mock_tokenizer = MockPromptTokenizer(prompt_len=3)
    dataset = RepeatingPatternToyDataset(
        vocab_size=toy_config.model.vocab_dim, max_len=15, prompt_len=mock_tokenizer.prompt_len
    )

    lengths = [len(seq["input_ids"]) for seq in dataset]
    sampler = BucketSampler(lengths, toy_config.data.bucket_boundaries, toy_config.data.batch_size)
    collate_fn = partial(
        collate_synthesis_routes,
        pad_token_id=pad_token_id,
        tokenizer=mock_tokenizer,
        bucket_boundaries=toy_config.data.bucket_boundaries,
    )
    train_loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn)
    val_loaders = {
        name: DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn) for name in toy_config.data.val_files
    }

    model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)

    # partition parameters and create the hybrid optimizer
    param_groups = partition_parameters(model)
    opt_config = toy_config.optimizer
    for group in param_groups:
        if group["use_muon"]:
            group["lr"] = opt_config.muon_lr
        else:
            group_name = group.pop("group_name")
            group["lr"] = opt_config.adam_lrs.get(group_name, opt_config.adam_lrs["default"])

    optimizer = Muon(param_groups)

    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    logger = CSVLogger(log_dir=toy_config.metrics_dir)
    training_state = TrainingStateTracker()

    return {
        "config": toy_config,
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "train_loader": train_loader,
        "val_loaders": val_loaders,
        "logger": logger,
        "training_state": training_state,
        "sampler": sampler,
        "pad_token_id": pad_token_id,
        "structural_token_ids": structural_token_ids,
    }


def test_train_engine_runs_and_reduces_loss(toy_training_components):
    """verifies the core loop runs and loss decreases on a toy problem."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    max_steps_for_test = 20
    accelerator = Accelerator(cpu=True)

    model, opt, sched, tl, *vls = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        *components["val_loaders"].values(),
    )
    val_loaders = dict(zip(components["val_loaders"].keys(), vls, strict=False))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. act
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        eval_loaders={"val": val_loaders},
        pad_token_id=components["pad_token_id"],
        structural_token_ids=components["structural_token_ids"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=max_steps_for_test,
        n_params=n_params,
    )

    # 3. assert
    log_file = config.metrics_dir / "iter_0.csv"
    assert log_file.exists()

    with open(log_file) as f:
        rows = [row for row in csv.DictReader(f) if row.get("train_loss")]

    assert len(rows) >= 19
    initial_loss = float(rows[0]["train_loss"])
    final_loss = float(rows[-1]["train_loss"])

    assert final_loss < initial_loss * 0.6, f"loss did not decrease: initial={initial_loss}, final={final_loss}"


def test_train_engine_saves_checkpoints_on_schedule(toy_training_components):
    """verifies checkpoints are saved on schedule and at the end of training."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    config.checkpoint.save_every_n_tokens = 150  # a value we'll cross mid-run
    max_steps_for_test = 5  # 44 tk/batch = 220 tokens
    accelerator = Accelerator(cpu=True)

    model, opt, sched, tl, *vls = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        *components["val_loaders"].values(),
    )
    val_loaders = dict(zip(components["val_loaders"].keys(), vls, strict=False))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. act
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        eval_loaders={"val": val_loaders},
        pad_token_id=components["pad_token_id"],
        structural_token_ids=components["structural_token_ids"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=max_steps_for_test,
        n_params=n_params,
    )

    # 3. assert
    saved_checkpoints = list(config.checkpoint_dir.glob("tokens_*"))
    # with batch tokens ~44, we expect to cross 150 tokens around step 4.
    # the final checkpoint should also be saved, even when it is off the schedule.
    assert len(saved_checkpoints) == 2, f"expected scheduled and final checkpoints, got {len(saved_checkpoints)}"
    token_counts = sorted(int(path.name.split("_")[1]) for path in saved_checkpoints)
    # the checkpoint should be saved right after crossing the boundary.
    assert 150 <= token_counts[0] < 200  # 150 + ~50 max tokens in a batch
    assert token_counts[-1] == components["training_state"].tokens_processed


def test_train_engine_saves_final_checkpoint_without_schedule(toy_training_components):
    """verifies the final checkpoint is saved when periodic checkpointing is disabled."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    config.checkpoint.save_every_n_tokens = None
    max_steps_for_test = 3
    accelerator = Accelerator(cpu=True)

    model, opt, sched, tl, *vls = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        *components["val_loaders"].values(),
    )
    val_loaders = dict(zip(components["val_loaders"].keys(), vls, strict=False))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. act
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        eval_loaders={"val": val_loaders},
        pad_token_id=components["pad_token_id"],
        structural_token_ids=components["structural_token_ids"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=max_steps_for_test,
        n_params=n_params,
    )

    # 3. assert
    saved_checkpoints = list(config.checkpoint_dir.glob("tokens_*"))
    assert len(saved_checkpoints) == 1
    saved_token_count = int(saved_checkpoints[0].name.split("_")[1])
    assert saved_token_count == components["training_state"].tokens_processed


def test_train_engine_resumes_from_checkpoint_and_dataloader(toy_training_components):
    """verifies checkpoints are saved based on token count."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    config.checkpoint.save_every_n_tokens = 160  # a value crossed on the last step of this run
    max_steps_for_test = 5

    accel1 = Accelerator(cpu=True)
    model1, opt1, sched1, tl1, *vls1 = accel1.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        *components["val_loaders"].values(),
    )
    accel1.register_for_checkpointing(components["training_state"])
    n_params = sum(p.numel() for p in model1.parameters() if p.requires_grad)

    train(
        config=config,
        accelerator=accel1,
        model=model1,
        optimizer=opt1,
        scheduler=sched1,
        train_loader=tl1,
        eval_loaders={"val": dict(zip(components["val_loaders"].keys(), vls1, strict=False))},
        pad_token_id=components["pad_token_id"],
        structural_token_ids=components["structural_token_ids"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=max_steps_for_test,
        n_params=n_params,
    )

    checkpoint_dir = config.checkpoint_dir
    saved_checkpoints = list(checkpoint_dir.glob("tokens_*"))
    assert len(saved_checkpoints) > 0, "expected at least one checkpoint to be saved"
    token_counts = [int(p.name.split("_")[1]) for p in saved_checkpoints]
    latest_checkpoint_path = checkpoint_dir / f"tokens_{max(token_counts)}"
    assert latest_checkpoint_path.exists()

    # ---- phase 2: resume from the checkpoint ----
    max_steps_for_test = 10
    accel2 = Accelerator(cpu=True)
    resumed_state = TrainingStateTracker()
    resume_logger = CSVLogger(log_dir=config.metrics_dir)

    tl2 = DataLoader(
        components["train_loader"].dataset,
        batch_sampler=components["train_loader"].batch_sampler,
        collate_fn=components["train_loader"].collate_fn,
    )

    model2, opt2, sched2, tl2, *vls2 = accel2.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        tl2,
        *components["val_loaders"].values(),
    )
    accel2.register_for_checkpointing(resumed_state)
    accel2.load_state(str(latest_checkpoint_path))
    assert resumed_state.global_step == 5

    train(
        config=config,
        accelerator=accel2,
        model=model2,
        optimizer=opt2,
        scheduler=sched2,
        train_loader=tl2,
        eval_loaders={"val": dict(zip(components["val_loaders"].keys(), vls2, strict=False))},
        pad_token_id=components["pad_token_id"],
        structural_token_ids=components["structural_token_ids"],
        logger=resume_logger,
        training_state=resumed_state,
        max_steps=max_steps_for_test,
        n_params=n_params,
    )

    # 3. assert
    assert resumed_state.global_step == 10
    log_file = config.metrics_dir / "iter_1.csv"
    assert log_file.exists()
    with open(log_file) as f:
        steps = [int(row["step"]) for row in csv.DictReader(f) if row.get("step")]
    assert steps == [6, 7, 8, 9, 10]


def test_train_engine_runs_periodic_evaluation(toy_training_components):
    """verifies that the evaluation logic is triggered at the correct interval."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    config.val_every_n_tokens = 200
    max_steps_for_test = 7
    accelerator = Accelerator(cpu=True)

    model, opt, sched, tl, *vls = accelerator.prepare(
        components["model"],
        components["optimizer"],
        components["scheduler"],
        components["train_loader"],
        *components["val_loaders"].values(),
    )
    val_loaders = dict(zip(components["val_loaders"].keys(), vls, strict=False))
    n_params = sum(p.numel() for p in model.parameters())

    # 2. act
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=opt,
        scheduler=sched,
        train_loader=tl,
        eval_loaders={"val": val_loaders, "test": val_loaders},
        pad_token_id=components["pad_token_id"],
        structural_token_ids=components["structural_token_ids"],
        logger=components["logger"],
        training_state=components["training_state"],
        max_steps=max_steps_for_test,
        n_params=n_params,
    )

    # 3. assert
    log_file = config.metrics_dir / "iter_0.csv"
    assert log_file.exists()
    with open(log_file) as f:
        logs = list(csv.DictReader(f))

    # check that both total and semantic losses are logged for the validation set
    val_set_name = list(config.data.val_files.keys())[0]
    total_loss_key = f"val_loss_total/{val_set_name}"
    semantic_loss_key = f"val_loss_semantic/{val_set_name}"
    test_total_loss_key = f"test_loss_total/{val_set_name}"

    # find the log entry for the validation step
    val_log_entries = [row for row in logs if total_loss_key in row and row[total_loss_key]]
    assert len(val_log_entries) == 1, "expected exactly one validation log entry for this test run"
    val_log_entry = val_log_entries[0]

    assert total_loss_key in val_log_entry
    assert val_log_entry[total_loss_key] != ""
    assert float(val_log_entry[total_loss_key]) > 0

    assert semantic_loss_key in val_log_entry
    assert val_log_entry[semantic_loss_key] != ""
    assert float(val_log_entry[semantic_loss_key]) > 0

    assert test_total_loss_key in val_log_entry
    assert val_log_entry[test_total_loss_key] != ""
    assert float(val_log_entry[test_total_loss_key]) > 0


def test_train_engine_logs_aux_loss_averaged_across_microbatches(toy_config, tmp_path):
    """verifies logged auxiliary loss is averaged across micro-batches, not taken from the last one."""
    config = toy_config.model_copy(deep=True)
    config.run_name = "test_aux_logging"
    config.gradient_accumulation_steps = 2
    config.log_every_n_tokens = 1
    config.val_every_n_tokens = 1_000_000
    config.optimizer.aux_loss_weight = 1.0

    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "attention_mask": torch.tensor([[True, True, True, True]], dtype=torch.bool),
        "prompt_lengths": torch.tensor([1], dtype=torch.long),
        "num_tokens": 1,
    }
    train_loader = DataLoader(
        StaticBatchDataset([batch, batch, batch, batch]), batch_size=1, collate_fn=lambda rows: rows[0]
    )

    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=config.gradient_accumulation_steps)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    logger = CSVLogger(log_dir=config.metrics_dir)
    training_state = TrainingStateTracker()

    model, optimizer, scheduler, train_loader = accelerator.prepare(model, optimizer, scheduler, train_loader)

    aux_loss_values = iter([2.0, 4.0, 6.0, 8.0])
    ce_loss_values = iter([1.0, 1.0, 1.0, 1.0])

    def _fake_get_logits_and_labels(*args, **kwargs):
        logits = torch.zeros((1, 1, 2), requires_grad=True)
        labels = torch.zeros((1, 1), dtype=torch.long)
        return logits, labels, [torch.ones((1, 1, 1))]

    def _fake_cross_entropy(*args, **kwargs):
        return torch.tensor(next(ce_loss_values), requires_grad=True)

    def _fake_aux_loss(*args, **kwargs):
        return torch.tensor(next(aux_loss_values))

    with (
        patch("icariadne.training.engine._get_logits_and_labels", side_effect=_fake_get_logits_and_labels),
        patch("icariadne.training.engine.F.cross_entropy", side_effect=_fake_cross_entropy),
        patch("icariadne.training.engine._compute_moe_aux_loss", side_effect=_fake_aux_loss),
    ):
        train(
            config=config,
            accelerator=accelerator,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            eval_loaders={},
            pad_token_id=99,
            structural_token_ids=set(),
            logger=logger,
            training_state=training_state,
            max_steps=2,
            n_params=sum(p.numel() for p in model.parameters()),
        )

    log_file = config.metrics_dir / "iter_0.csv"
    assert log_file.exists()
    with open(log_file) as f:
        rows = [row for row in csv.DictReader(f) if row.get("train_aux_loss")]

    assert [float(row["train_aux_loss"]) for row in rows] == pytest.approx([3.0, 7.0])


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
    assert log_file.exists()
    with open(log_file) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == config.lr_finder.num_steps
    lrs = [float(row["lr"]) for row in rows]
    gamma = (config.lr_finder.end_lr / config.lr_finder.start_lr) ** (1 / config.lr_finder.num_steps)
    assert lrs[0] == pytest.approx(config.lr_finder.start_lr * gamma)
    assert lrs[-1] == pytest.approx(config.lr_finder.end_lr, rel=1e-5)
    assert all(lrs[i] < lrs[i + 1] for i in range(len(lrs) - 1))


@pytest.mark.contract
def test_find_lr_stops_when_loss_explodes(toy_training_components):
    """verifies the find_lr function terminates early if the loss becomes nan."""
    # 1. arrange
    components = toy_training_components
    config = components["config"]
    config.lr_finder = LRFinderConfig(start_lr=1e-5, end_lr=1.0, num_steps=50)
    accelerator = Accelerator(cpu=True)
    model, train_loader = accelerator.prepare(components["model"], components["train_loader"])

    # mock cross_entropy directly as it's the source of the loss value
    mock_path = "icariadne.training.engine.F.cross_entropy"
    with patch(mock_path) as mock_cross_entropy:
        mock_cross_entropy.side_effect = [
            torch.tensor(10.0, requires_grad=True),
            torch.tensor(9.0, requires_grad=True),
            torch.tensor(8.0, requires_grad=True),
            torch.tensor(float("nan"), requires_grad=True),  # doesn't hurt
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

    assert len(rows) == 4, "did not terminate early when loss exploded"
    assert mock_cross_entropy.call_count == 4
    last_loss = float(rows[-1]["smoothed_loss"])
    assert math.isnan(last_loss)


# ---- unit tests for auxiliary loss ----
@pytest.mark.unit
class TestAuxLoss:
    def test_aux_loss_is_minimal_for_uniform_distribution(self):
        # 1. arrange: simulate a perfectly balanced router
        # each token is routed to one expert, and each expert gets an equal share of tokens.
        B, L, E = 2, 10, 4
        n_tokens = B * L

        # assign each token to an expert in a round-robin fashion
        expert_assignments = torch.arange(n_tokens) % E

        # create a sparse one-hot gate tensor where each token has a gate of 1.0 for its assigned expert
        sparse_uniform_gates = torch.zeros(n_tokens, E)
        sparse_uniform_gates[torch.arange(n_tokens), expert_assignments] = 1.0
        sparse_uniform_gates = sparse_uniform_gates.view(B, L, E)

        # 2. act
        loss = _compute_moe_aux_loss([sparse_uniform_gates])

        # 3. assert: the theoretical minimum is 1.0
        assert loss.item() == pytest.approx(1.0)

    def test_aux_loss_is_maximal_for_collapsed_distribution(self):
        # 1. arrange: simulate router collapse where one expert gets everything
        B, L, E = 2, 10, 4
        collapsed_gates = torch.zeros(B, L, E)
        collapsed_gates[:, :, 0] = 1.0  # expert 0 gets all tokens

        # 2. act
        loss = _compute_moe_aux_loss([collapsed_gates])

        # 3. assert: the theoretical maximum is E
        assert loss.item() == pytest.approx(E)

    def test_aux_loss_averages_over_multiple_layers(self):
        # 1. arrange: two layers, one balanced, one collapsed
        B, L, E = 2, 10, 4
        n_tokens = B * L

        # balanced layer (should give loss of 1.0)
        expert_assignments = torch.arange(n_tokens) % E
        uniform_gates = torch.zeros(n_tokens, E)
        uniform_gates[torch.arange(n_tokens), expert_assignments] = 1.0
        uniform_gates = uniform_gates.view(B, L, E)

        # collapsed layer (should give loss of E=4.0)
        collapsed_gates = torch.zeros(B, L, E)
        collapsed_gates[:, :, 0] = 1.0  # expert 0 gets all tokens

        # 2. act
        loss = _compute_moe_aux_loss([uniform_gates, collapsed_gates])

        # 3. assert: the result should be the average of the individual losses
        expected_loss = (1.0 + 4.0) / 2
        assert loss.item() == pytest.approx(expected_loss)

    def test_aux_loss_handles_empty_input(self):
        # 1. arrange: no moe layers in the model
        # 2. act
        loss = _compute_moe_aux_loss([])
        # 3. assert: should return a zero tensor without error
        assert loss.item() == 0.0


@pytest.mark.integration
def test_launch_training_initializes_from_weights(toy_config, tmp_path):
    """
    verifies that launch_training correctly loads weights from `initial_weights_path`
    when starting a fresh run.
    """
    # 1. arrange
    # create a "pretrained" model and save its weights
    pretrained_model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)
    pretrained_ckpt_dir = tmp_path / "pretrained_run" / "checkpoints" / "tokens_123"
    pretrained_ckpt_dir.mkdir(parents=True)
    save_file(pretrained_model.state_dict(), pretrained_ckpt_dir / "model.safetensors")

    # configure the new run to use these weights
    toy_config.initial_weights_path = pretrained_ckpt_dir

    # this is the model for the new run. it starts with different, random weights.
    new_run_model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)
    assert not torch.equal(pretrained_model.lm_head.weight, new_run_model.lm_head.weight), (
        "test setup is wrong; models started with identical weights."
    )

    # 2. act
    # we patch all the data-loading side effects of launch_training since we only
    # care about the weight initialization logic.
    with (
        patch("icariadne.training.runner.create_model", return_value=new_run_model),
        patch("icariadne.training.runner.SExpressionTokenizer") as mock_tokenizer_cls,
        patch("icariadne.training.runner.load_vocab_config"),
        patch("icariadne.training.runner.IndexedSequenceDataset"),
        patch("torch.load", return_value=torch.tensor([10] * 128)),
    ):  # dummy lengths
        # configure the tokenizer mock to satisfy the runner's setup sequence
        mock_tokenizer_instance = mock_tokenizer_cls.return_value
        mock_tokenizer_instance.pad_token = "<pad>"
        mock_tokenizer_instance.STRUCTURAL_TOKENS = []

        def mock_set_vocab(vocab_config):
            mock_tokenizer_instance.vocab = {"<pad>": 0}
            mock_tokenizer_instance.vocab.update({f"tok_{idx}": idx for idx in range(1, toy_config.model.vocab_dim)})

        mock_tokenizer_instance.set_vocab.side_effect = mock_set_vocab

        launch_training(config=toy_config, dry_run=True)

    # 3. assert
    # the weights of the new_run_model should have been updated in-place to match the pretrained one.
    for name, param_pretrained in pretrained_model.named_parameters():
        param_new = new_run_model.state_dict()[name]
        assert torch.equal(param_pretrained, param_new), f"weights for '{name}' do not match after loading."


@pytest.mark.integration
def test_launch_training_ignores_initial_weights_if_resuming(toy_config, tmp_path):
    """
    verifies that `initial_weights_path` is ignored if a checkpoint for the
    current run already exists.
    """
    # 1. arrange
    # create "pretrained" weights, which we expect to be ignored.
    ignored_pretrained_model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)
    pretrained_ckpt_dir = tmp_path / "pretrained_run" / "checkpoints" / "tokens_456"
    pretrained_ckpt_dir.mkdir(parents=True)
    save_file(ignored_pretrained_model.state_dict(), pretrained_ckpt_dir / "model.safetensors")
    toy_config.initial_weights_path = pretrained_ckpt_dir

    # create a DUMMY checkpoint for the *current* run. its mere existence should
    # trigger the resume logic and cause the initial_weights_path to be skipped.
    (toy_config.checkpoint_dir / "tokens_1").mkdir(parents=True)

    # create the model for the new run. we will check that its weights remain unchanged.
    new_run_model = ToyModel(toy_config.model.vocab_dim, toy_config.model.hid_dim)
    initial_weights = new_run_model.lm_head.weight.detach().cpu().clone()

    # 2. act
    # patch out the actual `train` call and set dry_run=False to allow setup to complete.
    with (
        patch("icariadne.training.runner.create_model", return_value=new_run_model),
        patch("accelerate.accelerator.Accelerator.load_state") as mock_load_state,
        patch("icariadne.training.runner.SExpressionTokenizer") as mock_tokenizer_cls,
        patch("icariadne.training.runner.load_vocab_config"),
        patch("icariadne.training.runner.IndexedSequenceDataset"),
        patch("torch.load", return_value=torch.tensor([10] * 128)),
        patch("icariadne.training.runner.train") as mock_train,
    ):
        # configure the tokenizer mock
        mock_tokenizer_instance = mock_tokenizer_cls.return_value
        mock_tokenizer_instance.pad_token = "<pad>"
        mock_tokenizer_instance.STRUCTURAL_TOKENS = []

        def mock_set_vocab(vocab_config):
            mock_tokenizer_instance.vocab = {"<pad>": 0}
            mock_tokenizer_instance.vocab.update({f"tok_{idx}": idx for idx in range(1, toy_config.model.vocab_dim)})

        mock_tokenizer_instance.set_vocab.side_effect = mock_set_vocab

        launch_training(config=toy_config, dry_run=False)

    # 3. assert
    mock_load_state.assert_called_once()
    mock_train.assert_called_once()  # verify we got to the end of the setup logic
    assert torch.equal(initial_weights, new_run_model.lm_head.weight.detach().cpu()), (
        "model weights were incorrectly loaded from initial_weights_path when a run checkpoint existed."
    )


@pytest.mark.integration
def test_launch_training_fails_fast_on_vocab_dim_mismatch(toy_config):
    """verifies that launch_training rejects configs whose model vocab_dim mismatches the tokenizer vocab."""
    toy_config.model = toy_config.model.model_copy(update={"vocab_dim": 16})

    with (
        patch("icariadne.training.runner.SExpressionTokenizer") as mock_tokenizer_cls,
        patch("icariadne.training.runner.load_vocab_config"),
    ):
        mock_tokenizer_instance = mock_tokenizer_cls.return_value
        mock_tokenizer_instance.pad_token = "<pad>"

        def mock_set_vocab(vocab_config):
            mock_tokenizer_instance.vocab = {f"tok_{idx}": idx for idx in range(32)}
            mock_tokenizer_instance.vocab["<pad>"] = 0

        mock_tokenizer_instance.set_vocab.side_effect = mock_set_vocab

        with pytest.raises(ConfigurationError, match="model vocab_dim does not match"):
            launch_training(config=toy_config, dry_run=True)
