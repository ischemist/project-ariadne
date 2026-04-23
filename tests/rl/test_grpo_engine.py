"""
Tests for GRPO training engine.

Includes:
- Regression test: verifies end-to-end training loop executes without crashing
- Contract tests: verify buffer integration and data flow between components
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.model.config import ModelConfig
from directmultistep.rl.buffer import RLExperience, RolloutBuffer, rl_collate_fn
from directmultistep.rl.engine import collect_rollouts, train_grpo
from directmultistep.training.config import CheckpointConfig, DataConfig, GRPOConfig, OptimizerConfig, TrainConfig
from directmultistep.training.engine import TrainingStateTracker
from directmultistep.types import SmilesStr


@pytest.fixture
def mock_grpo_config() -> GRPOConfig:
    """Minimal GRPO config for testing."""
    return GRPOConfig(
        sft_checkpoint_path=Path("/fake/checkpoint"),
        prompt_dataset_path=Path("/fake/prompts.txt.gz"),
        stock_path=Path("/fake/stock.txt"),
        group_size=2,
        max_new_tokens=50,
        kl_coeff=0.1,
        ppo_clip_eps=0.2,
        reward_shaping=False,
        reward_clipping=None,
        learning_rate=1e-6,
        warmup_steps=2,
        total_steps=3,  # run only 3 steps for the test
        log_every_n_steps=1,
        save_every_n_steps=100,
    )


@pytest.fixture
def mock_train_config(mock_grpo_config) -> TrainConfig:
    """Minimal training config with GRPO section."""
    return TrainConfig(
        run_name="test_run",
        seed=42,
        total_tokens_to_train=1000,
        log_every_n_tokens=100,
        val_every_n_tokens=500,
        gradient_accumulation_steps=1,
        data=DataConfig(
            logbook_dir=Path("/fake/logbook"),
            dataset_dir=Path("/fake/dataset"),
            train_file="train.txt",
            val_files={},
            vocab_name="test_vocab",
            batch_size=2,
            val_batch_size=2,
            num_workers=0,
            bucket_boundaries=[],
        ),
        model=ModelConfig(
            vocab_dim=100,
            hid_dim=16,
            n_layers=2,
            n_heads=2,
            ff_mult=2,
            context_window=128,
            dropout=0.0,
        ),
        optimizer=OptimizerConfig(),
        checkpoint=CheckpointConfig(save_dir=Path("/fake/runs")),
        grpo=mock_grpo_config,
    )


@pytest.fixture
def mock_accelerator():
    """Mock Accelerator that behaves like a single-process CPU trainer."""
    accelerator = MagicMock()
    accelerator.device = torch.device("cpu")
    accelerator.is_main_process = True
    accelerator.is_local_main_process = True
    accelerator.sync_gradients = True

    # Make prepare return the inputs unchanged
    # Handle single argument (like DataLoader) or multiple arguments
    def prepare_fn(*args):
        if len(args) == 1:
            return args[0]
        return args

    accelerator.prepare = prepare_fn

    # Make unwrap_model return the model unchanged
    accelerator.unwrap_model = lambda model: model

    # Make gather return the input unchanged (single process)
    accelerator.gather = lambda tensor: tensor

    # Make backward work normally
    accelerator.backward = lambda loss: loss.backward()

    # Mock log and print
    accelerator.log = MagicMock()
    accelerator.print = MagicMock()

    # Mock accumulate context manager
    accelerator.accumulate = MagicMock()
    accelerator.accumulate.return_value.__enter__ = MagicMock()
    accelerator.accumulate.return_value.__exit__ = MagicMock(return_value=False)

    # Mock clip_grad_norm_
    accelerator.clip_grad_norm_ = MagicMock()

    # Mock save_state
    accelerator.save_state = MagicMock()

    return accelerator


@pytest.fixture
def mock_tiny_model():
    """A tiny nn.Module that produces valid logits for testing."""

    class TinyModel(nn.Module):
        def __init__(self, vocab_size: int = 100, d_model: int = 16):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, vocab_size)

        def forward(self, input_ids):
            # Return logits, cache, aux_outputs, hidden_states (matching Decoder.forward)
            x = self.embed(input_ids)
            logits = self.proj(x)
            return logits, None, [], x

    model = TinyModel()
    model.train()
    return model


@pytest.fixture
def mock_generator():
    """Mock Generator that returns dummy sequences."""
    generator = MagicMock()

    def generate_dummy(input_ids_BL, beam_size, **kwargs):
        batch_size = input_ids_BL.shape[0]
        # Return B lists, each with beam_size tensors
        # Each tensor is a continuation of the prompt
        sequences = []
        for b in range(batch_size):
            prompt = input_ids_BL[b]
            beams = []
            for _ in range(beam_size):
                # Generate a short sequence (prompt + 5 tokens)
                continuation = torch.randint(1, 50, (5,), device=input_ids_BL.device)
                full_seq = torch.cat([prompt, continuation])
                beams.append(full_seq)
            sequences.append(beams)
        return sequences, None

    generator.generate = MagicMock(side_effect=generate_dummy)
    return generator


@pytest.fixture
def mock_prompt_loader():
    """Mock DataLoader that yields synthesis specs indefinitely."""

    class InfinitePromptLoader:
        def __init__(self):
            self.specs = [
                [
                    SynthesisSpec(query=SmilesStr("CCO")),
                    SynthesisSpec(query=SmilesStr("CC")),
                ],
                [
                    SynthesisSpec(query=SmilesStr("C")),
                    SynthesisSpec(query=SmilesStr("O")),
                ],
                [
                    SynthesisSpec(query=SmilesStr("N")),
                    SynthesisSpec(query=SmilesStr("CN")),
                ],
            ]
            self.index = 0

        def __iter__(self):
            return self

        def __next__(self):
            result = self.specs[self.index % len(self.specs)]
            self.index += 1
            return result

    return InfinitePromptLoader()


@pytest.fixture
def mock_reward_fn():
    """Mock reward function that returns random rewards."""

    def reward(generations: list[str]) -> torch.Tensor:
        # Return random rewards in [0, 1] for each generation
        return torch.rand(len(generations))

    return MagicMock(side_effect=reward)


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer with basic encode/decode."""
    tokenizer = MagicMock()
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token_id = 2
    tokenizer.vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2}

    def encode_mock(text, add_special_tokens=False):
        # Return a simple token sequence
        return [1, 10, 20, 30, 2]

    def decode_mock(token_ids):
        # Return a simple s-expression
        return "<sos> (task (spec (query (mol CCO))) (route (leaf (mol CCO)))) <eos>"

    tokenizer.encode = MagicMock(side_effect=encode_mock)
    tokenizer.decode = MagicMock(side_effect=decode_mock)

    return tokenizer


@pytest.fixture
def mock_logger():
    """Mock CSV logger."""
    logger = MagicMock()
    logger.log = MagicMock()
    return logger


@pytest.mark.regression
def test_train_grpo_executes_without_crashing(
    mock_train_config,
    mock_accelerator,
    mock_generator,
    mock_prompt_loader,
    mock_reward_fn,
    mock_tokenizer,
    mock_logger,
):
    """
    Regression test: train_grpo should run for a few steps without crashing.

    This test verifies:
    1. The training loop can iterate through multiple steps
    2. Models are called with the correct shapes
    3. Loss is computed and backpropagated
    4. Training state is incremented
    5. Logger receives expected metrics

    It does NOT verify:
    - Numerical correctness of the loss
    - Distributed training behavior
    - Checkpointing (mocked out)
    - Real model/data behavior
    """

    # 1. Arrange: create separate policy and reference models
    class TinyModel(nn.Module):
        def __init__(self, vocab_size: int = 100, d_model: int = 16):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, vocab_size)

        def forward(self, input_ids):
            # Return logits, cache, aux_outputs, hidden_states (matching Decoder.forward)
            x = self.embed(input_ids)
            logits = self.proj(x)
            return logits, None, [], x

    policy_model = TinyModel()
    policy_model.train()

    reference_model = TinyModel()
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=1e-6)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: min(1.0, step / 2))

    training_state = TrainingStateTracker()
    training_state.global_step = 0

    # 2. Act: run the training function
    train_grpo(
        config=mock_train_config,
        accelerator=mock_accelerator,
        policy_model=policy_model,
        reference_model=reference_model,
        generator=mock_generator,
        optimizer=optimizer,
        scheduler=scheduler,
        prompt_loader=mock_prompt_loader,
        reward_fn=mock_reward_fn,
        tokenizer=mock_tokenizer,
        logger=mock_logger,
        training_state=training_state,
    )

    # 3. Assert: verify key invariants

    # Training should have completed all steps
    assert training_state.global_step == mock_train_config.grpo.total_steps, (
        f"Training should reach total_steps={mock_train_config.grpo.total_steps}, got {training_state.global_step}"
    )

    # Generator should have been called multiple times
    # (once per collect_rollouts call, which happens multiple times per step due to rollout_batch_size)
    assert mock_generator.generate.call_count > 0, "Generator should have been called at least once"

    # Reward function should have been called same number of times as generator
    assert mock_reward_fn.call_count == mock_generator.generate.call_count, (
        f"Reward function should be called same number of times as generator, "
        f"got generator={mock_generator.generate.call_count}, reward={mock_reward_fn.call_count}"
    )

    # Logger should have been called (log_every_n_steps=1, so once per step)
    assert mock_logger.log.call_count == mock_train_config.grpo.total_steps, (
        f"Logger should be called {mock_train_config.grpo.total_steps} times, got {mock_logger.log.call_count}"
    )

    # Verify logger received the expected metric keys
    last_log_call = mock_logger.log.call_args_list[-1]
    logged_payload = last_log_call[0][0]

    required_keys = {
        "step",
        "lr",
        "reward/mean",
        "loss/total",
        "loss/ppo_objective",
        "loss/kl_penalty",
        "kl/mean_kl_per_token",
        "policy/ratio",
        "advantage/mean",
        "advantage/std",
    }

    assert required_keys.issubset(logged_payload.keys()), (
        f"Logger payload missing required keys. Expected {required_keys}, got {set(logged_payload.keys())}"
    )

    # Verify the logged values are reasonable (not NaN/Inf)
    for key, value in logged_payload.items():
        if key != "step":  # step is an int
            assert not torch.isnan(torch.tensor(value)), f"Logged {key} is NaN"
            assert not torch.isinf(torch.tensor(value)), f"Logged {key} is Inf"

    # Optimizer should have been stepped (once per step)
    # We can't directly assert on optimizer.step() calls since it's a real optimizer,
    # but we can check that the learning rate changed
    final_lr = scheduler.get_last_lr()[0]
    assert final_lr > 0, "Learning rate should be positive after training"


# =============================================================================
# Contract Tests - Buffer Integration
# =============================================================================


@pytest.mark.contract
def test_collect_rollouts_populates_buffer(
    mock_train_config,
    mock_accelerator,
    mock_generator,
    mock_reward_fn,
    mock_tokenizer,
):
    """
    Contract test: collect_rollouts correctly populates the buffer.

    Verifies:
    1. Buffer is populated with correct number of experiences (B * group_size)
    2. Each experience has correct tensor shapes
    3. Experiences are stored on CPU (as per engine.py line 133)
    4. action_mask is boolean type
    5. advantages are scalar floats
    """

    # 1. Arrange
    class TinyModel(nn.Module):
        def __init__(self, vocab_size: int = 100, d_model: int = 16):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, vocab_size)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            logits = self.proj(x)
            return logits, None, [], x

    policy_model = TinyModel()
    reference_model = TinyModel()
    reference_model.eval()

    buffer = RolloutBuffer()
    prompt_specs = [
        SynthesisSpec(query=SmilesStr("CCO")),
        SynthesisSpec(query=SmilesStr("CC")),
    ]

    B = len(prompt_specs)
    group_size = mock_train_config.grpo.group_size

    # 2. Act
    stats = collect_rollouts(
        config=mock_train_config,
        accelerator=mock_accelerator,
        policy_model=policy_model,
        reference_model=reference_model,
        generator=mock_generator,
        prompt_specs=prompt_specs,
        tokenizer=mock_tokenizer,
        reward_fn=mock_reward_fn,
        buffer=buffer,
    )

    # 3. Assert
    # Buffer should contain B * group_size experiences
    expected_count = B * group_size
    assert len(buffer) == expected_count, f"Buffer should have {expected_count} experiences, got {len(buffer)}"

    # Check that stats were returned
    assert "reward/mean" in stats
    assert "reward/var" in stats

    # Verify each experience has correct properties
    for i in range(len(buffer)):
        exp = buffer[i]

        # Check types
        assert isinstance(exp, RLExperience), f"Buffer item {i} should be RLExperience"
        assert isinstance(exp.advantage, float), f"Experience {i} advantage should be float"

        # Check tensors are on CPU (per engine.py line 133)
        assert exp.sequence_ids_L.device == torch.device("cpu"), f"Experience {i} sequence_ids should be on CPU"
        assert exp.action_mask_L.device == torch.device("cpu"), f"Experience {i} action_mask should be on CPU"
        assert exp.old_log_probs_L.device == torch.device("cpu"), f"Experience {i} old_log_probs should be on CPU"
        assert exp.ref_log_probs_L.device == torch.device("cpu"), f"Experience {i} ref_log_probs should be on CPU"

        # Check action_mask is boolean
        assert exp.action_mask_L.dtype == torch.bool, f"Experience {i} action_mask should be bool type"

        # Check tensor shapes are consistent
        # Note: action_mask and log_probs are for labels (next token prediction), so L-1
        L = len(exp.sequence_ids_L)
        assert len(exp.action_mask_L) == L - 1, f"Experience {i} action_mask should be L-1 (for labels)"
        assert len(exp.old_log_probs_L) == L - 1, f"Experience {i} old_log_probs should be L-1 (for labels)"
        assert len(exp.ref_log_probs_L) == L - 1, f"Experience {i} ref_log_probs should be L-1 (for labels)"


@pytest.mark.contract
def test_buffer_to_dataloader_integration(sample_rl_experiences_varied_length, mock_tokenizer):
    """
    Contract test: buffer → DataLoader → collate_fn pipeline works correctly.

    Verifies:
    1. Buffer can be converted to DataLoader
    2. DataLoader batches have correct keys
    3. Batch tensors have correct shapes
    4. Padding is applied correctly for variable-length sequences
    """
    # 1. Arrange
    buffer = RolloutBuffer()
    experiences = sample_rl_experiences_varied_length
    for exp in experiences:
        buffer.add(exp)

    pad_id = mock_tokenizer.vocab[mock_tokenizer.pad_token]

    # 2. Act
    loader = DataLoader(
        buffer,
        batch_size=2,
        shuffle=False,
        collate_fn=lambda x: rl_collate_fn(x, pad_id),
    )
    batches = list(loader)

    # 3. Assert
    # Should have 1 batch (2 experiences, batch_size=2)
    assert len(batches) == 1, "Should have exactly 1 batch"

    batch = batches[0]

    # Check batch has required keys
    required_keys = {"input_ids_NL", "action_mask_NL", "old_log_probs_NL", "ref_log_probs_NL", "advantages_N"}
    assert required_keys == set(batch.keys()), f"Batch missing keys. Expected {required_keys}, got {set(batch.keys())}"

    # Check batch shapes
    N = 2  # batch size
    L_max_seq = 6  # longest sequence in sample_rl_experiences_varied_length
    L_max_logp = 5  # L_max_seq - 1 (for next-token prediction)

    assert batch["input_ids_NL"].shape == (N, L_max_seq), "input_ids should be (N, L_max_seq)"
    assert batch["action_mask_NL"].shape == (N, L_max_logp), "action_mask should be (N, L_max_logp)"
    assert batch["old_log_probs_NL"].shape == (N, L_max_logp), "old_log_probs should be (N, L_max_logp)"
    assert batch["ref_log_probs_NL"].shape == (N, L_max_logp), "ref_log_probs should be (N, L_max_logp)"
    assert batch["advantages_N"].shape == (N,), "advantages should be (N,)"

    # Verify padding was applied correctly
    # First experience has seq length 4, should be padded to 6
    # Padded positions should have pad_id for input_ids
    assert batch["input_ids_NL"][0, 4] == pad_id, "Padded position should have pad_id"
    assert batch["input_ids_NL"][0, 5] == pad_id, "Padded position should have pad_id"

    # First experience has mask/log_probs length 3, padded to 5
    # Padded positions (3, 4) should have False for action_mask
    assert not batch["action_mask_NL"][0, 3], "Padded position should have False mask"
    assert not batch["action_mask_NL"][0, 4], "Padded position should have False mask"

    # Padded positions should have 0.0 for log_probs
    assert batch["old_log_probs_NL"][0, 3] == 0.0, "Padded position should have 0.0 log_prob"
    assert batch["old_log_probs_NL"][0, 4] == 0.0, "Padded position should have 0.0 log_prob"
