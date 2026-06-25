import gzip
from collections.abc import Iterator
from pathlib import Path

import torch
from accelerate import Accelerator
from safetensors.torch import load_file as load_safetensors
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, IterableDataset

from icariadne.data.io import load_stock, load_vocab_config
from icariadne.data.prompt import SynthesisSpec, parse_synthesis_spec
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.exceptions import ConfigurationError, FileIOError
from icariadne.generation.generator import Generator
from icariadne.model import create_model
from icariadne.model.utils import load_compatible_state_dict
from icariadne.rl.engine import train_grpo
from icariadne.rl.reward import StockCheckReward
from icariadne.training.config import TrainConfig
from icariadne.training.engine import TrainingStateTracker
from icariadne.training.logging import CSVLogger
from icariadne.training.utils import find_latest_checkpoint


class PromptDataset(IterableDataset[SynthesisSpec]):
    """a simple dataset that streams prompts from a gzipped text file."""

    def __init__(self, data_path: Path):
        self.data_path = data_path

    def __iter__(self) -> Iterator[SynthesisSpec]:
        with gzip.open(self.data_path, "rt", encoding="utf-8") as f:
            for line in f:
                spec_str = line.strip()
                if spec_str:
                    # use the new parser to yield a structured object
                    yield parse_synthesis_spec(spec_str)


def launch_grpo_training(config: TrainConfig, dry_run: bool = False) -> None:
    """sets up and launches the grpo training session from a config object."""
    if config.grpo is None:
        raise ConfigurationError(
            "grpo config section must be present to launch grpo training",
            code="training.grpo_config_missing",
            context={"run_name": config.run_name},
        )
    grpo_config = config.grpo

    # 1. setup accelerator and seed
    accelerator = Accelerator()
    torch.manual_seed(config.seed)
    training_state = TrainingStateTracker()
    accelerator.register_for_checkpointing(training_state)

    # 2. setup logging and checkpointing dirs (use a subdirectory for rl)
    if accelerator.is_main_process:
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config.metrics_dir.mkdir(parents=True, exist_ok=True)
    logger = CSVLogger(log_dir=config.metrics_dir)

    # 3. load tokenizer and data
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config(config.data.vocab_name))

    prompt_dataset = PromptDataset(grpo_config.prompt_dataset_path)
    # simple dataloader for prompts, no complex collation needed
    prompt_loader = DataLoader(
        prompt_dataset,
        batch_size=1,  # we're limited by memory to using 1 anyway
        num_workers=config.data.num_workers,
        collate_fn=lambda batch: batch,
    )

    # 4. build models: one for the policy (trainable) and one for reference (frozen)
    accelerator.print("loading models for grpo training...")
    policy_model = create_model(config.model)
    reference_model = create_model(config.model)

    # load weights from the specified sft checkpoint
    sft_weights_path = grpo_config.sft_checkpoint_path / "model.safetensors"
    if not sft_weights_path.exists():
        raise FileIOError(
            f"sft checkpoint not found at {sft_weights_path}",
            code="io.sft_checkpoint_not_found",
            context={"path": str(sft_weights_path)},
        )
    state_dict = load_safetensors(sft_weights_path, device="cpu")

    load_compatible_state_dict(policy_model, state_dict)
    load_compatible_state_dict(reference_model, state_dict)
    accelerator.print(f"policy and reference models initialized from {grpo_config.sft_checkpoint_path.name}")

    # IMPORTANT: freeze the reference model
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False

    # 5. build optimizer, scheduler, and reward function
    optimizer = AdamW(policy_model.parameters(), lr=grpo_config.learning_rate)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: min(1.0, step / grpo_config.warmup_steps))
    stock = load_stock(grpo_config.stock_path)
    reward_fn = StockCheckReward(stock, grpo_config.reward_shaping, accelerator.device)
    generator = Generator(policy_model)  # generator uses the policy model

    # 6. prepare with accelerator
    policy_model, reference_model, optimizer, scheduler = accelerator.prepare(
        policy_model, reference_model, optimizer, scheduler
    )

    # 7. load checkpoint if available to resume a GRPO run
    latest_checkpoint = find_latest_checkpoint(config.checkpoint_dir)
    if latest_checkpoint:
        accelerator.print(f"resuming grpo training from checkpoint: {latest_checkpoint}")
        accelerator.load_state(str(latest_checkpoint))
        accelerator.print(f"resumed. global_step is now {training_state.global_step}")

    # 8. launch training engine
    train_grpo(
        config=config,
        accelerator=accelerator,
        policy_model=policy_model,
        reference_model=reference_model,
        generator=generator,
        optimizer=optimizer,
        scheduler=scheduler,
        prompt_loader=prompt_loader,
        reward_fn=reward_fn,
        tokenizer=tokenizer,
        logger=logger,
        training_state=training_state,
    )
