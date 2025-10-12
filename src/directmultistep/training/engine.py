import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from directmultistep.training.config import TrainConfig
from directmultistep.training.logging import CSVLogger

type Tensor = torch.Tensor


class TrainingStateTracker:
    """a simple class to track and checkpoint training state like global_step."""

    def __init__(self) -> None:
        self.global_step = 0
        self.tokens_processed = 0
        self.routes_processed = 0

    def state_dict(self) -> dict[str, int]:
        """returns the state as a dictionary."""
        return {
            "global_step": self.global_step,
            "tokens_processed": self.tokens_processed,
            "routes_processed": self.routes_processed,
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        """loads the state from a dictionary."""
        self.global_step = state_dict.get("global_step", 0)
        self.tokens_processed = state_dict.get("tokens_processed", 0)
        self.routes_processed = state_dict.get("routes_processed", 0)


def train_step(model: nn.Module, batch: dict[str, Tensor], pad_token_id: int) -> Tensor:
    """performs a single forward and loss calculation."""
    input_ids_BL = batch["input_ids"]
    attention_mask_BL = batch["attention_mask"]

    # forward pass using the attention mask
    logits_BLV = model(input_ids_BL=input_ids_BL[:, :-1], padding_mask_BL=attention_mask_BL[:, :-1])

    # prepare labels for loss calculation
    labels_BL = input_ids_BL.clone()
    labels_BL[labels_BL == pad_token_id] = -100  # cross_entropy ignores -100

    loss = F.cross_entropy(logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL[:, 1:].reshape(-1))
    return loss


def evaluate(
    model: nn.Module, val_loader: DataLoader[dict[str, Tensor]], pad_token_id: int, accelerator: Accelerator
) -> float:
    """runs the evaluation loop."""
    model.eval()
    losses = []
    for batch in tqdm(val_loader, desc="evaluating", disable=not accelerator.is_local_main_process):
        with torch.no_grad():
            loss = train_step(model, batch, pad_token_id)
        losses.append(accelerator.gather(loss.repeat(len(batch["input_ids"]))))

    all_losses = torch.cat(losses)
    return torch.mean(all_losses).item()


def train(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    train_loader: DataLoader[dict[str, Tensor]],
    val_loader: DataLoader[dict[str, Tensor]],
    pad_token_id: int,
    logger: CSVLogger,
    training_state: TrainingStateTracker,
    max_steps: int | None = None,
) -> None:
    """the main training engine."""
    steps_per_epoch = len(train_loader)
    starting_epoch = training_state.global_step // steps_per_epoch
    resume_step_in_epoch = training_state.global_step % steps_per_epoch

    for epoch in range(starting_epoch, config.max_epochs):
        model.train()

        # create a dataloader iterator FOR THIS EPOCH
        epoch_train_loader = train_loader

        # if it's the very first epoch of a resumed run, skip batches
        if epoch == starting_epoch and resume_step_in_epoch > 0:
            accelerator.print(f"resuming epoch {epoch + 1} from step {resume_step_in_epoch}...")
            epoch_train_loader = accelerator.skip_first_batches(train_loader, num_batches=resume_step_in_epoch)

        progress_bar = tqdm(
            epoch_train_loader,
            total=len(train_loader),
            initial=resume_step_in_epoch if epoch == starting_epoch else 0,
            disable=not accelerator.is_local_main_process,
            desc=f"epoch {epoch + 1}",
            dynamic_ncols=True,
        )

        terminated_by_max_steps = False
        for batch in progress_bar:
            with accelerator.accumulate(model):
                loss = train_step(model, batch, pad_token_id)
                accelerator.backward(loss)

                if accelerator.sync_gradients and config.optimizer.grad_clip > 0:
                    accelerator.clip_grad_norm_(model.parameters(), config.optimizer.grad_clip)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.is_main_process:
                routes_in_batch = len(batch["input_ids"])
                training_state.routes_processed += routes_in_batch

                tokens_in_batch = batch["attention_mask"].sum().item()
                training_state.tokens_processed += tokens_in_batch

                if training_state.global_step % config.log_every_n_steps == 0:
                    logs = {
                        "epoch": epoch + 1,
                        "step": training_state.global_step,
                        "train_loss": loss.item(),
                        "lr": scheduler.get_last_lr()[0],
                        "tokens_processed": training_state.tokens_processed,
                        "routes_processed": training_state.routes_processed,
                    }
                    logger.log(logs)
                    progress_bar.set_postfix({"loss": loss.item()})

            training_state.global_step += 1

            # checkpointing and termination logic are now clean
            if (
                config.checkpoint.save_every_n_steps
                and training_state.global_step % config.checkpoint.save_every_n_steps == 0
            ):
                accelerator.save_state(str(config.checkpoint_dir / f"step_{training_state.global_step}"))

            if max_steps is not None and training_state.global_step >= max_steps:
                terminated_by_max_steps = True
                break  # break from the inner (batch) loop

        # --- end of batch loop ---

        # only run end-of-epoch logic if the epoch finished naturally
        if not terminated_by_max_steps:
            accelerator.print(f"end of epoch {epoch + 1}. running validation...")
            val_loss = evaluate(model, val_loader, pad_token_id, accelerator)
            accelerator.print(f"validation loss: {val_loss:.4f}")

            if accelerator.is_main_process:
                logger.log({"epoch": epoch + 1, "step": training_state.global_step, "val_loss": val_loss})

            if config.checkpoint.save_every_n_epochs and (epoch + 1) % config.checkpoint.save_every_n_epochs == 0:
                accelerator.save_state(str(config.checkpoint_dir / f"epoch_{epoch + 1}"))

        # if we were terminated by max_steps, we must also break the outer loop
        if terminated_by_max_steps:
            break


def find_lr(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    train_loader: DataLoader[dict[str, Tensor]],
    pad_token_id: int,
) -> None:
    """runs a learning rate range test."""
    assert config.lr_finder is not None, "lr_finder config must be provided"
    lr_config = config.lr_finder

    # 1. setup for the test
    model.train()
    optimizer = AdamW(model.parameters(), lr=lr_config.start_lr)

    # exponential learning rate scheduler
    gamma = (lr_config.end_lr / lr_config.start_lr) ** (1 / lr_config.num_steps)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: gamma**step)

    model, optimizer, scheduler, train_loader = accelerator.prepare(model, optimizer, scheduler, train_loader)
    logger = CSVLogger(log_dir=config.metrics_dir)
    logger.log_file = config.metrics_dir / "lr_finder_results.csv"  # force a specific file

    # 2. the loop
    losses = []
    smoothed_loss = 0.0
    best_loss = float("inf")
    step = 0

    # use itertools.cycle to run for exactly num_steps, even if dataset is smaller/larger
    data_iterator = itertools.cycle(train_loader)

    progress_bar = tqdm(
        range(lr_config.num_steps),
        disable=not accelerator.is_local_main_process,
        desc="finding learning rate",
        dynamic_ncols=True,
    )

    for step in progress_bar:
        batch = next(data_iterator)

        loss = train_step(model, batch, pad_token_id)
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # loss smoothing and logging
        current_loss = loss.item()
        if step == 0:
            smoothed_loss = current_loss
        else:
            smoothed_loss = lr_config.smoothing_beta * smoothed_loss + (1 - lr_config.smoothing_beta) * current_loss

        # de-bias the smoothed loss
        corrected_loss = smoothed_loss / (1 - lr_config.smoothing_beta ** (step + 1))

        if accelerator.is_main_process:
            current_lr = scheduler.get_last_lr()[0]
            losses.append(corrected_loss)

            logs = {"step": step, "lr": current_lr, "smoothed_loss": corrected_loss}
            logger.log(logs)
            progress_bar.set_postfix({"lr": f"{current_lr:.2e}", "loss": f"{corrected_loss:.4f}"})

            if corrected_loss < best_loss:
                best_loss = corrected_loss

            # stop if loss explodes
            if corrected_loss > 4 * best_loss or math.isnan(corrected_loss):
                accelerator.print(f"loss exploded at step {step}. stopping.")
                break

    accelerator.print("lr range test complete. results saved to lr_finder_results.csv")
