import itertools
import math
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from icariadne.training.config import TrainConfig
from icariadne.training.logging import CSVLogger

type Tensor = torch.Tensor
type BatchValue = Tensor | int


class TrainingStateTracker:
    """a simple class to track and checkpoint training state like global_step."""

    def __init__(self) -> None:
        self.global_step = 0
        self.tokens_processed = 0
        self.routes_processed = 0
        self.flops_processed = 0

    def state_dict(self) -> dict[str, int]:
        """returns the state as a dictionary."""
        return {
            "global_step": self.global_step,
            "tokens_processed": self.tokens_processed,
            "routes_processed": self.routes_processed,
            "flops_processed": self.flops_processed,
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        """loads the state from a dictionary."""
        self.global_step = state_dict.get("global_step", 0)
        self.tokens_processed = state_dict.get("tokens_processed", 0)
        self.routes_processed = state_dict.get("routes_processed", 0)
        self.flops_processed = state_dict.get("flops_processed", 0)


def _compute_moe_aux_loss(aux_outputs: list[Tensor]) -> Tensor:
    """computes the load balancing auxiliary loss for all moe layers."""
    if not aux_outputs:
        return torch.tensor(0.0)

    total_aux_loss = torch.tensor(0.0, device=aux_outputs[0].device)

    for router_gates_BLE in aux_outputs:
        # Switch Transformer loss: https://arxiv.org/abs/2101.03961, Equation (4)
        B, L, E = router_gates_BLE.shape
        n_tokens = B * L

        f_i = router_gates_BLE.sum(dim=(0, 1)) / n_tokens  # fraction of tokens per expert
        p_i = (router_gates_BLE > 0).float().sum(dim=(0, 1)) / n_tokens  # fraction of router prob per expert

        # the loss is the dot product of these two distributions.
        layer_aux_loss = E * torch.sum(f_i * p_i)
        total_aux_loss += layer_aux_loss

    return total_aux_loss / len(aux_outputs)  # average over layers


def _get_logits_and_labels(
    model: nn.Module, batch: dict[str, BatchValue], pad_token_id: int
) -> tuple[Tensor, Tensor, list[Tensor]]:
    """private helper to perform a forward pass and prepare labels."""
    input_ids_BL = cast(Tensor, batch["input_ids"])
    attention_mask_BL = cast(Tensor, batch["attention_mask"])
    prompt_lengths_B = cast(Tensor, batch["prompt_lengths"])

    # forward pass
    logits_BLV, _, aux_outputs, _ = model(
        input_ids_BL=input_ids_BL[:, :-1],
        padding_mask_BL=attention_mask_BL[:, :-1],
        prompt_lengths_B=prompt_lengths_B,
    )

    # prepare labels for loss, ignoring both prompt and padding tokens.
    labels_BL = input_ids_BL[:, 1:].clone()
    # 1. mask out the prompt tokens
    prompt_mask = torch.arange(labels_BL.shape[1], device=labels_BL.device) < prompt_lengths_B[:, None]
    labels_BL[prompt_mask] = -100
    # 2. mask out the padding tokens
    labels_BL[input_ids_BL[:, 1:] == pad_token_id] = -100

    return logits_BLV, labels_BL, aux_outputs


def _compute_metrics_for_batch(
    logits_BLV: Tensor, labels_BL: Tensor, structural_token_ids: set[int]
) -> dict[str, Tensor]:
    """computes all relevant loss metrics for a single batch."""
    flat_logits = logits_BLV.reshape(-1, logits_BLV.size(-1))
    flat_labels = labels_BL.reshape(-1)
    metrics = {}

    # total loss
    metrics["total_loss"] = F.cross_entropy(flat_logits, flat_labels)

    # semantic loss
    semantic_labels = flat_labels.clone()
    for token_id in structural_token_ids:
        semantic_labels[semantic_labels == token_id] = -100
    metrics["semantic_loss"] = F.cross_entropy(flat_logits, semantic_labels)

    return metrics


def train_step(model: nn.Module, batch: dict[str, BatchValue], pad_token_id: int) -> Tensor:
    """performs a single forward and loss calculation."""
    input_ids_BL = cast(Tensor, batch["input_ids"])
    attention_mask_BL = cast(Tensor, batch["attention_mask"])
    prompt_lengths_B = cast(Tensor, batch["prompt_lengths"])

    # forward pass using the attention mask
    logits_BLV, _, aux_outputs, _ = model(
        input_ids_BL=input_ids_BL[:, :-1],
        padding_mask_BL=attention_mask_BL[:, :-1],
        prompt_lengths_B=prompt_lengths_B,
    )

    # prepare labels for loss calculation
    labels_BL = input_ids_BL[:, 1:].clone()
    if prompt_lengths_B is not None:
        prompt_mask = torch.arange(labels_BL.shape[1], device=labels_BL.device) < prompt_lengths_B[:, None]
        labels_BL[prompt_mask] = -100
    labels_BL[input_ids_BL[:, 1:] == pad_token_id] = -100

    loss = F.cross_entropy(logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL.reshape(-1))
    return loss


def evaluate(
    model: nn.Module,
    eval_loaders: dict[str, dict[str, DataLoader[Any]]],
    pad_token_id: int,
    structural_token_ids: set[int],
    accelerator: Accelerator,
) -> dict[str, float]:
    """
    orchestrates the loss evaluation loop across multiple non-training splits.
    """
    # MoE model in eval has a different graph (no noise in top k router and no capacity)
    # so to prevent OOMs, we unwrap the model
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.eval()
    eval_metrics = {}

    for split_name, loaders in eval_loaders.items():
        metric_prefix = "val_loss" if split_name == "val" else f"{split_name}_loss"
        for name, loader in loaders.items():
            # store per-batch losses here
            batch_total_losses = []
            batch_semantic_losses = []
            batch_aux_losses = []

            desc = f"evaluating on '{split_name}/{name}'"
            for batch in tqdm(loader, desc=desc, disable=not accelerator.is_local_main_process):
                with torch.no_grad(), accelerator.autocast():
                    logits_BLV, labels_BL, aux_outputs = _get_logits_and_labels(unwrapped_model, batch, pad_token_id)
                    batch_metrics = _compute_metrics_for_batch(logits_BLV, labels_BL, structural_token_ids)
                    aux_loss = (
                        _compute_moe_aux_loss(aux_outputs) if aux_outputs else batch_metrics["total_loss"].new_zeros(())
                    )

                # gather and weight by batch size
                batch_size = batch["input_ids"].size(0)
                batch_total_losses.append(accelerator.gather(batch_metrics["total_loss"].repeat(batch_size)))
                batch_semantic_losses.append(accelerator.gather(batch_metrics["semantic_loss"].repeat(batch_size)))
                batch_aux_losses.append(accelerator.gather(aux_loss.repeat(batch_size)))

            # aggregate results for this dataloader
            eval_metrics[f"{metric_prefix}_total/{name}"] = torch.mean(torch.cat(batch_total_losses)).item()
            eval_metrics[f"{metric_prefix}_semantic/{name}"] = torch.mean(torch.cat(batch_semantic_losses)).item()
            avg_aux_loss = torch.mean(torch.cat(batch_aux_losses)).item()
            if avg_aux_loss > 0:
                eval_metrics[f"{metric_prefix}_aux/{name}"] = avg_aux_loss

    model.train()
    return eval_metrics


def train(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    train_loader: DataLoader[Any],
    eval_loaders: dict[str, dict[str, DataLoader[Any]]],
    pad_token_id: int,
    structural_token_ids: set[int],
    logger: CSVLogger,
    training_state: TrainingStateTracker,
    max_steps: int,
    n_params: int,
) -> None:
    """the main training engine, driven by `max_steps`."""
    model.train()

    progress_bar = tqdm(
        range(training_state.global_step, max_steps),
        initial=training_state.global_step,
        total=max_steps,
        disable=not accelerator.is_local_main_process,
        desc="training",
        dynamic_ncols=True,
    )

    data_iterator = iter(train_loader)
    loss_accumulator: Tensor | None = None
    aux_loss_accumulator: Tensor | None = None
    steps_since_last_log = 0

    def get_next_milestone(current: int, interval: int) -> int:
        return (current // interval) * interval + interval

    next_log_token = get_next_milestone(training_state.tokens_processed, config.log_every_n_tokens)
    next_val_token = get_next_milestone(training_state.tokens_processed, config.val_every_n_tokens)
    if config.checkpoint.save_every_n_tokens:
        next_save_token = get_next_milestone(training_state.tokens_processed, config.checkpoint.save_every_n_tokens)
    else:
        next_save_token = float("inf")
    last_checkpoint_tokens: int | None = None
    made_training_progress = False

    def save_checkpoint() -> None:
        nonlocal last_checkpoint_tokens
        accelerator.print(f"tokens processed {training_state.tokens_processed}: saving checkpoint...")
        accelerator.save_state(str(config.checkpoint_dir / f"tokens_{training_state.tokens_processed}"))
        last_checkpoint_tokens = training_state.tokens_processed

    tokens_this_step = 0
    routes_this_step = 0
    while training_state.global_step < max_steps:
        progress_bar.set_description(
            f"training [{training_state.tokens_processed / 1e9:.3f}b / {config.total_tokens_to_train / 1e9:.3f}b tokens]"
        )
        try:
            batch = next(data_iterator)
        except StopIteration:
            # dataloader exhausted, restart it for the next epoch of data
            data_iterator = iter(train_loader)
            batch = next(data_iterator)

        with accelerator.accumulate(model):
            with accelerator.autocast():
                logits_BLV, labels_BL, aux_outputs = _get_logits_and_labels(model, batch, pad_token_id)

                if not (labels_BL != -100).any():
                    # this is a dead batch, skip it.
                    continue
                ce_loss = F.cross_entropy(logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL.reshape(-1))
                aux_loss = _compute_moe_aux_loss(aux_outputs) if aux_outputs else ce_loss.new_zeros(())
                loss = ce_loss + aux_loss * config.optimizer.aux_loss_weight

            accelerator.backward(loss)

            ce_loss_for_log = ce_loss.detach() / config.gradient_accumulation_steps
            aux_loss_for_log = aux_loss.detach() / config.gradient_accumulation_steps
            loss_accumulator = ce_loss_for_log if loss_accumulator is None else loss_accumulator + ce_loss_for_log
            aux_loss_accumulator = (
                aux_loss_for_log if aux_loss_accumulator is None else aux_loss_accumulator + aux_loss_for_log
            )
            routes_this_step += batch["input_ids"].size(0)
            num_tokens = batch.get("num_tokens")
            if isinstance(num_tokens, torch.Tensor):
                tokens_this_step += int(num_tokens.item())
            elif isinstance(num_tokens, int):
                tokens_this_step += num_tokens
            else:
                tokens_this_step += int(batch["attention_mask"].sum().item())

        if accelerator.sync_gradients:
            if config.optimizer.grad_clip > 0:
                accelerator.clip_grad_norm_(model.parameters(), config.optimizer.grad_clip)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            training_state.global_step += 1
            made_training_progress = True
            steps_since_last_log += 1
            progress_bar.update(1)

            routes_this_step_tensor = torch.tensor(routes_this_step, device=accelerator.device, dtype=torch.long)
            tokens_this_step_tensor = torch.tensor(tokens_this_step, device=accelerator.device, dtype=torch.long)
            total_routes_this_step = int(accelerator.reduce(routes_this_step_tensor, reduction="sum").item())
            total_tokens_this_step = int(accelerator.reduce(tokens_this_step_tensor, reduction="sum").item())

            training_state.routes_processed += total_routes_this_step
            training_state.tokens_processed += total_tokens_this_step
            flops_per_token = 6 * n_params
            training_state.flops_processed += int(flops_per_token * total_tokens_this_step)

            # 4. RESET THE ACCUMULATORS for the next global step
            routes_this_step = 0
            tokens_this_step = 0

            if training_state.tokens_processed >= next_log_token:
                # prevent division by zero if a log happens on the first step
                avg_loss = (
                    (loss_accumulator / max(1, steps_since_last_log)).item()
                    if loss_accumulator is not None
                    else float("nan")
                )
                avg_aux_loss = (
                    (aux_loss_accumulator / max(1, steps_since_last_log)).item()
                    if aux_loss_accumulator is not None
                    else 0.0
                )
                logs = {
                    "step": training_state.global_step,
                    "train_loss": avg_loss,
                    "train_aux_loss": avg_aux_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "tokens_processed": training_state.tokens_processed,
                    "routes_processed": training_state.routes_processed,
                    "flops": training_state.flops_processed,
                }
                progress_bar.set_postfix({"loss": avg_loss})

                if training_state.tokens_processed >= next_val_token:
                    accelerator.print(f"\nstep {training_state.global_step}: running validation...")
                    val_metrics = evaluate(model, eval_loaders, pad_token_id, structural_token_ids, accelerator)
                    logs.update(val_metrics)
                    next_val_token += config.val_every_n_tokens
                if accelerator.is_main_process:
                    logger.log(logs)
                loss_accumulator = None
                aux_loss_accumulator = None
                steps_since_last_log = 0
                next_log_token += config.log_every_n_tokens

            # checkpointing
            if training_state.tokens_processed >= next_save_token:
                save_checkpoint()
                if config.checkpoint.save_every_n_tokens:
                    next_save_token += config.checkpoint.save_every_n_tokens

    if made_training_progress and training_state.tokens_processed != last_checkpoint_tokens:
        save_checkpoint()

    accelerator.print("max_steps reached. training complete.")


def find_lr(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    train_loader: DataLoader[Any],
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

        with accelerator.autocast():
            loss = train_step(model, batch, pad_token_id)
        accelerator.backward(loss)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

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
