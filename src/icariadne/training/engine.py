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


def _cross_entropy_or_zero(logits_BLV: Tensor, labels_BL: Tensor) -> Tensor:
    """compute ce, returning a connected zero when all labels are ignored."""
    if not (labels_BL != -100).any():
        return logits_BLV.sum() * 0.0
    return F.cross_entropy(logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL.reshape(-1))


def _count_labels(labels_BL: Tensor) -> int:
    return int((labels_BL != -100).sum().detach().item())


def build_prompt_ce_labels(
    *,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    pad_token_id: int,
    include_direct_prompts: bool,
    include_route_delimiter: bool,
) -> Tensor:
    """build labels for the prompt tokens normally masked by prefix-lm training."""
    labels_BL = input_ids_BL[:, 1:].clone()
    sequence_lengths_B = attention_mask_BL.sum(dim=1)
    row_mask_B = torch.ones(input_ids_BL.size(0), device=input_ids_BL.device, dtype=torch.bool)
    if not include_direct_prompts:
        row_mask_B = prompt_lengths_B < sequence_lengths_B

    prompt_limit_B = prompt_lengths_B if include_route_delimiter else torch.clamp(prompt_lengths_B - 1, min=0)
    label_positions_L = torch.arange(labels_BL.shape[1], device=labels_BL.device)
    prompt_label_mask_BL = (label_positions_L[None, :] < prompt_limit_B[:, None]) & row_mask_B[:, None]
    labels_BL[~prompt_label_mask_BL] = -100
    labels_BL[input_ids_BL[:, 1:] == pad_token_id] = -100
    return labels_BL


def compute_prompt_ce_loss(
    *,
    logits_BLV: Tensor,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    pad_token_id: int,
    include_direct_prompts: bool,
    include_route_delimiter: bool,
) -> tuple[Tensor, int]:
    """compute ce on masked prompt tokens."""
    labels_BL = build_prompt_ce_labels(
        input_ids_BL=input_ids_BL,
        attention_mask_BL=attention_mask_BL,
        prompt_lengths_B=prompt_lengths_B,
        pad_token_id=pad_token_id,
        include_direct_prompts=include_direct_prompts,
        include_route_delimiter=include_route_delimiter,
    )
    return _cross_entropy_or_zero(logits_BLV, labels_BL), _count_labels(labels_BL)


def build_route_prefix_ce_labels(
    *,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    pad_token_id: int,
    n_tokens: int,
) -> Tensor:
    """build labels for the first route-side tokens after the prompt boundary."""
    labels_BL = input_ids_BL[:, 1:].clone()
    sequence_lengths_B = attention_mask_BL.sum(dim=1)
    row_mask_B = prompt_lengths_B < sequence_lengths_B
    label_positions_L = torch.arange(labels_BL.shape[1], device=labels_BL.device)
    prefix_mask_BL = (
        (label_positions_L[None, :] >= prompt_lengths_B[:, None])
        & (label_positions_L[None, :] < (prompt_lengths_B[:, None] + n_tokens))
        & row_mask_B[:, None]
    )
    labels_BL[~prefix_mask_BL] = -100
    labels_BL[input_ids_BL[:, 1:] == pad_token_id] = -100
    return labels_BL


def compute_route_prefix_ce_loss(
    *,
    logits_BLV: Tensor,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    pad_token_id: int,
    n_tokens: int,
) -> tuple[Tensor, int]:
    """compute extra ce on the first route-side tokens."""
    labels_BL = build_route_prefix_ce_labels(
        input_ids_BL=input_ids_BL,
        attention_mask_BL=attention_mask_BL,
        prompt_lengths_B=prompt_lengths_B,
        pad_token_id=pad_token_id,
        n_tokens=n_tokens,
    )
    return _cross_entropy_or_zero(logits_BLV, labels_BL), _count_labels(labels_BL)


def build_direct_spec_field_labels(
    *,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    field_token_ids: set[int],
    right_paren_token_id: int,
    direct_prompts_only: bool,
) -> Tensor:
    """
    build labels for integer values in direct metadata-only prompt rows.

    a direct row has no `(route ...)` delimiter, so the standard lm labels are
    fully masked. this restores loss only on value tokens after fields such as
    `(route_depth 4)` or `(route_steps 7)`.
    """
    labels_BL = torch.full_like(input_ids_BL[:, 1:], -100)
    if not field_token_ids:
        return labels_BL

    field_ids_D = torch.tensor(sorted(field_token_ids), device=input_ids_BL.device, dtype=input_ids_BL.dtype)
    sequence_lengths_B = attention_mask_BL.sum(dim=1)
    row_mask_B = torch.ones(input_ids_BL.size(0), device=input_ids_BL.device, dtype=torch.bool)
    if direct_prompts_only:
        row_mask_B = prompt_lengths_B >= sequence_lengths_B

    active_B = torch.zeros(input_ids_BL.size(0), device=input_ids_BL.device, dtype=torch.bool)
    for position in range(input_ids_BL.size(1)):
        token_B = input_ids_BL[:, position]
        valid_token_B = attention_mask_BL[:, position] & row_mask_B
        is_right_paren_B = token_B == right_paren_token_id
        is_field_B = torch.isin(token_B, field_ids_D)

        value_mask_B = active_B & valid_token_B & ~is_right_paren_B
        if position > 0:
            labels_BL[:, position - 1] = torch.where(value_mask_B, token_B, labels_BL[:, position - 1])

        active_B = ((active_B & ~is_right_paren_B) | is_field_B) & valid_token_B

    return labels_BL


def compute_direct_spec_field_ce_loss(
    *,
    logits_BLV: Tensor,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    field_token_ids: set[int],
    right_paren_token_id: int,
    direct_prompts_only: bool,
) -> tuple[Tensor, int]:
    """compute the configured direct spec-field ce loss and label-token count."""
    labels_BL = build_direct_spec_field_labels(
        input_ids_BL=input_ids_BL,
        attention_mask_BL=attention_mask_BL,
        prompt_lengths_B=prompt_lengths_B,
        field_token_ids=field_token_ids,
        right_paren_token_id=right_paren_token_id,
        direct_prompts_only=direct_prompts_only,
    )
    n_labels = int((labels_BL != -100).sum().detach().item())
    return _cross_entropy_or_zero(logits_BLV, labels_BL), n_labels


def _compute_field_numeric_aux_losses(
    *,
    candidate_logits_NC: Tensor,
    target_indices_N: Tensor,
    candidate_values_C: Tensor,
    categorical_ce_weight: float,
    soft_ordinal_ce_weight: float,
    soft_ordinal_tau: float,
    expected_value_mse_weight: float,
    cumulative_bce_weight: float,
    pairwise_margin_weight: float,
    pairwise_margin: float,
) -> Tensor:
    """compute weighted numeric losses for one field/candidate-value grid."""
    loss = candidate_logits_NC.sum() * 0.0
    target_values_N = candidate_values_C[target_indices_N]

    if categorical_ce_weight > 0:
        loss = loss + F.cross_entropy(candidate_logits_NC, target_indices_N) * categorical_ce_weight

    if soft_ordinal_ce_weight > 0:
        distances_NC = (candidate_values_C[None, :] - target_values_N[:, None]).abs()
        soft_targets_NC = F.softmax(-distances_NC / soft_ordinal_tau, dim=-1)
        log_probs_NC = F.log_softmax(candidate_logits_NC, dim=-1)
        soft_ordinal_loss = -(soft_targets_NC * log_probs_NC).sum(dim=-1).mean()
        loss = loss + soft_ordinal_loss * soft_ordinal_ce_weight

    probabilities_NC = F.softmax(candidate_logits_NC, dim=-1)
    candidate_values_float_C = candidate_values_C.to(dtype=probabilities_NC.dtype)
    target_values_float_N = target_values_N.to(dtype=probabilities_NC.dtype)

    if expected_value_mse_weight > 0:
        predicted_values_N = (probabilities_NC * candidate_values_float_C[None, :]).sum(dim=-1)
        value_range = torch.clamp(candidate_values_float_C.max() - candidate_values_float_C.min(), min=1.0)
        expected_value_mse = ((predicted_values_N - target_values_float_N) / value_range).pow(2).mean()
        loss = loss + expected_value_mse * expected_value_mse_weight

    if cumulative_bce_weight > 0 and candidate_values_C.numel() > 1:
        thresholds_T = candidate_values_C[:-1]
        predicted_gt_NT = torch.stack(
            [probabilities_NC[:, candidate_values_C > threshold].sum(dim=-1) for threshold in thresholds_T], dim=-1
        )
        target_gt_NT = (target_values_N[:, None] > thresholds_T[None, :]).to(dtype=probabilities_NC.dtype)
        cumulative_bce = F.binary_cross_entropy(
            torch.clamp(predicted_gt_NT, min=1e-6, max=1.0 - 1e-6),
            target_gt_NT,
        )
        loss = loss + cumulative_bce * cumulative_bce_weight

    if pairwise_margin_weight > 0:
        target_logits_N = candidate_logits_NC.gather(dim=1, index=target_indices_N[:, None])
        value_distance_NC = (candidate_values_C[None, :] - target_values_N[:, None]).abs().to(candidate_logits_NC.dtype)
        target_mask_NC = value_distance_NC == 0
        margin_NC = pairwise_margin * value_distance_NC
        pairwise_losses_NC = F.relu(margin_NC - (target_logits_N - candidate_logits_NC))
        pairwise_losses_NC = pairwise_losses_NC.masked_fill(target_mask_NC, 0.0)
        non_target_count = torch.clamp((~target_mask_NC).sum(), min=1)
        pairwise_margin_loss = pairwise_losses_NC.sum() / non_target_count
        loss = loss + pairwise_margin_loss * pairwise_margin_weight

    return loss


def compute_numeric_spec_field_aux_loss(
    *,
    logits_BLV: Tensor,
    input_ids_BL: Tensor,
    attention_mask_BL: Tensor,
    prompt_lengths_B: Tensor,
    field_token_ids: dict[str, int],
    digit_token_ids: dict[int, int],
    right_paren_token_id: int,
    fields: list[str],
    values_by_field: dict[str, list[int]],
    direct_prompts_only: bool,
    categorical_ce_weight: float,
    soft_ordinal_ce_weight: float,
    soft_ordinal_tau: float,
    expected_value_mse_weight: float,
    cumulative_bce_weight: float,
    pairwise_margin_weight: float,
    pairwise_margin: float,
) -> tuple[Tensor, int]:
    """
    compute ordinal/counting losses on single-digit spec field values.

    multi-digit values still get ordinary/direct field ce when configured; this
    loss intentionally only compares scalar candidates that are single tokens.
    """
    total_loss = logits_BLV.sum() * 0.0
    total_examples = 0
    sequence_lengths_B = attention_mask_BL.sum(dim=1)
    row_mask_B = torch.ones(input_ids_BL.size(0), device=input_ids_BL.device, dtype=torch.bool)
    if direct_prompts_only:
        row_mask_B = prompt_lengths_B >= sequence_lengths_B

    value_tokens_BL = input_ids_BL[:, 1:]
    right_after_value_BL = torch.zeros_like(value_tokens_BL, dtype=torch.bool)
    if input_ids_BL.size(1) > 2:
        right_after_value_BL[:, :-1] = input_ids_BL[:, 2:] == right_paren_token_id

    for field_name in fields:
        field_token_id = field_token_ids.get(field_name)
        if field_token_id is None:
            continue

        candidate_values = [value for value in values_by_field.get(field_name, []) if value in digit_token_ids]
        if not candidate_values:
            continue

        candidate_values_C = torch.tensor(candidate_values, device=input_ids_BL.device, dtype=torch.long)
        candidate_token_ids_C = torch.tensor(
            [digit_token_ids[value] for value in candidate_values],
            device=input_ids_BL.device,
            dtype=input_ids_BL.dtype,
        )

        field_positions_BL = input_ids_BL[:, :-1] == field_token_id
        valid_BL = (
            field_positions_BL
            & right_after_value_BL
            & torch.isin(value_tokens_BL, candidate_token_ids_C)
            & attention_mask_BL[:, 1:].bool()
            & row_mask_B[:, None]
        )
        if not valid_BL.any():
            continue

        batch_indices_N, label_positions_N = torch.nonzero(valid_BL, as_tuple=True)
        candidate_logits_NC = logits_BLV[batch_indices_N, label_positions_N][:, candidate_token_ids_C]
        target_token_ids_N = value_tokens_BL[batch_indices_N, label_positions_N]
        target_indices_N = (target_token_ids_N[:, None] == candidate_token_ids_C[None, :]).to(torch.long).argmax(dim=1)

        total_loss = total_loss + _compute_field_numeric_aux_losses(
            candidate_logits_NC=candidate_logits_NC,
            target_indices_N=target_indices_N,
            candidate_values_C=candidate_values_C,
            categorical_ce_weight=categorical_ce_weight,
            soft_ordinal_ce_weight=soft_ordinal_ce_weight,
            soft_ordinal_tau=soft_ordinal_tau,
            expected_value_mse_weight=expected_value_mse_weight,
            cumulative_bce_weight=cumulative_bce_weight,
            pairwise_margin_weight=pairwise_margin_weight,
            pairwise_margin=pairwise_margin,
        )
        total_examples += int(batch_indices_N.numel())

    return total_loss, total_examples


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

    loss = _cross_entropy_or_zero(logits_BLV, labels_BL)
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
    spec_field_token_ids: dict[str, int] | None = None,
    digit_token_ids: dict[int, int] | None = None,
    right_paren_token_id: int | None = None,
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
    direct_spec_field_loss_accumulator: Tensor | None = None
    prompt_ce_loss_accumulator: Tensor | None = None
    route_prefix_ce_loss_accumulator: Tensor | None = None
    numeric_spec_field_aux_loss_accumulator: Tensor | None = None
    steps_since_last_log = 0
    direct_spec_field_tokens_since_last_log = 0
    prompt_ce_tokens_since_last_log = 0
    route_prefix_ce_tokens_since_last_log = 0
    numeric_spec_field_examples_since_last_log = 0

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
    direct_spec_field_tokens_this_step = 0
    prompt_ce_tokens_this_step = 0
    route_prefix_ce_tokens_this_step = 0
    numeric_spec_field_examples_this_step = 0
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

                direct_spec_field_loss = prompt_ce_loss = route_prefix_ce_loss = logits_BLV.sum() * 0.0
                numeric_spec_field_aux_loss = ce_loss = logits_BLV.sum() * 0.0
                direct_spec_field_label_count = 0
                prompt_ce_label_count = 0
                route_prefix_ce_label_count = 0
                numeric_spec_field_example_count = 0
                input_ids_BL = cast(Tensor, batch["input_ids"])
                attention_mask_BL = cast(Tensor, batch["attention_mask"])
                prompt_lengths_B = cast(Tensor, batch["prompt_lengths"])

                direct_config = config.direct_spec_field_ce
                if direct_config is not None and direct_config.enabled and direct_config.weight > 0:
                    if spec_field_token_ids is None or right_paren_token_id is None:
                        raise ValueError("direct spec-field ce is enabled but token ids were not provided.")
                    direct_spec_field_loss, direct_spec_field_label_count = compute_direct_spec_field_ce_loss(
                        logits_BLV=logits_BLV,
                        input_ids_BL=input_ids_BL,
                        attention_mask_BL=attention_mask_BL,
                        prompt_lengths_B=prompt_lengths_B,
                        field_token_ids={spec_field_token_ids[field] for field in direct_config.fields},
                        right_paren_token_id=right_paren_token_id,
                        direct_prompts_only=direct_config.direct_prompts_only,
                    )

                prompt_ce_config = config.prompt_ce
                if prompt_ce_config is not None and prompt_ce_config.enabled and prompt_ce_config.weight > 0:
                    prompt_ce_loss, prompt_ce_label_count = compute_prompt_ce_loss(
                        logits_BLV=logits_BLV,
                        input_ids_BL=input_ids_BL,
                        attention_mask_BL=attention_mask_BL,
                        prompt_lengths_B=prompt_lengths_B,
                        pad_token_id=pad_token_id,
                        include_direct_prompts=prompt_ce_config.include_direct_prompts,
                        include_route_delimiter=prompt_ce_config.include_route_delimiter,
                    )

                route_prefix_ce_config = config.route_prefix_ce
                if (
                    route_prefix_ce_config is not None
                    and route_prefix_ce_config.enabled
                    and route_prefix_ce_config.weight > 0
                ):
                    route_prefix_ce_loss, route_prefix_ce_label_count = compute_route_prefix_ce_loss(
                        logits_BLV=logits_BLV,
                        input_ids_BL=input_ids_BL,
                        attention_mask_BL=attention_mask_BL,
                        prompt_lengths_B=prompt_lengths_B,
                        pad_token_id=pad_token_id,
                        n_tokens=route_prefix_ce_config.n_tokens,
                    )

                numeric_aux_config = config.numeric_spec_field_aux
                numeric_aux_enabled = (
                    numeric_aux_config is not None
                    and numeric_aux_config.enabled
                    and (
                        numeric_aux_config.categorical_ce_weight > 0
                        or numeric_aux_config.soft_ordinal_ce_weight > 0
                        or numeric_aux_config.expected_value_mse_weight > 0
                        or numeric_aux_config.cumulative_bce_weight > 0
                        or numeric_aux_config.pairwise_margin_weight > 0
                    )
                )
                if numeric_aux_enabled:
                    assert numeric_aux_config is not None
                    if spec_field_token_ids is None or digit_token_ids is None or right_paren_token_id is None:
                        raise ValueError("numeric spec-field aux is enabled but token ids were not provided.")
                    numeric_spec_field_aux_loss, numeric_spec_field_example_count = compute_numeric_spec_field_aux_loss(
                        logits_BLV=logits_BLV,
                        input_ids_BL=input_ids_BL,
                        attention_mask_BL=attention_mask_BL,
                        prompt_lengths_B=prompt_lengths_B,
                        field_token_ids=spec_field_token_ids,
                        digit_token_ids=digit_token_ids,
                        right_paren_token_id=right_paren_token_id,
                        fields=list(numeric_aux_config.fields),
                        values_by_field=numeric_aux_config.values_by_field,
                        direct_prompts_only=numeric_aux_config.direct_prompts_only,
                        categorical_ce_weight=numeric_aux_config.categorical_ce_weight,
                        soft_ordinal_ce_weight=numeric_aux_config.soft_ordinal_ce_weight,
                        soft_ordinal_tau=numeric_aux_config.soft_ordinal_tau,
                        expected_value_mse_weight=numeric_aux_config.expected_value_mse_weight,
                        cumulative_bce_weight=numeric_aux_config.cumulative_bce_weight,
                        pairwise_margin_weight=numeric_aux_config.pairwise_margin_weight,
                        pairwise_margin=numeric_aux_config.pairwise_margin,
                    )

                if (
                    not (labels_BL != -100).any()
                    and direct_spec_field_label_count == 0
                    and prompt_ce_label_count == 0
                    and route_prefix_ce_label_count == 0
                    and numeric_spec_field_example_count == 0
                ):
                    # this is a dead batch, skip it.
                    continue
                ce_loss = _cross_entropy_or_zero(logits_BLV, labels_BL)
                aux_loss = _compute_moe_aux_loss(aux_outputs) if aux_outputs else ce_loss.new_zeros(())
                direct_loss_weight = (
                    direct_config.weight if direct_config is not None and direct_config.enabled else 0.0
                )
                prompt_loss_weight = (
                    prompt_ce_config.weight if prompt_ce_config is not None and prompt_ce_config.enabled else 0.0
                )
                route_prefix_loss_weight = (
                    route_prefix_ce_config.weight
                    if route_prefix_ce_config is not None and route_prefix_ce_config.enabled
                    else 0.0
                )
                loss = (
                    ce_loss
                    + aux_loss * config.optimizer.aux_loss_weight
                    + direct_spec_field_loss * direct_loss_weight
                    + prompt_ce_loss * prompt_loss_weight
                    + route_prefix_ce_loss * route_prefix_loss_weight
                    + numeric_spec_field_aux_loss
                )

            accelerator.backward(loss)

            ce_loss_for_log = ce_loss.detach() / config.gradient_accumulation_steps
            aux_loss_for_log = aux_loss.detach() / config.gradient_accumulation_steps
            direct_spec_field_loss_for_log = direct_spec_field_loss.detach() / config.gradient_accumulation_steps
            prompt_ce_loss_for_log = prompt_ce_loss.detach() / config.gradient_accumulation_steps
            route_prefix_ce_loss_for_log = route_prefix_ce_loss.detach() / config.gradient_accumulation_steps
            numeric_spec_field_aux_loss_for_log = (
                numeric_spec_field_aux_loss.detach() / config.gradient_accumulation_steps
            )
            loss_accumulator = ce_loss_for_log if loss_accumulator is None else loss_accumulator + ce_loss_for_log
            aux_loss_accumulator = (
                aux_loss_for_log if aux_loss_accumulator is None else aux_loss_accumulator + aux_loss_for_log
            )
            direct_spec_field_loss_accumulator = (
                direct_spec_field_loss_for_log
                if direct_spec_field_loss_accumulator is None
                else direct_spec_field_loss_accumulator + direct_spec_field_loss_for_log
            )
            prompt_ce_loss_accumulator = (
                prompt_ce_loss_for_log
                if prompt_ce_loss_accumulator is None
                else prompt_ce_loss_accumulator + prompt_ce_loss_for_log
            )
            route_prefix_ce_loss_accumulator = (
                route_prefix_ce_loss_for_log
                if route_prefix_ce_loss_accumulator is None
                else route_prefix_ce_loss_accumulator + route_prefix_ce_loss_for_log
            )
            numeric_spec_field_aux_loss_accumulator = (
                numeric_spec_field_aux_loss_for_log
                if numeric_spec_field_aux_loss_accumulator is None
                else numeric_spec_field_aux_loss_accumulator + numeric_spec_field_aux_loss_for_log
            )
            routes_this_step += batch["input_ids"].size(0)
            direct_spec_field_tokens_this_step += direct_spec_field_label_count
            prompt_ce_tokens_this_step += prompt_ce_label_count
            route_prefix_ce_tokens_this_step += route_prefix_ce_label_count
            numeric_spec_field_examples_this_step += numeric_spec_field_example_count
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
            direct_spec_field_tokens_tensor = torch.tensor(
                direct_spec_field_tokens_this_step, device=accelerator.device, dtype=torch.long
            )
            prompt_ce_tokens_tensor = torch.tensor(
                prompt_ce_tokens_this_step, device=accelerator.device, dtype=torch.long
            )
            route_prefix_ce_tokens_tensor = torch.tensor(
                route_prefix_ce_tokens_this_step, device=accelerator.device, dtype=torch.long
            )
            numeric_spec_field_examples_tensor = torch.tensor(
                numeric_spec_field_examples_this_step, device=accelerator.device, dtype=torch.long
            )
            total_routes_this_step = int(accelerator.reduce(routes_this_step_tensor, reduction="sum").item())
            total_tokens_this_step = int(accelerator.reduce(tokens_this_step_tensor, reduction="sum").item())
            total_direct_spec_field_tokens_this_step = int(
                accelerator.reduce(direct_spec_field_tokens_tensor, reduction="sum").item()
            )
            total_prompt_ce_tokens_this_step = int(accelerator.reduce(prompt_ce_tokens_tensor, reduction="sum").item())
            total_route_prefix_ce_tokens_this_step = int(
                accelerator.reduce(route_prefix_ce_tokens_tensor, reduction="sum").item()
            )
            total_numeric_spec_field_examples_this_step = int(
                accelerator.reduce(numeric_spec_field_examples_tensor, reduction="sum").item()
            )

            training_state.routes_processed += total_routes_this_step
            training_state.tokens_processed += total_tokens_this_step
            flops_per_token = 6 * n_params
            training_state.flops_processed += int(flops_per_token * total_tokens_this_step)
            direct_spec_field_tokens_since_last_log += total_direct_spec_field_tokens_this_step
            prompt_ce_tokens_since_last_log += total_prompt_ce_tokens_this_step
            route_prefix_ce_tokens_since_last_log += total_route_prefix_ce_tokens_this_step
            numeric_spec_field_examples_since_last_log += total_numeric_spec_field_examples_this_step

            # 4. RESET THE ACCUMULATORS for the next global step
            routes_this_step = 0
            tokens_this_step = 0
            direct_spec_field_tokens_this_step = 0
            prompt_ce_tokens_this_step = 0
            route_prefix_ce_tokens_this_step = 0
            numeric_spec_field_examples_this_step = 0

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
                avg_direct_spec_field_loss = (
                    (direct_spec_field_loss_accumulator / max(1, steps_since_last_log)).item()
                    if direct_spec_field_loss_accumulator is not None
                    else 0.0
                )
                avg_prompt_ce_loss = (
                    (prompt_ce_loss_accumulator / max(1, steps_since_last_log)).item()
                    if prompt_ce_loss_accumulator is not None
                    else 0.0
                )
                avg_route_prefix_ce_loss = (
                    (route_prefix_ce_loss_accumulator / max(1, steps_since_last_log)).item()
                    if route_prefix_ce_loss_accumulator is not None
                    else 0.0
                )
                avg_numeric_spec_field_aux_loss = (
                    (numeric_spec_field_aux_loss_accumulator / max(1, steps_since_last_log)).item()
                    if numeric_spec_field_aux_loss_accumulator is not None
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
                if config.direct_spec_field_ce is not None and config.direct_spec_field_ce.enabled:
                    logs["train_direct_spec_field_ce_loss"] = avg_direct_spec_field_loss
                    logs["train_direct_spec_field_ce_tokens"] = direct_spec_field_tokens_since_last_log
                if config.prompt_ce is not None and config.prompt_ce.enabled:
                    logs["train_prompt_ce_loss"] = avg_prompt_ce_loss
                    logs["train_prompt_ce_tokens"] = prompt_ce_tokens_since_last_log
                if config.route_prefix_ce is not None and config.route_prefix_ce.enabled:
                    logs["train_route_prefix_ce_loss"] = avg_route_prefix_ce_loss
                    logs["train_route_prefix_ce_tokens"] = route_prefix_ce_tokens_since_last_log
                if config.numeric_spec_field_aux is not None and config.numeric_spec_field_aux.enabled:
                    logs["train_numeric_spec_field_aux_loss"] = avg_numeric_spec_field_aux_loss
                    logs["train_numeric_spec_field_aux_examples"] = numeric_spec_field_examples_since_last_log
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
                direct_spec_field_loss_accumulator = None
                prompt_ce_loss_accumulator = None
                route_prefix_ce_loss_accumulator = None
                numeric_spec_field_aux_loss_accumulator = None
                steps_since_last_log = 0
                direct_spec_field_tokens_since_last_log = 0
                prompt_ce_tokens_since_last_log = 0
                route_prefix_ce_tokens_since_last_log = 0
                numeric_spec_field_examples_since_last_log = 0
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
