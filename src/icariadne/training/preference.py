"""preference and risk losses for offline route-candidate experiments."""

import torch
import torch.nn.functional as F

type Tensor = torch.Tensor


def masked_sequence_log_probs(log_probs_BL: Tensor, action_mask_BL: Tensor) -> Tensor:
    """sum token log-probabilities over candidate route tokens."""
    action_mask_BL = action_mask_BL.to(device=log_probs_BL.device, dtype=torch.bool)
    return log_probs_BL.masked_fill(~action_mask_BL, 0.0).sum(dim=-1)


def pairwise_preference_loss(
    *,
    chosen_log_probs_B: Tensor,
    rejected_log_probs_B: Tensor,
    reference_chosen_log_probs_B: Tensor | None = None,
    reference_rejected_log_probs_B: Tensor | None = None,
    beta: float = 1.0,
    margin: float = 0.0,
    loss_type: str = "logsigmoid",
) -> Tensor:
    """
    rank chosen candidates above rejected candidates.

    with reference log-probs this is dpo-style; without them it is a direct
    contrastive ranking loss for offline root-candidate pairs.
    """
    chosen_advantage_B = chosen_log_probs_B
    rejected_advantage_B = rejected_log_probs_B
    if reference_chosen_log_probs_B is not None or reference_rejected_log_probs_B is not None:
        if reference_chosen_log_probs_B is None or reference_rejected_log_probs_B is None:
            raise ValueError("reference log-probs must be provided for both chosen and rejected candidates.")
        chosen_advantage_B = chosen_advantage_B - reference_chosen_log_probs_B.to(chosen_log_probs_B.device)
        rejected_advantage_B = rejected_advantage_B - reference_rejected_log_probs_B.to(rejected_log_probs_B.device)

    score_delta_B = beta * (chosen_advantage_B - rejected_advantage_B - margin)
    if loss_type == "logsigmoid":
        return -F.logsigmoid(score_delta_B).mean()
    if loss_type == "hinge":
        return F.relu(1.0 - score_delta_B).mean()
    raise ValueError(f"unknown preference loss_type: {loss_type}")


def grouped_minimum_risk_loss(
    *,
    candidate_log_probs_N: Tensor,
    rewards_N: Tensor,
    group_ids_N: Tensor,
    temperature: float = 1.0,
    baseline: str = "mean",
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    differentiable minimum-risk loss over candidate sets.

    candidates with the same group id compete under a softmax over sequence
    log-probabilities; the loss minimizes expected negative reward.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    device = candidate_log_probs_N.device
    rewards_N = rewards_N.to(device=device, dtype=candidate_log_probs_N.dtype)
    group_ids_N = group_ids_N.to(device=device)
    total_loss = candidate_log_probs_N.sum() * 0.0
    total_candidates = 0
    expected_rewards = []
    entropies = []

    for group_id in torch.unique(group_ids_N, sorted=True):
        group_mask_N = group_ids_N == group_id
        group_log_probs_K = candidate_log_probs_N[group_mask_N]
        group_rewards_K = rewards_N[group_mask_N]
        if group_log_probs_K.numel() == 0:
            continue

        centered_rewards_K = group_rewards_K
        if baseline == "mean":
            centered_rewards_K = group_rewards_K - group_rewards_K.mean()
        elif baseline == "none":
            centered_rewards_K = group_rewards_K
        else:
            raise ValueError(f"unknown minimum-risk baseline: {baseline}")

        probabilities_K = F.softmax(group_log_probs_K / temperature, dim=0)
        expected_reward = (probabilities_K * centered_rewards_K).sum()
        entropy = -(probabilities_K * torch.log(torch.clamp(probabilities_K, min=1e-8))).sum()
        total_loss = total_loss - expected_reward * group_log_probs_K.numel()
        total_candidates += int(group_log_probs_K.numel())
        expected_rewards.append(expected_reward.detach())
        entropies.append(entropy.detach())

    if total_candidates == 0:
        return candidate_log_probs_N.sum() * 0.0, {
            "risk/expected_reward": candidate_log_probs_N.new_zeros(()),
            "risk/policy_entropy": candidate_log_probs_N.new_zeros(()),
        }

    loss = total_loss / total_candidates
    stats = {
        "risk/expected_reward": torch.stack(expected_rewards).mean() if expected_rewards else loss.new_zeros(()),
        "risk/policy_entropy": torch.stack(entropies).mean() if entropies else loss.new_zeros(()),
    }
    return loss, stats
