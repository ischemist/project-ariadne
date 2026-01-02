import math

import torch

type Tensor = torch.Tensor


def calculate_grpo_loss(
    *,
    log_probs_policy: Tensor,
    log_probs_reference: Tensor,
    log_probs_old: Tensor,
    advantages: Tensor,
    action_mask: Tensor,
    ppo_clip_eps: float,
    kl_coeff: float,
    ratio_clipping: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    calculates the full grpo loss, including the clipped surrogate objective
    and the kl divergence penalty.

    args:
        log_probs_policy: log probabilities from the policy model. shape (N, L)
        log_probs_reference: log probabilities from the reference model. shape (N, L)
        advantages: per-trajectory advantages. shape (N,)
        action_mask: mask for generated (non-prompt, non-pad) tokens. shape (N, L)
        ppo_clip_eps: the epsilon for ppo clipping.
        kl_coeff: the beta coefficient for the kl penalty.

    returns:
        a tuple of (total_loss, stats_dict)
    """
    # ensure everything is on the same device and float32 for stable calculation
    device = log_probs_policy.device
    advantages = advantages.to(device=device, dtype=torch.float32)
    log_probs_policy = log_probs_policy.to(device=device, dtype=torch.float32)
    log_probs_reference = log_probs_reference.to(device=device, dtype=torch.float32)
    action_mask = action_mask.to(device=device)

    # 1. calculate ppo ratio (π_policy / π_reference) for the surrogate objective
    log_ratio_ppo = log_probs_policy - log_probs_old
    # this is a critical stability fix: prevent the ratio from exploding.
    log_ratio_ppo = torch.clamp(log_ratio_ppo, max=math.log(ratio_clipping))
    ratio_ppo = torch.exp(log_ratio_ppo)

    # 2. calculate the clipped surrogate objective (the ppo part)
    # advantage is per-trajectory, so we broadcast it to every token in the trajectory
    advantages_broadcast = advantages.unsqueeze(-1)
    unclipped_objective = ratio_ppo * advantages_broadcast

    clipped_ratio = torch.clamp(ratio_ppo, 1.0 - ppo_clip_eps, 1.0 + ppo_clip_eps)
    clipped_objective_term = clipped_ratio * advantages_broadcast

    # the objective is a pessimistic (lower) bound on the policy improvement.
    # torch.min correctly handles both positive and negative advantages:
    # - if advantage > 0, it clips the objective from getting too high.
    # - if advantage < 0, it selects the more negative value, allowing the full
    #   penalty for a bad action to be applied.
    surrogate_objective = torch.min(unclipped_objective, clipped_objective_term)

    # 3. --- KL DIVERGENCE PENALTY ---
    # calculate kl divergence using the unbiased estimator from Schulman (2020).
    # we compute KL(π_policy || π_reference), which penalizes the policy when it deviates from the reference.
    # this uses the ratio π_reference / π_policy.
    log_ratio_kl = log_probs_reference - log_probs_policy
    log_ratio_kl = torch.clamp(log_ratio_kl, min=-math.log(ratio_clipping), max=math.log(ratio_clipping))
    ratio_kl = torch.exp(log_ratio_kl)
    # the estimator formula for KL(p||q) with ratio r = p/q is: (r - 1) - log(r)
    kl_div_per_token = (ratio_kl - 1) - log_ratio_kl

    # 4. combine objective and kl penalty
    objective_with_kl = surrogate_objective - kl_coeff * kl_div_per_token

    # 5. apply the action mask and compute the mean loss
    # we only want to reinforce the tokens the model actually generated
    masked_objective = objective_with_kl[action_mask]
    total_loss = -masked_objective.mean()  # negate because we want to maximize the objective

    # 6. collect statistics for logging
    with torch.no_grad():
        stats = {
            "loss/total": total_loss,
            "loss/ppo_objective": -surrogate_objective[action_mask].mean(),
            "loss/kl_penalty": (kl_coeff * kl_div_per_token[action_mask]).mean(),
            "kl/mean_kl_per_token": kl_div_per_token[action_mask].mean(),
            "policy/ratio": ratio_ppo[action_mask].mean(),
            "advantage/mean": advantages.mean(),
            "advantage/std": advantages.std(),
        }

    return total_loss, stats
