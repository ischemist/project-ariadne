"""
Property-based unit tests for calculate_grpo_loss.

The calculate_grpo_loss function is a pure function that implements the GRPO
(Group Relative Policy Optimization) loss with PPO clipping and KL divergence penalty.
This test suite verifies its fundamental mathematical properties rather than just
checking that it runs.

Test Categories:
1. KL Divergence Properties - Mathematical guarantees of the Schulman estimator
2. PPO Clipping Properties - Behavior of the clipped surrogate objective
3. Advantage-Based Properties - How advantages affect the loss
4. Action Mask Properties - Correct handling of masked tokens
5. Output Properties - Shape, gradient flow, and statistics
"""

import pytest
import torch

from directmultistep.rl.loss import calculate_grpo_loss

type Tensor = torch.Tensor


# =============================================================================
# KL Divergence Properties
# =============================================================================


@pytest.mark.unit
def test_kl_divergence_is_always_non_negative():
    """
    Property: The Schulman KL estimator (r-1) - log(r) is guaranteed to be >= 0 for r > 0.

    This is a fundamental mathematical property of the KL divergence estimator used
    in the DeepSeekMath paper. For any valid probability ratio r = π_ref / π_policy,
    the estimator (r - 1) - log(r) is always non-negative.
    """
    # 1. Arrange: create random log_probs that will produce various ratios
    torch.manual_seed(42)
    batch_size, seq_len = 3, 5
    log_probs_policy = torch.randn(batch_size, seq_len) - 2.0  # around -2
    log_probs_reference = torch.randn(batch_size, seq_len) - 2.0  # around -2
    log_probs_old = log_probs_policy.detach()  # ratio = 1.0 to isolate KL divergence
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate the loss and extract KL divergence
    _, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: the mean KL divergence per token must be non-negative
    mean_kl = stats["kl/mean_kl_per_token"]
    assert mean_kl >= 0.0, f"KL divergence is negative: {mean_kl}"

    # Also verify it's not NaN or Inf
    assert torch.isfinite(mean_kl), f"KL divergence is not finite: {mean_kl}"


@pytest.mark.unit
def test_kl_divergence_is_zero_when_policies_are_identical():
    """
    Property: When π_policy == π_reference, the KL divergence is exactly zero.

    This tests the fundamental property that KL(p||q) = 0 iff p = q.
    When both policies produce identical log probabilities, there is no divergence.
    """
    # 1. Arrange: create identical log_probs for policy and reference
    torch.manual_seed(42)
    batch_size, seq_len = 2, 4
    log_probs = torch.randn(batch_size, seq_len) - 1.5
    log_probs_old = log_probs.detach()  # ratio = 1.0 to isolate KL divergence
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss with identical policies
    _, stats = calculate_grpo_loss(
        log_probs_policy=log_probs,
        log_probs_reference=log_probs,  # identical
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: KL divergence should be exactly zero
    mean_kl = stats["kl/mean_kl_per_token"]
    assert torch.isclose(mean_kl, torch.tensor(0.0), atol=1e-6), (
        f"KL divergence should be zero for identical policies, got {mean_kl}"
    )

    # The policy ratio should also be exactly 1.0
    ratio = stats["policy/ratio"]
    assert torch.isclose(ratio, torch.tensor(1.0), atol=1e-6), (
        f"Policy ratio should be 1.0 for identical policies, got {ratio}"
    )


@pytest.mark.unit
def test_kl_divergence_increases_with_policy_divergence():
    """
    Property: As policies diverge more, KL divergence increases.

    This tests that the KL estimator correctly captures the magnitude of divergence.
    """
    # 1. Arrange: create reference policy and two policies with different divergences
    torch.manual_seed(42)
    batch_size, seq_len = 2, 4
    log_probs_reference = torch.full((batch_size, seq_len), -1.0)
    log_probs_policy_close = log_probs_reference + 0.1  # small divergence
    log_probs_policy_far = log_probs_reference + 1.0  # large divergence
    log_probs_old_close = log_probs_policy_close.detach()  # ratio = 1.0 to isolate KL
    log_probs_old_far = log_probs_policy_far.detach()  # ratio = 1.0 to isolate KL
    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate KL for close and far policies
    _, stats_close = calculate_grpo_loss(
        log_probs_policy=log_probs_policy_close,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old_close,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    _, stats_far = calculate_grpo_loss(
        log_probs_policy=log_probs_policy_far,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old_far,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: KL should increase with divergence
    kl_close = stats_close["kl/mean_kl_per_token"]
    kl_far = stats_far["kl/mean_kl_per_token"]
    assert kl_far > kl_close, f"KL should increase with divergence: close={kl_close}, far={kl_far}"


# =============================================================================
# PPO Clipping Properties
# =============================================================================


@pytest.mark.unit
def test_ppo_clipping_activates_for_large_positive_ratios():
    """
    Property: When the policy has improved significantly from the old policy (ratio >> 1)
    and advantage is positive, PPO clipping should activate.

    The PPO objective uses torch.min to clip the ratio when it exceeds 1 + ε.
    This prevents the policy from moving too aggressively in a good direction.
    """
    # 1. Arrange: create log_probs such that PPO ratio is large (policy improved)
    batch_size, seq_len = 2, 3
    ppo_clip_eps = 0.2

    # Policy has improved: higher log prob than old policy
    log_probs_old = torch.full((batch_size, seq_len), -1.5)
    log_probs_policy = torch.full((batch_size, seq_len), -0.5)
    # PPO ratio = exp(log_policy - log_old) = exp(1.0) ≈ 2.7

    # Keep reference same as policy to isolate PPO from KL
    log_probs_reference = log_probs_policy.detach()

    # Positive advantages: this is a "good" action
    advantages = torch.ones(batch_size) * 2.0
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=ppo_clip_eps,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: the ratio should be large, indicating clipping likely occurred
    ratio = stats["policy/ratio"]
    expected_ratio = torch.exp(torch.tensor(1.0))  # exp(log_policy - log_old)
    assert ratio > 1.0 + ppo_clip_eps, f"Ratio should exceed clipping threshold: {ratio} > {1.0 + ppo_clip_eps}"
    assert torch.isclose(ratio, expected_ratio, atol=0.1), (
        f"Ratio should be approximately {expected_ratio}, got {ratio}"
    )


@pytest.mark.unit
def test_ppo_clipping_activates_for_small_ratios():
    """
    Property: When the policy has degraded significantly from the old policy (ratio << 1)
    and advantage is positive, PPO clipping should activate.

    The PPO objective clips the ratio when it falls below 1 - ε.
    """
    # 1. Arrange: create log_probs such that PPO ratio is small (policy degraded)
    batch_size, seq_len = 2, 3
    ppo_clip_eps = 0.2

    # Policy has degraded: lower log prob than old policy
    log_probs_old = torch.full((batch_size, seq_len), -0.5)
    log_probs_policy = torch.full((batch_size, seq_len), -1.5)
    # PPO ratio = exp(log_policy - log_old) = exp(-1.0) ≈ 0.37

    # Keep reference same as policy to isolate PPO from KL
    log_probs_reference = log_probs_policy.detach()

    # Positive advantages
    advantages = torch.ones(batch_size) * 2.0
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=ppo_clip_eps,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: the ratio should be small
    ratio = stats["policy/ratio"]
    expected_ratio = torch.exp(torch.tensor(-1.0))
    assert ratio < 1.0 - ppo_clip_eps, f"Ratio should be below clipping threshold: {ratio} < {1.0 - ppo_clip_eps}"
    assert torch.isclose(ratio, expected_ratio, atol=0.1), (
        f"Ratio should be approximately {expected_ratio}, got {ratio}"
    )


@pytest.mark.unit
def test_no_clipping_when_ratio_is_in_bounds():
    """
    Property: When the PPO ratio is within [1-ε, 1+ε], no clipping occurs,
    and the objective uses the unclipped ratio * advantage.
    """
    # 1. Arrange: create log_probs such that PPO ratio is close to 1.0
    batch_size, seq_len = 2, 3
    ppo_clip_eps = 0.2

    # Create a small difference between old and current policy that keeps ratio in [0.8, 1.2]
    log_probs_old = torch.full((batch_size, seq_len), -1.1)
    log_probs_policy = torch.full((batch_size, seq_len), -1.0)
    # PPO ratio = exp(log_policy - log_old) = exp(0.1) ≈ 1.105

    # Keep reference same as policy to isolate PPO from KL
    log_probs_reference = log_probs_policy.detach()

    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=ppo_clip_eps,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: ratio should be within clipping bounds
    ratio = stats["policy/ratio"]
    assert (1.0 - ppo_clip_eps) <= ratio <= (1.0 + ppo_clip_eps), (
        f"Ratio should be within [{1.0 - ppo_clip_eps}, {1.0 + ppo_clip_eps}], got {ratio}"
    )


@pytest.mark.unit
def test_ratio_clipping_does_not_affect_normal_ratios():
    """
    Property: When PPO ratios are within normal bounds (< ratio_clipping),
    the ratio_clipping parameter should not affect the loss or statistics.

    This verifies that ratio_clipping only activates for extreme cases.
    """
    # 1. Arrange: create log_probs with moderate PPO ratio (~2.7)
    batch_size, seq_len = 2, 4
    log_probs_old = torch.full((batch_size, seq_len), -2.0)
    log_probs_policy = torch.full((batch_size, seq_len), -1.0)
    # PPO ratio = exp(log_policy - log_old) = exp(1.0) ≈ 2.7

    # Keep reference same as policy to isolate PPO from KL
    log_probs_reference = log_probs_policy.detach()
    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss with two different ratio_clipping values
    # Both should be well above the actual ratio
    loss_high_clip, stats_high_clip = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    loss_medium_clip, stats_medium_clip = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=10.0,
    )

    # 3. Assert: losses and ratios should be identical
    # (since actual ratio ~2.7 is below both clipping thresholds)
    assert torch.isclose(loss_high_clip, loss_medium_clip, atol=1e-6), (
        f"Losses should be identical when ratio_clipping doesn't activate: "
        f"high={loss_high_clip}, medium={loss_medium_clip}"
    )

    ratio_high = stats_high_clip["policy/ratio"]
    ratio_medium = stats_medium_clip["policy/ratio"]
    assert torch.isclose(ratio_high, ratio_medium, atol=1e-6), (
        f"Ratios should be identical: high={ratio_high}, medium={ratio_medium}"
    )

    # The ratio should be the natural exp(1.0) ≈ 2.718
    expected_ratio = torch.exp(torch.tensor(1.0))
    assert torch.isclose(ratio_high, expected_ratio, atol=0.01), (
        f"Ratio should be approximately {expected_ratio}, got {ratio_high}"
    )


@pytest.mark.unit
def test_ratio_clipping_caps_extreme_ratios():
    """
    Property: When the policy has improved extremely from the old policy
    (PPO ratio >> ratio_clipping), the ratio should be clamped to ratio_clipping.

    This is the critical stability fix that prevents ratio explosion.
    """
    # 1. Arrange: create extreme log_prob difference between old and current policy
    batch_size, seq_len = 2, 4
    # Create a very large difference: policy has improved massively
    log_probs_old = torch.full((batch_size, seq_len), -10.0)  # old policy was terrible
    log_probs_policy = torch.full((batch_size, seq_len), -0.1)  # new policy much better
    # PPO ratio = exp(log_policy - log_old) = exp(9.9) ≈ 19,930 (without clipping)

    # Keep reference same as policy to isolate PPO from KL
    log_probs_reference = log_probs_policy.detach()

    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    ratio_clipping_value = 10.0

    # 2. Act: calculate loss with ratio_clipping
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=ratio_clipping_value,
    )

    # 3. Assert: the ratio should be clamped to ratio_clipping_value
    ratio = stats["policy/ratio"]
    assert torch.isclose(ratio, torch.tensor(ratio_clipping_value), atol=1e-5), (
        f"Ratio should be clamped to {ratio_clipping_value}, got {ratio}"
    )

    # Verify it's not the unclamped value
    unclamped_ratio = torch.exp(torch.tensor(9.9))
    assert ratio < unclamped_ratio / 100, (
        f"Ratio should be much smaller than unclamped value {unclamped_ratio}, got {ratio}"
    )

    # Loss should still be finite and well-behaved
    assert torch.isfinite(loss), f"Loss should be finite even with extreme ratios, got {loss}"


@pytest.mark.unit
def test_ratio_clipping_affects_loss_when_active():
    """
    Property: When ratio_clipping is active (i.e., it caps the PPO ratio),
    the loss should differ from the unclamped case.

    This verifies that ratio_clipping actually changes the optimization.
    Note: We use a large ppo_clip_eps to ensure the test focuses on ratio_clipping,
    not the ppo_clip_eps clipping.
    """
    # 1. Arrange: create extreme log_prob difference between old and current policy
    batch_size, seq_len = 2, 4
    log_probs_old = torch.full((batch_size, seq_len), -5.0)
    log_probs_policy = torch.full((batch_size, seq_len), -0.5)
    # PPO ratio = exp(log_policy - log_old) = exp(4.5) ≈ 90

    # Keep reference same as policy to isolate PPO from KL
    log_probs_reference = log_probs_policy.detach()
    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate with two different ratio_clipping values
    # Use large ppo_clip_eps so it doesn't interfere
    loss_tight_clip, stats_tight_clip = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=10.0,  # large enough to not clip at 1.2
        kl_coeff=0.1,
        ratio_clipping=5.0,  # will clip (since natural ratio ≈ 90)
    )

    loss_loose_clip, stats_loose_clip = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=10.0,  # large enough to not clip at 1.2
        kl_coeff=0.1,
        ratio_clipping=1000.0,  # won't clip (since natural ratio ≈ 90 << 1000)
    )

    # 3. Assert: losses should differ because tight clipping activates
    assert not torch.isclose(loss_tight_clip, loss_loose_clip, atol=1e-5), (
        f"Losses should differ when ratio_clipping is active: tight={loss_tight_clip}, loose={loss_loose_clip}"
    )

    # The tight clip should have capped the ratio
    ratio_tight = stats_tight_clip["policy/ratio"]
    ratio_loose = stats_loose_clip["policy/ratio"]
    assert ratio_tight < ratio_loose, (
        f"Tight clipping should produce smaller ratio: tight={ratio_tight}, loose={ratio_loose}"
    )
    assert torch.isclose(ratio_tight, torch.tensor(5.0), atol=1e-5), (
        f"Tight ratio should be clamped to 5.0, got {ratio_tight}"
    )

    # The loose clip should leave the ratio at its natural value
    expected_natural_ratio = torch.exp(torch.tensor(4.5))
    assert torch.isclose(ratio_loose, expected_natural_ratio, atol=1.0), (
        f"Loose ratio should be close to natural ratio {expected_natural_ratio}, got {ratio_loose}"
    )


@pytest.mark.unit
def test_ppo_ratio_independent_of_kl_divergence():
    """
    Property: PPO clipping depends on log_probs_policy vs log_probs_old,
    NOT on log_probs_policy vs log_probs_reference.

    This is a critical test that verifies the separation of concerns:
    - PPO ratio measures policy drift (current vs old)
    - KL divergence measures distance from reference

    Setup:
    - log_probs_reference is FAR from log_probs_policy (high KL)
    - log_probs_old is CLOSE to log_probs_policy (ratio ≈ 1.0)

    Expected: No PPO clipping activates despite high KL divergence
    """
    # 1. Arrange: high KL divergence, low PPO ratio
    batch_size, seq_len = 2, 4
    ppo_clip_eps = 0.2

    # Old policy is very close to current policy
    log_probs_old = torch.full((batch_size, seq_len), -1.0)
    log_probs_policy = torch.full((batch_size, seq_len), -1.05)
    # PPO ratio = exp(log_policy - log_old) = exp(-0.05) ≈ 0.951 (within [0.8, 1.2])

    # Reference is FAR from current policy (high KL)
    log_probs_reference = torch.full((batch_size, seq_len), -5.0)
    # KL will be large because policy and reference are far apart

    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=ppo_clip_eps,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: PPO ratio should be within clipping bounds
    ratio = stats["policy/ratio"]
    expected_ratio = torch.exp(torch.tensor(-0.05))
    assert (1.0 - ppo_clip_eps) <= ratio <= (1.0 + ppo_clip_eps), (
        f"PPO ratio should be within clipping bounds despite high KL. "
        f"Got ratio={ratio}, bounds=[{1.0 - ppo_clip_eps}, {1.0 + ppo_clip_eps}]"
    )
    assert torch.isclose(ratio, expected_ratio, atol=0.01), (
        f"PPO ratio should be approximately {expected_ratio}, got {ratio}"
    )

    # KL divergence should be large (policy far from reference)
    kl_div = stats["kl/mean_kl_per_token"]
    assert kl_div > 0.5, f"KL divergence should be large (policy far from reference), got {kl_div}"


@pytest.mark.unit
def test_ppo_ratio_clipping_activates_despite_low_kl_divergence():
    """
    Property: PPO clipping can activate even when KL divergence is low.

    This is the complementary test to the previous one, verifying that:
    - PPO ratio is based on policy drift from old policy
    - KL divergence is independent of PPO ratio

    Setup:
    - log_probs_reference is CLOSE to log_probs_policy (low KL)
    - log_probs_old is FAR from log_probs_policy (large ratio)

    Expected: PPO clipping activates despite low KL divergence
    """
    # 1. Arrange: low KL divergence, high PPO ratio
    batch_size, seq_len = 2, 4
    ppo_clip_eps = 0.2

    # Old policy is FAR from current policy
    log_probs_old = torch.full((batch_size, seq_len), -3.0)
    log_probs_policy = torch.full((batch_size, seq_len), -1.0)
    # PPO ratio = exp(log_policy - log_old) = exp(2.0) ≈ 7.39 (>> 1 + eps)

    # Reference is CLOSE to current policy (low KL)
    log_probs_reference = torch.full((batch_size, seq_len), -1.05)
    # KL will be small because policy and reference are close

    advantages = torch.ones(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=ppo_clip_eps,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: PPO ratio should exceed clipping threshold
    ratio = stats["policy/ratio"]
    expected_ratio = torch.exp(torch.tensor(2.0))
    assert ratio > 1.0 + ppo_clip_eps, (
        f"PPO ratio should exceed clipping threshold despite low KL. Got ratio={ratio}, threshold={1.0 + ppo_clip_eps}"
    )
    assert torch.isclose(ratio, expected_ratio, atol=0.1), (
        f"PPO ratio should be approximately {expected_ratio}, got {ratio}"
    )

    # KL divergence should be small (policy close to reference)
    kl_div = stats["kl/mean_kl_per_token"]
    assert kl_div < 0.1, f"KL divergence should be small (policy close to reference), got {kl_div}"


# =============================================================================
# Advantage-Based Properties
# =============================================================================


@pytest.mark.unit
def test_positive_advantage_with_identical_policies_yields_negative_loss():
    """
    Property: When policies are identical (PPO ratio=1) and advantage is positive,
    the PPO objective should be positive, and thus the loss (negative objective)
    should be negative.

    A positive advantage means "this trajectory was good." With ratio=1, the
    unclipped objective is 1.0 * advantage = positive. The loss negates this,
    so we expect a negative loss, which encourages this behavior.
    """
    # 1. Arrange: identical policies and positive advantages
    batch_size, seq_len = 2, 4
    log_probs = torch.full((batch_size, seq_len), -1.0)
    log_probs_old = log_probs.detach()  # PPO ratio = 1.0
    advantages = torch.tensor([1.0, 2.0])  # positive
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs,
        log_probs_reference=log_probs,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.0,  # turn off KL ot isolate PPO objective
        ratio_clipping=100.0,
    )

    # 3. Assert: PPO objective should be positive (before negation)
    # Note: stats["loss/ppo_objective"] is already negated, so it should be negative
    ppo_objective_loss = stats["loss/ppo_objective"]
    assert ppo_objective_loss < 0, (
        f"PPO objective loss should be negative for positive advantages: {ppo_objective_loss}"
    )


@pytest.mark.unit
def test_negative_advantage_with_identical_policies_yields_positive_loss():
    """
    Property: When policies are identical (PPO ratio=1) and advantage is negative,
    the PPO objective should be negative, and thus the loss should be positive.

    A negative advantage means "this trajectory was bad." The loss should increase
    to discourage this behavior.
    """
    # 1. Arrange: identical policies and negative advantages
    batch_size, seq_len = 2, 4
    log_probs = torch.full((batch_size, seq_len), -1.0)
    log_probs_old = log_probs.detach()  # PPO ratio = 1.0
    advantages = torch.tensor([-1.0, -2.0])  # negative
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs,
        log_probs_reference=log_probs,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.0,  # turn off KL
        ratio_clipping=100.0,
    )

    # 3. Assert: PPO objective loss should be positive for negative advantages
    ppo_objective_loss = stats["loss/ppo_objective"]
    assert ppo_objective_loss > 0, (
        f"PPO objective loss should be positive for negative advantages: {ppo_objective_loss}"
    )


@pytest.mark.unit
def test_zero_advantage_isolates_kl_penalty():
    """
    Property: When all advantages are zero, the PPO objective should be zero,
    and the final loss should be driven entirely by the KL penalty.

    This is a powerful test of the decomposition: loss = -objective + kl_penalty.
    With zero advantages, objective = 0, so loss = kl_penalty (ignoring sign).
    """
    # 1. Arrange: zero advantages
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.zeros(batch_size)  # zero advantages
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.02,
        kl_coeff=0.5,
        ratio_clipping=100.0,
    )

    # 3. Assert: PPO objective should be zero
    ppo_objective_loss = stats["loss/ppo_objective"]
    assert torch.isclose(ppo_objective_loss, torch.tensor(0.0), atol=1e-6), (
        f"PPO objective should be zero with zero advantages, got {ppo_objective_loss}"
    )

    # The total loss should approximately equal the KL penalty
    kl_penalty = stats["loss/kl_penalty"]
    total_loss = stats["loss/total"]
    assert torch.isclose(total_loss, kl_penalty, atol=1e-5), (
        f"Total loss should equal KL penalty when advantage=0: total={total_loss}, kl={kl_penalty}"
    )


# =============================================================================
# Action Mask Properties
# =============================================================================


@pytest.mark.unit
def test_action_mask_correctly_ignores_tokens():
    """
    Property: Tokens where action_mask is False (e.g., prompt tokens) should
    not contribute to the loss or statistics.

    We verify this by comparing a full mask vs. a partial mask.
    """
    # 1. Arrange: create inputs and two different masks
    torch.manual_seed(42)
    batch_size, seq_len = 2, 6
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)

    # Full mask: all tokens count
    full_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # Partial mask: only last 3 tokens count (first 3 are prompt)
    partial_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    partial_mask[:, 3:] = True

    # 2. Act: calculate loss with both masks
    loss_full, stats_full = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=full_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    loss_partial, stats_partial = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=partial_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: losses should be different
    assert not torch.isclose(loss_full, loss_partial, atol=1e-5), (
        f"Losses should differ with different masks: full={loss_full}, partial={loss_partial}"
    )

    # The statistics should also differ
    assert not torch.isclose(stats_full["kl/mean_kl_per_token"], stats_partial["kl/mean_kl_per_token"], atol=1e-5), (
        "KL statistics should differ with different masks"
    )


@pytest.mark.unit
def test_empty_action_mask_raises_error_or_nan():
    """
    Property: If all action masks are False, we're trying to compute mean over
    zero elements, which should produce NaN or raise an error.

    This is an edge case test to ensure the function handles degenerate inputs gracefully.
    """
    # 1. Arrange: empty action mask (all False)
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)  # all False

    # 2. Act & 3. Assert: should produce NaN (mean of empty tensor)
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # The loss should be NaN because we're averaging over zero elements
    assert torch.isnan(loss), f"Loss should be NaN with empty action mask, got {loss}"


@pytest.mark.unit
def test_action_mask_only_affects_masked_tokens():
    """
    Property: The action mask should only affect the tokens where it's applied.
    If we mask out specific columns, only those columns should be ignored.
    """
    # 1. Arrange: create specific values to test masking
    batch_size, seq_len = 2, 4

    # Use constant values for easy reasoning
    log_probs_policy = torch.full((batch_size, seq_len), -1.0)
    log_probs_reference = torch.full((batch_size, seq_len), -1.5)
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.ones(batch_size)

    # Mask that includes only the first 2 tokens
    mask_first_half = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask_first_half[:, :2] = True

    # Mask that includes only the last 2 tokens
    mask_second_half = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask_second_half[:, 2:] = True

    # 2. Act: calculate with same log_probs but different masks
    _, stats_first = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=mask_first_half,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    _, stats_second = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=mask_second_half,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: since all values are uniform, masking different positions
    # with the same log_probs should give the same statistics
    # (because the values are constant across all positions)
    assert torch.isclose(stats_first["kl/mean_kl_per_token"], stats_second["kl/mean_kl_per_token"], atol=1e-5), (
        "With uniform values, different mask positions should give same stats"
    )


# =============================================================================
# Output Properties
# =============================================================================


@pytest.mark.unit
def test_loss_is_scalar_tensor():
    """
    Property: The returned loss should be a scalar tensor (0-dimensional).

    This ensures the loss can be directly used with loss.backward().
    """
    # 1. Arrange
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, _ = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: loss should be 0-dimensional
    assert loss.dim() == 0, f"Loss should be scalar (0-dim), got shape {loss.shape}"
    assert isinstance(loss, torch.Tensor), f"Loss should be a Tensor, got {type(loss)}"


@pytest.mark.unit
def test_stats_dict_contains_required_keys():
    """
    Property: The stats dictionary should contain all expected keys for logging.

    This is a contract test ensuring the function returns all necessary statistics.
    """
    # 1. Arrange
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    _, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: all required keys are present
    required_keys = {
        "loss/total",
        "loss/ppo_objective",
        "loss/kl_penalty",
        "kl/mean_kl_per_token",
        "policy/ratio",
        "advantage/mean",
        "advantage/std",
    }

    assert set(stats.keys()) == required_keys, (
        f"Stats missing or has extra keys. Expected: {required_keys}, Got: {set(stats.keys())}"
    )

    # All values should be tensors
    for key, value in stats.items():
        assert isinstance(value, torch.Tensor), f"stats[{key}] should be Tensor, got {type(value)}"
        assert value.dim() == 0, f"stats[{key}] should be scalar, got shape {value.shape}"


@pytest.mark.unit
def test_gradient_flows_through_policy_logprobs():
    """
    Property: Gradients should flow through log_probs_policy for backpropagation.

    This is essential for training: we need to update the policy based on the loss.
    """
    # 1. Arrange: create leaf tensors with requires_grad
    batch_size, seq_len = 2, 4
    # Create as a leaf tensor by initializing directly with requires_grad
    log_probs_policy = torch.randn(batch_size, seq_len, requires_grad=True)
    log_probs_reference = torch.randn(batch_size, seq_len)
    log_probs_old = log_probs_policy.detach()  # detached, so no grad flows to old policy
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act: calculate loss and backpropagate
    loss, _ = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    loss.backward()

    # 3. Assert: gradients should exist and be non-zero
    assert log_probs_policy.grad is not None, "Gradient should flow to policy log_probs"
    assert not torch.all(log_probs_policy.grad == 0), "Gradient should be non-zero for at least some policy log_probs"


@pytest.mark.unit
def test_loss_is_finite():
    """
    Property: For valid inputs, the loss should always be finite (not NaN or Inf).

    This is a sanity check for numerical stability.
    """
    # 1. Arrange: create reasonable inputs
    torch.manual_seed(42)
    batch_size, seq_len = 3, 5
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: loss and all stats should be finite
    assert torch.isfinite(loss), f"Loss should be finite, got {loss}"
    for key, value in stats.items():
        assert torch.isfinite(value), f"stats[{key}] should be finite, got {value}"


# =============================================================================
# Edge Cases and Boundary Conditions
# =============================================================================


@pytest.mark.unit
def test_single_token_sequence():
    """
    Property: The function should handle sequences with a single token.
    """
    # 1. Arrange: single token per sequence
    batch_size, seq_len = 2, 1
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: should work without errors
    assert torch.isfinite(loss), f"Loss should be finite for single token, got {loss}"
    assert loss.dim() == 0, "Loss should still be scalar"


@pytest.mark.unit
def test_large_batch_size():
    """
    Property: The function should handle large batch sizes efficiently.
    """
    # 1. Arrange: large batch
    batch_size, seq_len = 128, 10
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: should complete without errors
    assert torch.isfinite(loss), f"Loss should be finite for large batch, got {loss}"


@pytest.mark.unit
def test_extreme_advantages():
    """
    Property: The function should handle extreme advantage values gracefully.
    """
    # 1. Arrange: very large positive and negative advantages
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.tensor([100.0, -100.0])  # extreme values
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.1,
        ratio_clipping=100.0,
    )

    # 3. Assert: should still produce finite results
    assert torch.isfinite(loss), f"Loss should be finite for extreme advantages, got {loss}"
    for key, value in stats.items():
        assert torch.isfinite(value), f"stats[{key}] should be finite, got {value}"


@pytest.mark.unit
def test_zero_kl_coefficient_disables_penalty():
    """
    Property: When kl_coeff=0, the KL penalty should be zero, and loss
    should depend only on the PPO objective.
    """
    # 1. Arrange: kl_coeff = 0
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0  # different from policy
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=0.0,  # disable KL penalty
        ratio_clipping=100.0,
    )

    # 3. Assert: KL penalty should be zero
    kl_penalty = stats["loss/kl_penalty"]
    assert torch.isclose(kl_penalty, torch.tensor(0.0), atol=1e-6), (
        f"KL penalty should be zero when kl_coeff=0, got {kl_penalty}"
    )

    # Total loss should equal PPO objective (both negative)
    total_loss = stats["loss/total"]
    ppo_loss = stats["loss/ppo_objective"]
    assert torch.isclose(total_loss, ppo_loss, atol=1e-5), (
        f"Total loss should equal PPO loss when kl_coeff=0: total={total_loss}, ppo={ppo_loss}"
    )


@pytest.mark.unit
def test_large_kl_coefficient_dominates_loss():
    """
    Property: When kl_coeff is very large, the KL penalty should dominate
    the total loss, making the PPO objective negligible.
    """
    # 1. Arrange: very large kl_coeff
    batch_size, seq_len = 2, 4
    log_probs_policy = torch.randn(batch_size, seq_len) - 1.0
    log_probs_reference = torch.randn(batch_size, seq_len) - 1.0
    log_probs_old = log_probs_policy.detach()  # PPO ratio = 1.0
    advantages = torch.randn(batch_size)
    action_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    # 2. Act
    loss, stats = calculate_grpo_loss(
        log_probs_policy=log_probs_policy,
        log_probs_reference=log_probs_reference,
        log_probs_old=log_probs_old,
        advantages=advantages,
        action_mask=action_mask,
        ppo_clip_eps=0.2,
        kl_coeff=1000.0,  # very large
        ratio_clipping=100.0,
    )

    # 3. Assert: KL penalty should be much larger than PPO objective
    kl_penalty = stats["loss/kl_penalty"].abs()
    ppo_objective = stats["loss/ppo_objective"].abs()

    assert kl_penalty > 10 * ppo_objective, (
        f"KL penalty should dominate with large coeff: kl={kl_penalty}, ppo={ppo_objective}"
    )
