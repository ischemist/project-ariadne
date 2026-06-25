import pytest
import torch

from icariadne.training.preference import grouped_minimum_risk_loss, masked_sequence_log_probs, pairwise_preference_loss


@pytest.mark.unit
def test_masked_sequence_log_probs_sums_only_action_tokens():
    log_probs = torch.tensor([[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]])
    action_mask = torch.tensor([[True, False, True], [False, True, True]])

    result = masked_sequence_log_probs(log_probs, action_mask)

    assert result.tolist() == pytest.approx([-4.0, -11.0])


@pytest.mark.unit
def test_pairwise_preference_loss_is_lower_when_chosen_is_better():
    good_loss = pairwise_preference_loss(
        chosen_log_probs_B=torch.tensor([-1.0, -2.0]),
        rejected_log_probs_B=torch.tensor([-5.0, -6.0]),
    )
    bad_loss = pairwise_preference_loss(
        chosen_log_probs_B=torch.tensor([-5.0, -6.0]),
        rejected_log_probs_B=torch.tensor([-1.0, -2.0]),
    )

    assert good_loss < bad_loss


@pytest.mark.unit
def test_pairwise_preference_loss_supports_reference_adjusted_dpo():
    loss = pairwise_preference_loss(
        chosen_log_probs_B=torch.tensor([-2.0]),
        rejected_log_probs_B=torch.tensor([-4.0]),
        reference_chosen_log_probs_B=torch.tensor([-1.0]),
        reference_rejected_log_probs_B=torch.tensor([-5.0]),
        beta=0.5,
    )

    assert torch.isfinite(loss)
    assert loss.item() > 0


@pytest.mark.unit
def test_grouped_minimum_risk_loss_rewards_higher_probability_good_candidates():
    good_assignment_loss, good_stats = grouped_minimum_risk_loss(
        candidate_log_probs_N=torch.tensor([4.0, 0.0, 4.0, 0.0]),
        rewards_N=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        group_ids_N=torch.tensor([0, 0, 1, 1]),
    )
    bad_assignment_loss, bad_stats = grouped_minimum_risk_loss(
        candidate_log_probs_N=torch.tensor([0.0, 4.0, 0.0, 4.0]),
        rewards_N=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        group_ids_N=torch.tensor([0, 0, 1, 1]),
    )

    assert good_assignment_loss < bad_assignment_loss
    assert good_stats["risk/expected_reward"] > bad_stats["risk/expected_reward"]


@pytest.mark.unit
def test_grouped_minimum_risk_loss_rejects_invalid_temperature():
    with pytest.raises(ValueError, match="temperature must be positive"):
        grouped_minimum_risk_loss(
            candidate_log_probs_N=torch.tensor([0.0]),
            rewards_N=torch.tensor([1.0]),
            group_ids_N=torch.tensor([0]),
            temperature=0.0,
        )
