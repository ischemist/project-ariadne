import pytest
import torch

# this import will fail until we create the file and class
from directmultistep.generation.logits_process import LengthPenaltyLogitsProcessor

type Tensor = torch.Tensor


@pytest.mark.unit
def test_length_penalty_processor_initialization():
    """tests that the processor initializes correctly with valid parameters."""
    # arrange & act
    processor = LengthPenaltyLogitsProcessor(alpha=0.5, eos_token_id=2)

    # assert
    assert processor.alpha == 0.5
    assert processor.eos_token_id == 2


@pytest.mark.unit
def test_length_penalty_processor_raises_on_invalid_alpha():
    """tests that a negative alpha raises a ValueError."""
    # arrange, act, assert
    with pytest.raises(ValueError, match="alpha must be a non-negative float"):
        LengthPenaltyLogitsProcessor(alpha=-1.0, eos_token_id=2)


@pytest.mark.unit
@pytest.mark.parametrize(
    "current_length, alpha, expected_divisor",
    [
        (1, 0.0, 1.0),  # alpha=0 disables penalty
        (1, 0.5, 1.0),  # (1^0.5) = 1
        (4, 0.5, 2.0),  # (4^0.5) = 2
        (9, 0.5, 3.0),  # (9^0.5) = 3
        (4, 1.0, 4.0),  # (4^1.0) = 4
    ],
)
def test_length_penalty_calculation(current_length: int, alpha: float, expected_divisor: float):
    """
    tests the core logic: applying the penalty to scores.
    the processor should divide the log probabilities by (current_length ** alpha).
    since we're working with log probs, this is equivalent to subtracting
    log(current_length ** alpha) from the scores. however, the v1 algorithm
    normalized the final score, not the intermediate logits. let's stick to that.
    the processor's job is just to apply the penalty to the current step's scores.
    """
    # arrange
    eos_token_id = 2
    processor = LengthPenaltyLogitsProcessor(alpha=alpha, eos_token_id=eos_token_id)

    # scores are log probabilities, so they are negative.
    # shape (B*S, V), for batch_size=2, beam_size=2, vocab_size=4
    scores_WS = torch.tensor(
        [
            [-1.0, -2.0, -3.0, -4.0],  # beam 1, batch 1
            [-2.0, -1.0, -4.0, -3.0],  # beam 2, batch 1
            [-5.0, -6.0, -7.0, -8.0],  # beam 1, batch 2
            [-6.0, -5.0, -8.0, -7.0],  # beam 2, batch 2
        ],
        dtype=torch.float32,
    )

    # mock input_ids. only the shape matters for this test.
    input_ids_WS = torch.zeros((4, current_length), dtype=torch.long)

    expected_scores = scores_WS.clone()
    if expected_divisor > 1.0:
        # we divide the scores of non-eos tokens
        # eos token score should remain untouched to not penalize ending early
        non_eos_mask = torch.ones_like(scores_WS, dtype=torch.bool)
        non_eos_mask[:, eos_token_id] = False
        expected_scores[non_eos_mask] /= expected_divisor

    # act
    processed_scores = processor(input_ids_WS, scores_WS)

    # assert
    assert torch.allclose(processed_scores, expected_scores)


@pytest.mark.unit
def test_length_penalty_does_not_penalize_eos_token():
    """
    explicitly verifies that the score for the EOS token is NOT penalized.
    this prevents the model from being discouraged from finishing a sequence.
    """
    # arrange
    eos_token_id = 1
    current_length = 9
    alpha = 0.5  # divisor should be 3.0
    processor = LengthPenaltyLogitsProcessor(alpha=alpha, eos_token_id=eos_token_id)

    scores_WV = torch.tensor([[-3.0, -3.0, -6.0]], dtype=torch.float32)  # (W=1, V=3)
    input_ids_WL = torch.zeros((1, current_length), dtype=torch.long)

    expected_scores = torch.tensor([[-1.0, -3.0, -2.0]], dtype=torch.float32)

    # act
    processed_scores = processor(input_ids_WL, scores_WV)

    # assert
    assert torch.allclose(processed_scores, expected_scores)
