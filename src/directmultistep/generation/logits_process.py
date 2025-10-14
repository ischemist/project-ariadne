"""
a collection of callable classes that modify the logits distribution at each
generation step. this allows for composable generation behaviors like temperature,
repetition penalties, and custom length normalization.
"""

from abc import ABC, abstractmethod

import torch

type Tensor = torch.Tensor


class LogitsProcessor(ABC):
    """
    abstract base class for all logit processors. a processor is a callable
    that takes the current input ids and logits, and returns modified logits.
    """

    @abstractmethod
    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        """
        args:
            input_ids (`torch.longtensor` of shape `(batch_size, sequence_length)`):
                the sequence generated so far.
            scores (`torch.floattensor` of shape `(batch_size, vocab_size)`):
                the logits for the next token.

        returns:
            `torch.floattensor` of shape `(batch_size, vocab_size)`: the modified logits.
        """
        raise NotImplementedError


class LengthPenaltyLogitsProcessor(LogitsProcessor):
    """
    a logits processor that implements the v1 length normalization logic.
    it penalizes longer sequences by dividing the log probabilities of non-eos
    tokens by `(current_length ** alpha)`.

    this is applied at each step to the raw logits (scores) to influence the
    beam search selection process.
    """

    def __init__(self, alpha: float, eos_token_id: int):
        """
        args:
            alpha: the exponent for the length penalty. `0.0` disables the penalty.
                   v1 used a value of `0.5` for a sqrt penalty.
            eos_token_id: the id of the end-of-sequence token. this token's
                          logit is never penalized.
        """
        if not isinstance(alpha, float) or alpha < 0:
            raise ValueError(f"alpha must be a non-negative float, but got {alpha}")
        self.alpha = alpha
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: Tensor, scores: Tensor) -> Tensor:
        # penalty is disabled or not applicable at the first step
        if self.alpha == 0.0:
            return scores

        # the length of the sequence *being generated*, which is what we penalize
        current_length = input_ids.shape[1]
        if current_length <= 1:
            return scores

        # calculate the penalty divisor
        length_penalty = current_length**self.alpha

        # apply the penalty by dividing the scores.
        # we do not penalize the eos token to avoid discouraging the model from ending.
        # cloning to avoid modifying the original tensor in place.
        penalized_scores = scores.clone()
        vocab_size = scores.shape[-1]

        # create a mask to select all tokens except the eos token
        eos_mask = torch.ones(vocab_size, dtype=torch.bool, device=scores.device)
        eos_mask[self.eos_token_id] = False

        # apply penalty only to non-eos tokens
        penalized_scores[:, eos_mask] /= length_penalty

        return penalized_scores
