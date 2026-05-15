"""
a collection of callable classes that determine when generation should stop for
a given batch item. this allows for composable stopping conditions like max length,
eos token detection, or custom sequence matching.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator

import torch

type Tensor = torch.Tensor


class StoppingCriteria(ABC):
    """
    abstract base class for all stopping criteria. a criterion is a callable
    that takes the current input ids and scores for all beams in a batch,
    and returns a boolean tensor indicating which beams should stop.
    """

    @abstractmethod
    def __call__(self, input_ids_BsL: Tensor, scores_BsV: Tensor | None) -> Tensor:
        """
        args:
            input_ids_BsL (`torch.longtensor` of shape `(batch_size, beam_size, sequence_length)`):
                the sequences generated so far for every beam.
            scores_BsV (`torch.floattensor` of shape `(B, s, V)`):
                the logits for the next token for every beam.

        returns:
            `torch.booltensor` of shape `(B, s)`:
                `true` for beams where generation should stop, `false` otherwise.
        """
        raise NotImplementedError


class MaxLengthCriteria(StoppingCriteria):
    """
    a stopping criterion that stops generation when a beam's true
    (unpadded) length reaches a specified maximum.
    """

    def __init__(self, max_length: int, pad_token_id: int | None = None):
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError(f"max_length must be a positive integer, but got {max_length}")
        self.max_length = max_length
        self.pad_token_id = pad_token_id

    def __call__(self, input_ids_BsL: Tensor, scores_BsV: Tensor | None) -> Tensor:
        if self.pad_token_id is not None:
            # count non-pad tokens to get the true length for each beam
            current_lengths_Bs = (input_ids_BsL != self.pad_token_id).sum(dim=-1)
        else:
            # fall back to shape if no pad token is provided
            current_lengths_Bs = torch.full(
                input_ids_BsL.shape[:-1], input_ids_BsL.shape[-1], device=input_ids_BsL.device, dtype=torch.long
            )

        return current_lengths_Bs >= self.max_length


class StoppingCriteriaList:
    """
    a container for multiple `stoppingcriteria` objects. generation stops
    for a batch item if *any* of the contained criteria are met for that item.
    it maintains a cumulative state of which beams are finished.
    """

    def __init__(self, criteria: Iterable[StoppingCriteria]):
        self.criteria = list(criteria)
        self.done_Bs: Tensor | None = None

    def __call__(self, input_ids_BsL: Tensor, scores_BsV: Tensor | None) -> bool:
        """
        evaluates all criteria for the entire batch and updates the internal
        `done` tensor. the return value indicates if *all* beams in all
        batches are now done.
        """
        B, s, _ = input_ids_BsL.shape
        device = input_ids_BsL.device

        # initialize the cumulative `done` tensor on the first call
        if self.done_Bs is None:
            self.done_Bs = torch.zeros((B, s), dtype=torch.bool, device=device)

        # calculate which beams are newly done according to the criteria
        newly_done_Bs = torch.zeros((B, s), dtype=torch.bool, device=device)
        for criterion in self.criteria:
            newly_done_Bs |= criterion(input_ids_BsL, scores_BsV)

        # update the cumulative state. this is the efficiency gain.
        self.done_Bs |= newly_done_Bs

        # return True if all beams across all batches are now done
        return bool(torch.all(self.done_Bs).item())

    def __iter__(self) -> Iterator[StoppingCriteria]:
        return iter(self.criteria)

    def __len__(self) -> int:
        return len(self.criteria)
