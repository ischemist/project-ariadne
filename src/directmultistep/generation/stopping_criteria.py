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
    that takes the current input ids and logits, and returns a boolean indicating
    if the generation should stop for that specific sequence.
    """

    @abstractmethod
    def __call__(self, input_ids: Tensor, scores: Tensor | None) -> bool:
        """
        args:
            input_ids (`torch.longtensor` of shape `(sequence_length)`):
                the sequence generated so far for a single batch item.
            scores (`torch.floattensor` of shape `(vocab_size)`):
                the logits for the next token for a single batch item.

        returns:
            `bool`: `true` if the generation should stop, `false` otherwise.
        """
        raise NotImplementedError


class MaxLengthCriteria(StoppingCriteria):
    """
    a stopping criterion that stops generation when the sequence's true
    (unpadded) length reaches a specified maximum.
    """

    def __init__(self, max_length: int, pad_token_id: int | None = None):
        if not isinstance(max_length, int) or max_length <= 0:
            raise ValueError(f"max_length must be a positive integer, but got {max_length}")
        self.max_length = max_length
        self.pad_token_id = pad_token_id

    def __call__(self, input_ids: Tensor, scores: Tensor | None) -> bool:
        if self.pad_token_id is not None:
            # count non-pad tokens to get the true length
            current_length = (input_ids != self.pad_token_id).sum().item()
        else:
            # fall back to shape if no pad token is provided
            current_length = input_ids.shape[-1]

        return current_length >= self.max_length


class StoppingCriteriaList:
    """
    a container for multiple `stoppingcriteria` objects. generation stops
    for a batch item if *any* of the contained criteria are met for that item.
    """

    def __init__(self, criteria: Iterable[StoppingCriteria]):
        self.criteria = list(criteria)
        self.done: Tensor | None = None

    def __call__(self, input_ids: Tensor, scores: Tensor | None) -> bool:
        """
        evaluates all criteria for the entire batch and updates the internal
        `done` tensor. the return value indicates if *all* batch items are done.
        """
        batch_size = input_ids.shape[0]

        # initialize a `done` tensor for the batch
        self.done = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)

        # iterate over each item in the batch
        for i in range(batch_size):
            # check if this item is already marked as done
            if self.done[i]:
                continue

            # evaluate each criterion for the current batch item
            for criterion in self.criteria:
                # note: we pass slices of the input tensors to match the
                # expected input shape of individual criterion classes.
                current_scores = scores[i] if scores is not None else None
                if criterion(input_ids[i], current_scores):
                    self.done[i] = True
                    break  # no need to check other criteria for this item

        # return True if all items in the batch are done
        return bool(torch.all(self.done).item())

    def __iter__(self) -> Iterator[StoppingCriteria]:
        return iter(self.criteria)

    def __len__(self) -> int:
        return len(self.criteria)
