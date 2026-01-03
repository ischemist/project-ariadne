from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

type Tensor = torch.Tensor


@dataclass
class RLExperience:
    """
    stores a single trajectory (prompt + completion) and its calculated metrics.

    dimensions:
        L: sequence length (L_full)
        L_seq: sequence length for log_probs/masks (L - 1)
    """

    sequence_ids_L: Tensor  # shape (L,)
    action_mask_L: Tensor  # shape (L_seq,) boolean (true for generated tokens)
    advantage: float  # scalar, normalized per group
    old_log_probs_L: Tensor  # shape (L_seq,) - fixed at rollout time
    ref_log_probs_L: Tensor  # shape (L_seq,) - fixed at rollout time


class RolloutBuffer(Dataset[RLExperience]):
    def __init__(self) -> None:
        self.items: list[RLExperience] = []

    def add(self, item: RLExperience) -> None:
        self.items.append(item)

    def extend(self, items: Iterable[RLExperience]) -> None:
        """adds a batch of experiences to the buffer."""
        self.items.extend(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> RLExperience:
        return self.items[index]

    def clear(self) -> None:
        self.items = []


def rl_collate_fn(batch: list[RLExperience], pad_token_id: int) -> dict[str, Tensor]:
    """
    collates a list of experiences into a batch for training.

    returns dictionary with tensors:
        - `input_ids_NL`: (N, L_max_seq)
        - `action_mask_NL`: (N, L_max_logp)
        - `old_log_probs_NL`: (N, L_max_logp)
        - `ref_log_probs_NL`: (N, L_max_logp)
        - `advantages_N`: (N,)

    where N is batch size, L_max_seq is the max sequence length, and
    L_max_logp is the max log_prob/mask length (L_max_seq - 1).
    """
    # 1. sequence_ids padding
    seqs = [x.sequence_ids_L for x in batch]
    input_ids_NL = pad_sequence(seqs, batch_first=True, padding_value=pad_token_id)

    # 2. old_log_probs padding (pad with 0, masked out anyway)
    old_log_probs = [x.old_log_probs_L for x in batch]
    old_log_probs_NL = pad_sequence(old_log_probs, batch_first=True, padding_value=0.0)

    # 3. ref_log_probs padding
    ref_log_probs = [x.ref_log_probs_L for x in batch]
    ref_log_probs_NL = pad_sequence(ref_log_probs, batch_first=True, padding_value=0.0)

    # 4. mask padding (pad with False)
    masks = [x.action_mask_L for x in batch]
    action_mask_NL = pad_sequence(masks, batch_first=True, padding_value=False)

    # 5. advantages
    advantages_N = torch.tensor([x.advantage for x in batch], dtype=torch.float32)

    return {
        "input_ids_NL": input_ids_NL,
        "action_mask_NL": action_mask_NL,
        "old_log_probs_NL": old_log_probs_NL,
        "ref_log_probs_NL": ref_log_probs_NL,
        "advantages_N": advantages_N,
    }
