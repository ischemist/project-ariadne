"""
pytorch dataset for synthesis route generation.

this module provides dataset classes for loading and preparing synthesis
routes for training language models.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.utils.data import Dataset

from directmultistep.data.prompt import (
    SynthesisSpec,
    build_training_sequence,
    infer_spec_from_route,
)
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import Tokenizer
from directmultistep.types import Tensor


def collate_synthesis_routes(batch: list[dict[str, Tensor]], pad_token_id: int) -> dict[str, Tensor]:
    """
    collate function for batching variable-length sequences.

    pads sequences to the maximum length in the batch using the provided pad token ID.

    args:
        batch: list of dicts from dataset __getitem__
        pad_token_id: ID of the pad token for padding

    returns:
        dict with:
        - "input_ids": tensor of shape (B, T) padded with pad_token_id
        - "attention_mask": tensor of shape (B, T) with 1s for real tokens, 0s for padding
    """
    input_ids_list = [item["input_ids"] for item in batch]

    max_len = max(ids.size(0) for ids in input_ids_list)

    padded_ids_list = []
    attention_masks_list = []

    for input_ids_T in input_ids_list:
        seq_len = input_ids_T.size(0)
        pad_len = max_len - seq_len

        padded_ids_T = torch.nn.functional.pad(input_ids_T, (0, pad_len), value=pad_token_id)
        padded_ids_list.append(padded_ids_T)

        mask_T = torch.ones(seq_len, dtype=torch.long)
        # Attention mask padded with 0 (standard for indicating padding)
        mask_padded_T = torch.nn.functional.pad(mask_T, (0, pad_len), value=0)
        attention_masks_list.append(mask_padded_T)

    input_ids_BT = torch.stack(padded_ids_list)
    attention_mask_BT = torch.stack(attention_masks_list)

    return {
        "input_ids": input_ids_BT,
        "attention_mask": attention_mask_BT,
    }


class SynthesisRouteDataset(Dataset[dict[str, Tensor]]):
    """
    pytorch dataset for synthesis route sequences.

    loads RouteNode objects and converts them into tokenized sequences
    suitable for language model training.
    """

    def __init__(
        self,
        *,
        routes: list[RouteNode],
        tokenizer: Tokenizer,
        spec_fn: Callable[[RouteNode], SynthesisSpec] | None = None,
    ) -> None:
        """
        initialize dataset.

        args:
            routes: list of synthesis routes
            tokenizer: tokenizer for converting sequences to token IDs
            spec_fn: optional function to generate SynthesisSpec from RouteNode.
                     if None, infers spec from route (target, length, SMs)
        """
        self.routes = routes
        self.tokenizer = tokenizer

        def default_spec_fn(route: RouteNode) -> SynthesisSpec:
            return infer_spec_from_route(route)

        self.spec_fn: Callable[[RouteNode], SynthesisSpec] = spec_fn if spec_fn is not None else default_spec_fn

    def __len__(self) -> int:
        return len(self.routes)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        """
        get a single training example.

        returns:
            dict with "input_ids" tensor of shape (T,)
        """
        route = self.routes[idx]

        spec = self.spec_fn(route)

        sequence_str = build_training_sequence(route, spec)

        token_ids = self.tokenizer.encode(sequence_str)

        input_ids_T = torch.tensor(token_ids, dtype=torch.long)

        return {"input_ids": input_ids_T}


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config
    from directmultistep.data.tokenizer import SExpressionTokenizer

    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config("v2_sexp_dms"))
