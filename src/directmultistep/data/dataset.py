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
            return infer_spec_from_route(route, tokenizer=self.tokenizer)

        self.spec_fn: Callable[[RouteNode], SynthesisSpec] = spec_fn if spec_fn is not None else default_spec_fn

    def __len__(self) -> int:
        return len(self.routes)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        """
        get a single training example.

        returns:
            dict with "input_ids" tensor of shape (sequence_length,)
        """
        route = self.routes[idx]

        spec = self.spec_fn(route)

        sequence_str = build_training_sequence(route, spec)

        token_ids = self.tokenizer.encode(sequence_str)

        return {"input_ids": torch.tensor(token_ids, dtype=torch.long)}


def collate_fn(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """
    collate function for batching variable-length sequences.

    pads sequences to the maximum length in the batch.

    args:
        batch: list of dicts from dataset __getitem__

    returns:
        dict with:
        - "input_ids": tensor of shape (batch_size, max_seq_len)
        - "attention_mask": tensor of shape (batch_size, max_seq_len)
    """
    input_ids_list = [item["input_ids"] for item in batch]

    max_len = max(ids.size(0) for ids in input_ids_list)

    padded_ids = []
    attention_masks = []

    for ids in input_ids_list:
        seq_len = ids.size(0)
        pad_len = max_len - seq_len

        padded = torch.nn.functional.pad(ids, (0, pad_len), value=0)
        padded_ids.append(padded)

        mask = torch.ones(seq_len, dtype=torch.long)
        mask_padded = torch.nn.functional.pad(mask, (0, pad_len), value=0)
        attention_masks.append(mask_padded)

    return {
        "input_ids": torch.stack(padded_ids),
        "attention_mask": torch.stack(attention_masks),
    }


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config
    from directmultistep.data.tokenizer import SExpressionTokenizer

    tokenizer = SExpressionTokenizer(load_vocab_config("v1_dms"))

    routes = [
        RouteNode(
            smiles="CCO",
            children=(RouteNode(smiles="CC", children=()), RouteNode(smiles="O", children=())),
        ),
        RouteNode(
            smiles="CCl",
            children=(
                RouteNode(smiles="CC", children=()),
                RouteNode(smiles="ClCl", children=()),
            ),
        ),
    ]

    print("Example dataset creation:")
    print(f"Number of routes: {len(routes)}")
    print()

    for i, route in enumerate(routes):
        spec = infer_spec_from_route(route, tokenizer=tokenizer)
        sequence = build_training_sequence(route, spec)
        print(f"Route {i}:")
        print(f"  Target: {spec.target}")
        print(f"  Route length: {spec.route_length}")
        print(f"  Starting materials: {spec.available_sms}")
        print(f"  Sequence: {sequence}")
        print()
