"""
pytorch dataset for synthesis route generation.

this module provides dataset classes for loading and preparing synthesis
routes for training language models.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from torch.utils.data import Dataset, IterableDataset

from directmultistep.data.prompt import (
    SynthesisSpec,
    build_training_sequence,
    infer_spec_from_route,
)
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import Tokenizer
from directmultistep.types import Tensor


def collate_synthesis_routes(batch: list[dict[str, Tensor]], pad_token_id: int, max_length: int) -> dict[str, Tensor]:
    """
    collate function for batching variable-length sequences.

    pads sequences to the maximum length in the batch using the provided pad token ID.

    args:
        batch: list of dicts from dataset __getitem__
        pad_token_id: ID of the pad token for padding
        max_length: the fixed length to pad/truncate all sequences to.

    returns:
        dict with:
        - "input_ids": tensor of shape (B, T) padded with pad_token_id
        - "attention_mask": tensor of shape (B, T) with 1s for real tokens, 0s for padding
    """
    padded_ids_list = []
    attention_masks_list = []

    for item in batch:
        input_ids_T = item["input_ids"]

        # 1. truncate if necessary
        if input_ids_T.size(0) > max_length:
            input_ids_T = input_ids_T[:max_length]

        seq_len = input_ids_T.size(0)
        pad_len = max_length - seq_len

        # 2. pad to max_length
        padded_ids_T = torch.nn.functional.pad(input_ids_T, (0, pad_len), value=pad_token_id)
        padded_ids_list.append(padded_ids_T)

        # 3. create attention mask
        mask_T = torch.ones(seq_len, dtype=torch.bool)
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


class StreamedSequenceDataset(IterableDataset[dict[str, Tensor]]):
    """
    a highly efficient pytorch dataset for pre-generated training sequences.

    this dataset streams data line-by-line from a gzipped text file where
    each line is a complete, ready-to-be-tokenized training sequence. this
    offloads all parsing, augmentation, and conditioning to an offline step,
    ensuring the dataloader is never a bottleneck.
    """

    def __init__(self, data_path: Path, tokenizer: Tokenizer, manifest_path: Path | None = None) -> None:
        """
        args:
            data_path: path to the gzipped file of sequences.
            tokenizer: tokenizer to convert strings to token ids.
            manifest_path: optional path to a manifest json file containing
                           a 'total_sequences' key. if provided, enables `len()`.
        """
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer

        self.num_sequences: int | None = None

        if manifest_path:
            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                self.num_sequences = int(manifest["total_sequences"])
            except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
                # if manifest is missing, malformed, or lacks the key,
                # we just can't provide a length. fail silently.
                self.num_sequences = None

    def __len__(self) -> int:
        """returns the number of sequences if a valid manifest was provided."""
        if self.num_sequences is None:
            raise TypeError("this streamed dataset has no length. please provide a valid manifest.")
        return self.num_sequences

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        """yields tokenized sequences one by one."""
        with gzip.open(self.data_path, "rt", encoding="utf-8") as f:
            for line in f:
                sequence_str = line.strip()
                if sequence_str:
                    token_ids = self.tokenizer.encode(sequence_str, add_special_tokens=False)
                    yield {"input_ids": torch.tensor(token_ids, dtype=torch.long)}


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config
    from directmultistep.data.tokenizer import SExpressionTokenizer

    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config("v2_sexp_dms"))
