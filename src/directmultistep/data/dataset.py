"""
pytorch dataset for synthesis route generation.

this module provides dataset classes for loading and preparing synthesis
routes for training language models.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from torch.utils.data import Dataset, IterableDataset, Sampler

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

        mask_T = torch.ones(seq_len, dtype=torch.bool)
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


class BucketSampler(Sampler[list[int]]):
    """
    a sampler that groups samples of similar length into batches.
    this is crucial for minimizing padding and maximizing throughput,
    especially for compiled models and transformers.
    """

    def __init__(self, lengths: list[int] | torch.Tensor, bucket_boundaries: list[int], batch_size: int) -> None:
        self.batch_size = batch_size
        self.boundaries = sorted(bucket_boundaries)
        self.buckets: dict[int, list[int]] = defaultdict(list)

        for i, length in enumerate(lengths):
            for boundary in self.boundaries:
                if length <= boundary:
                    self.buckets[boundary].append(i)
                    break
            else:
                # if length is greater than all boundaries, put it in the largest bucket
                self.buckets[self.boundaries[-1]].append(i)

        self.num_batches = 0
        self.batches = []

        for bucket_boundary in self.boundaries:
            indices = self.buckets[bucket_boundary]
            torch.randperm(len(indices)).tolist()  # shuffle indices within bucket

            for i in range(0, len(indices), self.batch_size):
                self.batches.append(indices[i : i + self.batch_size])

        # shuffle the order of the batches themselves
        self.batches = [self.batches[i] for i in torch.randperm(len(self.batches)).tolist()]

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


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
