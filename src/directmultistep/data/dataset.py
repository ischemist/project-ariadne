"""
pytorch dataset for synthesis route generation.

this module provides dataset classes for loading and preparing synthesis
routes for training language models.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, NotRequired, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler
from tqdm import tqdm

from directmultistep.data.tokenizer import PromptAwareTokenizer, Tokenizer

type Tensor = torch.Tensor


class DatasetItem(TypedDict):
    input_ids: Tensor
    prompt_length: NotRequired[int]


class CollatedBatch(TypedDict):
    input_ids: Tensor
    attention_mask: Tensor
    prompt_lengths: Tensor
    num_tokens: int


def resolve_sequence_file_path(data_path: str | Path) -> Path:
    """
    resolves a sequence file path, preferring the exact path and otherwise
    falling back to a `.gz` sibling when the caller passed the plaintext stem.
    """
    path = Path(data_path)
    if path.exists():
        return path

    gz_path = path.with_suffix(path.suffix + ".gz")
    if gz_path.exists():
        return gz_path

    return path


def ensure_uncompressed_sequence_file(data_path: Path) -> Path:
    """
    ensures an uncompressed sibling exists for a `.gz` sequence file.
    """
    if data_path.suffix != ".gz":
        return data_path

    uncompressed_path = data_path.with_suffix("")
    if uncompressed_path.exists() and uncompressed_path.stat().st_mtime_ns >= data_path.stat().st_mtime_ns:
        return uncompressed_path

    uncompressed_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=uncompressed_path.parent,
        prefix=f".{uncompressed_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
        tmp_path = Path(tmp_file.name)
        try:
            with gzip.open(data_path, "rt", encoding="utf-8") as f_in:
                shutil.copyfileobj(f_in, tmp_file)
            os.replace(tmp_path, uncompressed_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    return uncompressed_path


def collate_synthesis_routes(
    batch: list[DatasetItem],
    pad_token_id: int,
    tokenizer: PromptAwareTokenizer,
    bucket_boundaries: list[int],
) -> CollatedBatch:
    """
    collate function for batching variable-length sequences.

    pads sequences to the maximum length in the batch using the provided pad token ID.

    args:
        batch: list of dicts from dataset __getitem__
        pad_token_id: ID of the pad token for padding
        tokenizer: the tokenizer instance, needed to find prompt boundaries

    returns:
        dict with:
        - "input_ids": tensor of shape (B, T) padded with pad_token_id
        - "attention_mask": tensor of shape (B, T) with 1s for real tokens, 0s for padding
        - "prompt_lengths": tensor of shape (B,) with the length of the prompt for each sequence
    """
    input_ids_list = [item["input_ids"] for item in batch]

    prompt_length_values = [item.get("prompt_length") for item in batch]
    if all(value is not None for value in prompt_length_values):
        prompt_lengths = torch.tensor(prompt_length_values, dtype=torch.long)
    else:
        prompt_lengths = torch.tensor(
            [tokenizer.find_prompt_end_index(ids.tolist()) for ids in input_ids_list],
            dtype=torch.long,
        )

    batch_max_len = max(ids.size(0) for ids in input_ids_list)
    target_len = batch_max_len
    for boundary in sorted(bucket_boundaries):
        if batch_max_len <= boundary:
            target_len = boundary
            break

    batch_size = len(input_ids_list)
    input_ids_BT = torch.full((batch_size, target_len), fill_value=pad_token_id, dtype=torch.long)
    attention_mask_BT = torch.zeros((batch_size, target_len), dtype=torch.bool)
    total_tokens = 0

    for batch_idx, input_ids_T in enumerate(input_ids_list):
        seq_len = input_ids_T.size(0)
        total_tokens += seq_len
        input_ids_BT[batch_idx, :seq_len] = input_ids_T
        attention_mask_BT[batch_idx, :seq_len] = True

    return {
        "input_ids": input_ids_BT,
        "attention_mask": attention_mask_BT,
        "prompt_lengths": prompt_lengths,
        "num_tokens": total_tokens,
    }


class BucketSampler(Sampler[list[int]]):
    """
    a stateful, resumable sampler that groups samples of similar length into batches.
    this is crucial for minimizing padding and maximizing throughput.
    it implements state_dict and load_state_dict for checkpointing with accelerate.
    """

    def __init__(
        self,
        lengths: list[int] | torch.Tensor,
        bucket_boundaries: list[int],
        batch_size: int,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        self.batch_size = batch_size
        self.boundaries = sorted(bucket_boundaries)
        if not self.boundaries:
            raise ValueError("bucket_boundaries must contain at least one boundary")
        self.drop_last = drop_last
        self.seed = seed
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch = 0

        if isinstance(lengths, torch.Tensor):
            lengths_array = lengths.cpu().numpy()
        else:
            lengths_array = np.asarray(lengths)
        boundaries_array = np.asarray(self.boundaries)
        bucket_ids = np.digitize(lengths_array, boundaries_array, right=True)
        bucket_ids = np.minimum(bucket_ids, len(boundaries_array) - 1)

        # 1. create batches from buckets (without shuffling yet)
        self.unshuffled_batches: list[list[int]] = []
        for bucket_id in range(len(boundaries_array)):
            indices = np.nonzero(bucket_ids == bucket_id)[0]
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i : i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    self.unshuffled_batches.append(batch.tolist())

        # this is the state that gets checkpointed
        self.shuffled_batches: list[list[int]] = []
        self.current_pos = 0

    def __iter__(self) -> Iterator[list[int]]:
        # shuffle the batches for the new epoch
        # seeding the generator with the epoch makes the shuffle reproducible
        self.generator.manual_seed(self.seed + self.epoch)
        shuffle_order = torch.randperm(len(self.unshuffled_batches), generator=self.generator).tolist()
        self.shuffled_batches = [self.unshuffled_batches[i] for i in shuffle_order]

        # reset position, but if we've loaded a state, current_pos will be > 0
        yield from self.shuffled_batches[self.current_pos :]

        # reset for next epoch
        self.current_pos = 0
        self.epoch += 1

    def __len__(self) -> int:
        return len(self.unshuffled_batches)

    def state_dict(self) -> dict[str, Any]:
        """saves the sampler's state."""
        # we need to know where the dataloader's iterator was.
        # accelerate will query this when saving state.
        # however, accelerate does not automatically track the position within the iterator.
        # the simplest robust way is to checkpoint the entire state needed to reconstruct the iterator.
        return {
            "epoch": self.epoch,
            "generator_state": self.generator.get_state(),
            "shuffled_batches": self.shuffled_batches,
            # NOTE: this relies on the data loader iterator being consumed sequentially.
            # we can't easily get the true position from inside the sampler.
            # so when resuming, we will restart the current epoch. A more complex
            # implementation could track progress, but this is a robust starting point.
            # A better approach is often to just let the TrainingStateTracker handle steps
            # and re-create the iterator, which will be reproducibly shuffled.
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """restores the sampler's state."""
        self.epoch = state_dict["epoch"]
        self.generator.set_state(state_dict["generator_state"])
        self.shuffled_batches = state_dict["shuffled_batches"]
        # when a new iterator is created via __iter__, it will use this restored state
        # to produce the correct, resumed sequence of batches.
        # we don't restore `current_pos` because the dataloader will create a fresh iterator.


class StreamedSequenceDataset(IterableDataset[DatasetItem]):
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
                           either a top-level `total_sequences` key or
                           `statistics.total_sequences`. if provided, enables `len()`.
        """
        super().__init__()
        self.data_path = resolve_sequence_file_path(data_path)
        self.tokenizer = tokenizer
        self._prompt_tokenizer = tokenizer if isinstance(tokenizer, PromptAwareTokenizer) else None

        self.num_sequences: int | None = None

        if manifest_path:
            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                total_sequences = manifest.get("total_sequences")
                if total_sequences is None:
                    statistics = manifest.get("statistics")
                    if isinstance(statistics, dict):
                        total_sequences = statistics.get("total_sequences")
                self.num_sequences = int(total_sequences)
            except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
                # if manifest is missing, malformed, or lacks the key,
                # we just can't provide a length. fail silently.
                self.num_sequences = None

    def __len__(self) -> int:
        """returns the number of sequences if a valid manifest was provided."""
        if self.num_sequences is None:
            raise TypeError("this streamed dataset has no length. please provide a valid manifest.")
        return self.num_sequences

    def __iter__(self) -> Iterator[DatasetItem]:
        """yields tokenized sequences one by one."""
        with gzip.open(self.data_path, "rt", encoding="utf-8") as f:
            for line in f:
                sequence_str = line.strip()
                if sequence_str:
                    token_ids = self.tokenizer.encode(sequence_str, add_special_tokens=False)
                    item: DatasetItem = {"input_ids": torch.tensor(token_ids, dtype=torch.long)}
                    if self._prompt_tokenizer is not None:
                        item["prompt_length"] = self._prompt_tokenizer.find_prompt_end_index(token_ids)
                    yield item


class IndexedSequenceDataset(Dataset[DatasetItem]):
    """
    a map-style pytorch dataset for large text files of pre-generated sequences.

    this dataset enables fast, random access to lines in a large text file
    by building and using an index of byte offsets. this avoids loading the
    entire file into memory while still providing the `__getitem__` and `__len__`
    methods required by standard samplers like `BucketSampler`.

    note: `.gz` inputs are accepted, but they are materialized into an uncompressed
    sibling file before indexing because byte-offset indexing requires plain text.
    """

    def __init__(self, data_path: Path, tokenizer: Tokenizer) -> None:
        """
        args:
            data_path: path to a `.sexpr` or `.sexpr.gz` text file of sequences.
            tokenizer: tokenizer to convert strings to token ids.
        """
        super().__init__()
        resolved_data_path = resolve_sequence_file_path(data_path)
        self.data_path = ensure_uncompressed_sequence_file(resolved_data_path)
        self.tokenizer = tokenizer
        self._prompt_tokenizer = tokenizer if isinstance(tokenizer, PromptAwareTokenizer) else None
        self._file_handle: BinaryIO | None = None

        self.index_path = self.data_path.with_suffix(".idx.npy")

        if not self.index_path.exists():
            print(f"index file not found at {self.index_path}. building index...")
            self._build_index()

        self.index: np.ndarray = np.load(self.index_path)

    def _build_index(self) -> None:
        """scans the data file once to create an index of (offset, length) pairs."""
        index_data = []
        with open(self.data_path, "rb") as f:
            # get total file size for tqdm progress bar
            total_size = f.seek(0, 2)
            f.seek(0)

            pbar = tqdm(total=total_size, unit="B", unit_scale=True, desc=f"indexing {self.data_path.name}")
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                length = len(line)
                index_data.append((offset, length))
                pbar.update(length)
            pbar.close()

        # use uint64 for offsets to support very large files
        self.index = np.array(index_data, dtype=np.uint64)
        np.save(self.index_path, self.index)
        print(f"indexing complete. saved to {self.index_path}")

    def __len__(self) -> int:
        return len(self.index)

    def _get_file_handle(self) -> BinaryIO:
        if self._file_handle is None or self._file_handle.closed:
            self._file_handle = open(self.data_path, "rb")  # noqa: SIM115
        return self._file_handle

    def close(self) -> None:
        if self._file_handle is not None and not self._file_handle.closed:
            self._file_handle.close()
        self._file_handle = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_file_handle"] = None
        return state

    def __del__(self) -> None:
        self.close()

    def __getitem__(self, index: int) -> DatasetItem:
        """
        retrieves a single tokenized sequence by index.

        this method opens its own file handle, making it safe for
        multi-worker data loading.
        """
        offset, length = self.index[index]
        file_handle = self._get_file_handle()
        file_handle.seek(int(offset))
        line_bytes = file_handle.read(int(length))

        sequence_str = line_bytes.decode("utf-8").strip()
        # assuming sequences in file do not have bos/eos tokens, as is common
        token_ids = self.tokenizer.encode(sequence_str, add_special_tokens=False)
        item: DatasetItem = {"input_ids": torch.tensor(token_ids, dtype=torch.long)}
        if self._prompt_tokenizer is not None:
            item["prompt_length"] = self._prompt_tokenizer.find_prompt_end_index(token_ids)
        return item


if __name__ == "__main__":
    from directmultistep.data.io import load_vocab_config
    from directmultistep.data.tokenizer import SExpressionTokenizer

    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config("v2_1_sexp_dms"))
