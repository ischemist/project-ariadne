"""dataset and loss helpers for sequence-level confidence heads."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypedDict

import torch
import torch.nn.functional as F

from icariadne.data.tokenizer import PromptAwareTokenizer

type Tensor = torch.Tensor


class ConfidenceDatasetItem(TypedDict):
    input_ids: Tensor
    labels: Tensor


class ConfidenceBatch(TypedDict):
    input_ids: Tensor
    attention_mask: Tensor
    prompt_lengths: Tensor
    labels: Tensor


class ConfidenceDataset(torch.utils.data.Dataset[ConfidenceDatasetItem]):
    """jsonl dataset with `sequence` and `labels` fields."""

    def __init__(self, path: Path, tokenizer: PromptAwareTokenizer, label_names: tuple[str, ...]) -> None:
        self.path = path
        self.tokenizer = tokenizer
        self.label_names = label_names
        self.rows = list(_stream_jsonl(path))
        if not self.rows:
            raise ValueError(f"empty confidence dataset: {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> ConfidenceDatasetItem:
        row = self.rows[index]
        sequence = row["sequence"]
        labels_by_name = row["labels"]
        if not isinstance(sequence, str) or not isinstance(labels_by_name, dict):
            raise ValueError(f"invalid confidence row at index {index}: expected sequence and labels")
        missing = [name for name in self.label_names if name not in labels_by_name]
        if missing:
            raise ValueError(f"confidence row at index {index} is missing labels: {missing}")
        return {
            "input_ids": torch.tensor(self.tokenizer.encode(sequence, add_special_tokens=False), dtype=torch.long),
            "labels": torch.tensor([float(labels_by_name[name]) for name in self.label_names], dtype=torch.float32),
        }


def collate_confidence_examples(
    batch: list[ConfidenceDatasetItem],
    *,
    pad_token_id: int,
    tokenizer: PromptAwareTokenizer,
) -> ConfidenceBatch:
    input_ids = [item["input_ids"] for item in batch]
    labels = torch.stack([item["labels"] for item in batch], dim=0)
    max_length = max(ids.size(0) for ids in input_ids)
    input_ids_BL = torch.full((len(input_ids), max_length), pad_token_id, dtype=torch.long)
    attention_mask_BL = torch.zeros((len(input_ids), max_length), dtype=torch.bool)
    for batch_idx, ids in enumerate(input_ids):
        input_ids_BL[batch_idx, : ids.size(0)] = ids
        attention_mask_BL[batch_idx, : ids.size(0)] = True
    prompt_lengths_B = torch.tensor(
        [tokenizer.find_prompt_end_index(ids.tolist()) for ids in input_ids], dtype=torch.long
    )
    return {
        "input_ids": input_ids_BL,
        "attention_mask": attention_mask_BL,
        "prompt_lengths": prompt_lengths_B,
        "labels": labels,
    }


def compute_confidence_loss(logits_BL: Tensor, labels_BL: Tensor, pos_weight_L: Tensor | None = None) -> Tensor:
    """multi-label bce loss for route confidence targets."""
    return F.binary_cross_entropy_with_logits(logits_BL, labels_BL.to(device=logits_BL.device), pos_weight=pos_weight_L)


def _stream_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rt", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"invalid json on line {line_number} in {path}") from e
