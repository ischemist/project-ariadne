import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from tqdm import tqdm

from icariadne.data.io import save_text, save_yaml, stream_sequence_from_sexpr
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.exceptions import VocabularyError
from icariadne.logging import logger


@dataclass
class SequenceScanSummary:
    unique_tokens: set[str]
    lengths: list[int]
    total_tokens: int
    total_sequences: int

    @property
    def max_sequence_length(self) -> int:
        return max(self.lengths) if self.lengths else 0


def scan_sequence_files(
    *,
    paths: Iterable[Path],
    tokenizer: SExpressionTokenizer | None = None,
    write_lengths: bool = False,
) -> SequenceScanSummary:
    """tokenize sequence files, optionally materializing per-file length tensors."""
    tokenizer = tokenizer or SExpressionTokenizer()
    unique_tokens: set[str] = set()
    lengths: list[int] = []
    total_tokens = 0
    total_sequences = 0

    for file_path in paths:
        file_path = Path(file_path)
        file_lens: list[int] = []
        pbar = tqdm(
            stream_sequence_from_sexpr(file_path),
            desc=f"processing {file_path.name}",
            unit="route",
            dynamic_ncols=True,
        )
        for sexpr in pbar:
            tokens = tokenizer.tokenize(sexpr)
            token_count = len(tokens)
            unique_tokens.update(tokens)
            lengths.append(token_count)
            file_lens.append(token_count)
            total_tokens += token_count
            total_sequences += 1

        if write_lengths:
            lengths_path = file_path.with_suffix("") if file_path.suffix == ".gz" else file_path
            torch.save(torch.tensor(file_lens, dtype=torch.int32), lengths_path.with_suffix(".lengths.pt"))

    return SequenceScanSummary(
        unique_tokens=unique_tokens,
        lengths=lengths,
        total_tokens=total_tokens,
        total_sequences=total_sequences,
    )


def create_vocabulary_from_sequences(
    *,
    train_seq_folder: Path,
    eval_seq_folder: Path,
    test_seq_folder: Path,
    output_path: str | Path,
    version: float,
    description: str,
) -> None:
    """scan sequence corpora and materialize a vocabulary yaml with length metadata."""
    unique_tokens: set[str] = set()
    tokenizer = SExpressionTokenizer()
    all_seq_lens: list[int] = []
    train_seq_lens: list[int] = []

    def _process_split(paths: Iterable[Path], *, is_training_data: bool) -> int:
        summary = scan_sequence_files(paths=paths, tokenizer=tokenizer, write_lengths=True)
        unique_tokens.update(summary.unique_tokens)
        all_seq_lens.extend(summary.lengths)
        if is_training_data:
            train_seq_lens.extend(summary.lengths)
        return summary.total_tokens

    train_files = list(train_seq_folder.glob("*.sexpr.gz"))
    val_files = list(eval_seq_folder.glob("*.sexpr.gz"))
    n1_files = list((test_seq_folder / "n1").glob("*.sexpr.gz"))
    n5_files = list((test_seq_folder / "n5").glob("*.sexpr.gz"))
    total_train_tokens = _process_split(train_files, is_training_data=True)
    _process_split(val_files, is_training_data=False)
    _process_split(n1_files + n5_files, is_training_data=False)

    logger.info(f"there are {total_train_tokens:.3e} tokens in the primary training set.")

    unique_tokens.add(tokenizer.pad_token)
    special_tokens = [tokenizer.sos_token, tokenizer.eos_token, tokenizer.pad_token]
    missing_special = [token for token in special_tokens if token not in unique_tokens]
    if missing_special:
        raise VocabularyError(
            f"Special tokens missing from training sequences: {missing_special}. "
            f"This indicates that training data does not include these required tokens.",
            code="vocab.missing_special_tokens",
            context={"missing_tokens": missing_special},
        )

    missing_keywords = sorted(kw for kw in SExpressionTokenizer.STRUCTURAL_TOKENS if kw not in unique_tokens)
    if missing_keywords:
        logger.warning(
            "structural tokens absent from observed sequences will still be reserved in the vocabulary: "
            f"{missing_keywords}"
        )

    vocab_dict: dict[str, int] = {}
    idx = 0
    for special_token in special_tokens:
        vocab_dict[special_token] = idx
        idx += 1
    for keyword in sorted(SExpressionTokenizer.STRUCTURAL_TOKENS):
        vocab_dict[keyword] = idx
        idx += 1
    for token in sorted(unique_tokens):
        if token not in vocab_dict:
            vocab_dict[token] = idx
            idx += 1

    max_seq_len = max(all_seq_lens) if all_seq_lens else 0
    vocab_config = {
        "version": version,
        "description": description,
        "special_tokens": special_tokens,
        "vocab": vocab_dict,
        "metadata": {
            "max_sequence_length": max_seq_len,
            "total_train_tokens": total_train_tokens,
        },
    }

    output_path = Path(output_path)
    save_yaml(vocab_config, output_path, sort_keys=False)

    logger.info(f"Created vocabulary with {len(vocab_dict)} tokens at {output_path}")
    logger.info(f"Max sequence length: {max_seq_len}")

    torch.save(torch.tensor(train_seq_lens, dtype=torch.int32), train_seq_folder / "train-seq-lens.pt")
    torch.save(torch.tensor(all_seq_lens, dtype=torch.int32), train_seq_folder / "all-seq-lens.pt")


def choose_bucket_boundaries(lengths: npt.NDArray[np.int32], num_buckets: int) -> list[int]:
    """choose quantile-based bucket boundaries."""
    if len(lengths) == 0:
        return []
    quantiles = np.linspace(0, 1, num_buckets + 1)[1:]
    boundaries = np.quantile(lengths, quantiles, method="higher").astype(int)
    return [int(boundary) for boundary in np.unique(boundaries)]


def save_bucket_manifest(manifest: dict, path: Path) -> None:
    """save a bucket manifest with copy-friendly boundary output."""
    suggested_boundaries = manifest["suggested_boundaries"]
    placeholder = "__SUGGESTED_BOUNDARIES__"
    manifest_with_placeholder = {**manifest, "suggested_boundaries": placeholder}
    text = json.dumps(manifest_with_placeholder, indent=2)
    text = text.replace(json.dumps(placeholder), json.dumps(suggested_boundaries))
    save_text(f"{text}\n", path)


def align_to_multiple(n: int, m: int = 8) -> int:
    """round up to the nearest multiple."""
    return ((n + m - 1) // m) * m


def create_bucket_boundaries(
    *,
    lengths_file: Path,
    tail_split_percentile: float,
    num_head_buckets: int,
    num_tail_buckets: int,
) -> list[int]:
    """create aligned bucket boundaries from a length tensor."""
    logger.info(f"loading lengths from {lengths_file}...")
    lengths_np = torch.load(lengths_file).numpy()
    total_sequences = len(lengths_np)
    if total_sequences == 0:
        return []

    logger.info(f"loaded {total_sequences} sequence lengths.")
    tail_split_value = int(np.percentile(lengths_np, tail_split_percentile))
    head_lengths = lengths_np[lengths_np < tail_split_value]
    tail_lengths = lengths_np[lengths_np >= tail_split_value]

    logger.info(f"splitting data at the {tail_split_percentile:.0f}th percentile (length >= {tail_split_value})")
    logger.info(f"  head: {len(head_lengths)} samples (< {tail_split_value})")
    logger.info(f"  tail: {len(tail_lengths)} samples (>= {tail_split_value})")

    head_boundaries = choose_bucket_boundaries(head_lengths, num_head_buckets)
    tail_boundaries = choose_bucket_boundaries(tail_lengths, num_tail_buckets)
    combined_boundaries = sorted(set(head_boundaries + tail_boundaries))
    aligned_boundaries = [align_to_multiple(boundary) for boundary in combined_boundaries]
    deduped_boundaries = sorted(set(aligned_boundaries))

    boundaries_np = np.asarray(deduped_boundaries, dtype=lengths_np.dtype)
    bucket_indices = np.searchsorted(boundaries_np, lengths_np, side="left")
    valid_mask = bucket_indices < len(boundaries_np)
    counts_array = np.bincount(bucket_indices[valid_mask], minlength=len(boundaries_np))
    counts: Counter[int] = Counter(dict(zip(deduped_boundaries, counts_array.tolist(), strict=True)))

    logger.info("bucket distribution analysis:")
    logger.info(f"{'aligned max len':<15} | {'# samples':>12} | {'% of total':>12}")
    logger.info("-" * 45)

    distribution_analysis = []
    cumulative_samples = 0
    for boundary in deduped_boundaries:
        count = counts[boundary]
        percentage = (count / total_sequences) * 100
        cumulative_samples += count
        logger.info(f"{boundary:<15} | {count:>12} | {percentage:>11.2f}%")
        distribution_analysis.append(
            {
                "boundary": boundary,
                "count": count,
                "percentage": round(percentage, 4),
            }
        )

    logger.info("-" * 45)
    logger.info(f"{'total':<15} | {cumulative_samples:>12} | {100.0:>11.2f}%")

    manifest_path = lengths_file.parent / "bucketing.manifest.json"
    manifest = {
        "creation_timestamp_utc": datetime.now(UTC).isoformat(),
        "parameters": {
            "source_lengths_file": lengths_file.name,
            "tail_split_percentile": tail_split_percentile,
            "num_head_buckets": num_head_buckets,
            "num_tail_buckets": num_tail_buckets,
        },
        "summary": {
            "total_sequences": total_sequences,
            "head_count": len(head_lengths),
            "tail_count": len(tail_lengths),
            "tail_start_length": tail_split_value,
        },
        "suggested_boundaries": deduped_boundaries,
        "distribution_analysis": distribution_analysis,
    }
    save_bucket_manifest(manifest, manifest_path)
    logger.info(f"wrote bucketing analysis to {manifest_path}")
    logger.info(f"bucket_boundaries = {deduped_boundaries}")

    return deduped_boundaries
