# ruff: noqa: E402

"""
usage examples:

    uv run scripts/training/profile-training-pipeline.py \
        --sequence-path data/processed/retrocast/paroutes/v2026-05-12/reaction-holdout-n1-n5/eval-sequences/val-query.sexpr.gz \
        --vocab-name v5_reaction_holdout_sexp_dms \
        --batch-size 32 \
        --num-workers 4 \
        --bucket-boundaries 192 232 256 288 312 352 400 520 544 584 640 1208 \
        --cold-dataset-init

    uv run scripts/training/profile-training-pipeline.py \
        --config-path data/logbooks/archive/r3-causal-12x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3/config.yaml \
        --sequence-path data/processed/retrocast/paroutes/v2026-05-12/reaction-holdout-n1-n5/eval-sequences/val-query.sexpr.gz \
        --vocab-name v5_reaction_holdout_sexp_dms \
        --profile-model
"""

import time

SCRIPT_START = time.perf_counter()

import argparse
import random
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader

from directmultistep.data.dataset import BucketSampler, IndexedSequenceDataset, collate_synthesis_routes
from directmultistep.data.io import load_vocab_config, sequence_lengths_path
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.model import create_model
from directmultistep.training.config import TrainConfig
from directmultistep.training.engine import _compute_moe_aux_loss, _get_logits_and_labels

IMPORTS_DONE = time.perf_counter()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="profile training pipeline startup, data loading, and model steps.")
    parser.add_argument(
        "--config-path", type=Path, default=None, help="optional training config yaml to source defaults."
    )
    parser.add_argument(
        "--sequence-path", type=Path, default=None, help="sequence file to profile (.sexpr or .sexpr.gz)."
    )
    parser.add_argument("--vocab-name", type=str, default=None, help="vocab config name.")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size for loader profiling.")
    parser.add_argument("--num-workers", type=int, default=None, help="number of dataloader workers.")
    parser.add_argument("--bucket-boundaries", nargs="*", type=int, default=None, help="bucket boundaries.")
    parser.add_argument(
        "--samples", type=int, default=1024, help="number of random items to sample for microbenchmarks."
    )
    parser.add_argument("--loader-batches", type=int, default=200, help="number of dataloader batches to iterate.")
    parser.add_argument("--step-iters", type=int, default=20, help="number of model steps to benchmark.")
    parser.add_argument(
        "--device", type=str, default="cpu", help="device for model-step profiling, e.g. cpu or cuda:0."
    )
    parser.add_argument("--cold-dataset-init", action="store_true", help="delete plaintext/index sidecars before init.")
    parser.add_argument(
        "--profile-model", action="store_true", help="benchmark forward/backward/optimizer on one batch."
    )
    return parser.parse_args()


def _load_config(config_path: Path | None) -> TrainConfig | None:
    if config_path is None:
        return None

    with open(config_path, encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)
    return TrainConfig.model_validate(config_dict)


def _resolve_profile_inputs(args: argparse.Namespace, config: TrainConfig | None) -> dict[str, Any]:
    sequence_path = args.sequence_path
    vocab_name = args.vocab_name
    batch_size = args.batch_size
    num_workers = args.num_workers
    bucket_boundaries = args.bucket_boundaries

    if config is not None:
        sequence_path = sequence_path or config.data.train_path
        vocab_name = vocab_name or config.data.vocab_name
        batch_size = batch_size or config.data.batch_size
        num_workers = num_workers if num_workers is not None else config.data.num_workers
        bucket_boundaries = bucket_boundaries or config.data.bucket_boundaries

    if sequence_path is None:
        raise ValueError("--sequence-path is required when --config-path does not provide one.")
    if vocab_name is None:
        raise ValueError("--vocab-name is required when --config-path does not provide one.")
    if batch_size is None:
        raise ValueError("--batch-size is required when --config-path does not provide one.")
    if num_workers is None:
        num_workers = 0
    if bucket_boundaries is None or not bucket_boundaries:
        raise ValueError("--bucket-boundaries is required when --config-path does not provide them.")

    return {
        "sequence_path": sequence_path,
        "vocab_name": vocab_name,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "bucket_boundaries": sorted(bucket_boundaries),
    }


def _remove_sidecars_for_cold_init(sequence_path: Path) -> None:
    if sequence_path.suffix == ".gz":
        plain_path = sequence_path.with_suffix("")
        plain_path.unlink(missing_ok=True)
    else:
        plain_path = sequence_path
    plain_path.with_suffix(".idx.npy").unlink(missing_ok=True)


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _format_ms(value: float) -> str:
    return f"{value:9.3f} ms"


def _format_rate(count: float, seconds: float, unit: str) -> str:
    if seconds == 0:
        return f"inf {unit}/s"
    return f"{count / seconds:,.1f} {unit}/s"


def main() -> None:
    args = _parse_args()
    config = _load_config(args.config_path)
    resolved = _resolve_profile_inputs(args, config)

    sequence_path: Path = resolved["sequence_path"]
    vocab_name: str = resolved["vocab_name"]
    batch_size: int = resolved["batch_size"]
    num_workers: int = resolved["num_workers"]
    bucket_boundaries: list[int] = resolved["bucket_boundaries"]

    if args.cold_dataset_init:
        _remove_sidecars_for_cold_init(sequence_path)

    timings_ms: dict[str, float] = {
        "imports": (IMPORTS_DONE - SCRIPT_START) * 1000,
    }

    t0 = time.perf_counter()
    vocab = load_vocab_config(vocab_name)
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(vocab)
    timings_ms["vocab_and_tokenizer"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    dataset = IndexedSequenceDataset(sequence_path, tokenizer)
    timings_ms["dataset_init"] = (time.perf_counter() - t0) * 1000

    lengths_path = sequence_lengths_path(dataset.data_path)
    if not lengths_path.exists():
        raise FileNotFoundError(f"sequence lengths sidecar not found: {lengths_path}")

    t0 = time.perf_counter()
    lengths = torch.load(lengths_path)
    timings_ms["lengths_load"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    sampler = BucketSampler(lengths, bucket_boundaries, batch_size, drop_last=True)
    timings_ms["sampler_init"] = (time.perf_counter() - t0) * 1000

    sample_count = min(args.samples, len(dataset))
    sample_indices = [random.randrange(len(dataset)) for _ in range(sample_count)]

    t0 = time.perf_counter()
    sample_items = [dataset[idx] for idx in sample_indices]
    timings_ms[f"getitem_x{sample_count}"] = (time.perf_counter() - t0) * 1000

    collate_fn = partial(
        collate_synthesis_routes,
        pad_token_id=tokenizer.pad_token_id,
        tokenizer=tokenizer,
        bucket_boundaries=bucket_boundaries,
    )
    collate_batch = sample_items[:batch_size]
    t0 = time.perf_counter()
    collated = collate_fn(collate_batch)
    timings_ms[f"collate_x{len(collate_batch)}"] = (time.perf_counter() - t0) * 1000

    dataloader_kwargs: dict[str, Any] = {
        "batch_sampler": sampler,
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": args.device.startswith("cuda"),
    }
    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True

    t0 = time.perf_counter()
    loader = DataLoader(dataset, **dataloader_kwargs)
    timings_ms["dataloader_build"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    loader_iter = iter(loader)
    first_batch = next(loader_iter)
    timings_ms["first_batch"] = (time.perf_counter() - t0) * 1000

    remaining_batches = max(0, min(args.loader_batches - 1, len(sampler) - 1))
    total_loader_tokens = int(first_batch["num_tokens"]) if isinstance(first_batch["num_tokens"], int) else 0
    t0 = time.perf_counter()
    for _ in range(remaining_batches):
        batch = next(loader_iter)
        if isinstance(batch["num_tokens"], int):
            total_loader_tokens += batch["num_tokens"]
    loader_iter_seconds = time.perf_counter() - t0

    print(f"sequence_path:      {dataset.data_path}")
    print(f"vocab_name:         {vocab_name}")
    print(f"dataset_size:       {len(dataset):,}")
    print(f"sample_count:       {sample_count:,}")
    print(f"sample_avg_tokens:  {sum(item['input_ids'].numel() for item in sample_items) / sample_count:.2f}")
    print(f"collate_tokens:     {collated['num_tokens']}")
    print()
    print("startup + cpu data path")
    for name in (
        "imports",
        "vocab_and_tokenizer",
        "dataset_init",
        "lengths_load",
        "sampler_init",
        "dataloader_build",
        "first_batch",
    ):
        print(f"  {name:<20} {_format_ms(timings_ms[name])}")
    print(f"  {'getitem':<20} {_format_ms(timings_ms[f'getitem_x{sample_count}'])}  ({sample_count:,} items)")
    print(f"  {'collate':<20} {_format_ms(timings_ms[f'collate_x{len(collate_batch)}'])}  ({len(collate_batch)} items)")
    print(
        f"  {'loader_steady':<20} {_format_ms(loader_iter_seconds * 1000)}  "
        f"({remaining_batches:,} batches, {_format_rate(total_loader_tokens, loader_iter_seconds, 'tok')})"
    )

    if args.profile_model:
        if config is None:
            raise ValueError("--profile-model currently requires --config-path so the model config is known.")

        device = torch.device(args.device)
        model = create_model(config.model).to(device)
        optimizer = AdamW(model.parameters(), lr=1e-4)
        model.train()

        batch_for_model = {
            "input_ids": first_batch["input_ids"].to(device, non_blocking=True),
            "attention_mask": first_batch["attention_mask"].to(device, non_blocking=True),
            "prompt_lengths": first_batch["prompt_lengths"].to(device, non_blocking=True),
        }
        max_token_id = int(batch_for_model["input_ids"].max().item())
        if max_token_id >= config.model.vocab_dim:
            raise ValueError(
                "model vocab_dim is smaller than the token ids in the profiled batch. "
                f"max_token_id={max_token_id}, vocab_dim={config.model.vocab_dim}."
            )
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device):
                logits_BLV, labels_BL, aux_outputs = _get_logits_and_labels(
                    model, batch_for_model, tokenizer.pad_token_id
                )
                ce_loss = torch.nn.functional.cross_entropy(
                    logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL.reshape(-1)
                )
                aux_loss = _compute_moe_aux_loss(aux_outputs) if aux_outputs else torch.tensor(0.0, device=device)
                loss = ce_loss + aux_loss
            loss.backward()
            optimizer.step()

        _sync_if_needed(device)
        t0 = time.perf_counter()
        for _ in range(args.step_iters):
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device):
                logits_BLV, labels_BL, aux_outputs = _get_logits_and_labels(
                    model, batch_for_model, tokenizer.pad_token_id
                )
                ce_loss = torch.nn.functional.cross_entropy(
                    logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL.reshape(-1)
                )
                aux_loss = _compute_moe_aux_loss(aux_outputs) if aux_outputs else torch.tensor(0.0, device=device)
                loss = ce_loss + aux_loss
            loss.backward()
            optimizer.step()
        _sync_if_needed(device)
        step_seconds = time.perf_counter() - t0
        batch_tokens = int(batch_for_model["attention_mask"].sum().item())

        print()
        print("model step")
        print(f"  {'device':<20} {device}")
        print(f"  {'step_avg':<20} {_format_ms(step_seconds * 1000 / args.step_iters)}")
        print(f"  {'throughput':<20} {_format_rate(batch_tokens * args.step_iters, step_seconds, 'tok')}")


if __name__ == "__main__":
    main()
