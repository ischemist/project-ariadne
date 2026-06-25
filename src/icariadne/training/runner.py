from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from accelerate import Accelerator
from safetensors.torch import load_file
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from icariadne.data.dataset import (
    BucketSampler,
    IndexedSequenceDataset,
    StreamedSequenceDataset,
    collate_synthesis_routes,
)
from icariadne.data.io import load_vocab_config
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.exceptions import ConfigurationError, FileIOError
from icariadne.logging import logger as cli_logger
from icariadne.model import create_model
from icariadne.model.utils import load_compatible_state_dict
from icariadne.training.config import TrainConfig
from icariadne.training.engine import TrainingStateTracker, find_lr, train
from icariadne.training.logging import CSVLogger
from icariadne.training.optimizer import Muon
from icariadne.training.utils import find_latest_checkpoint, smooth_warmup_and_cosine_decay

torch.set_float32_matmul_precision("high")
# configure torch compile for dynamic shapes and performance.
torch._dynamo.config.dynamic_shapes = True


@dataclass(frozen=True)
class TrainRuntimeOptions:
    """runtime-only overrides for bounded experiments and compile profiling."""

    enable_torch_compile: bool = False
    torch_compile_mode: str = "default"
    torch_compile_dynamic: bool | None = None
    torch_compile_fullgraph: bool = False
    max_steps_override: int | None = None
    allowed_train_bucket_boundaries: tuple[int, ...] | None = None


def build_torch_compile_kwargs(runtime_options: TrainRuntimeOptions) -> dict[str, Any]:
    """builds the torch.compile kwargs from runtime options."""
    return {
        "dynamic": runtime_options.torch_compile_dynamic,
        "mode": runtime_options.torch_compile_mode,
        "fullgraph": runtime_options.torch_compile_fullgraph,
    }


def partition_parameters(model: nn.Module) -> list[dict[str, Any]]:
    """partitions model parameters into groups for the hybrid muon optimizer."""
    # these are the parameters that muon will handle. ONLY 2d weights.
    muon_params = []
    # all other params will be handled by adamw.
    adam_params_default = []
    adam_params_embeddings = []  # give embeddings their own group for different lr
    adam_params_head = []  # same for the lm head

    muon_param_names = {
        "attention.query.weight",
        "attention.key.weight",
        "attention.value.weight",
        "attention.projection.weight",
        "mlp.w1",
        "mlp.w2",
        "mlp.w3",
    }

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if "tok_embedding" in name or "pos_embedding" in name:
            adam_params_embeddings.append(p)
        elif "lm_head" in name or "confidence_head" in name:
            adam_params_head.append(p)
        # check if it's a 2d weight in a transformer block
        elif p.ndim == 2 and any(muon_name in name for muon_name in muon_param_names):
            muon_params.append(p)
        else:
            # everything else (biases, layernorm weights) goes to adam
            adam_params_default.append(p)

    cli_logger.info(
        f"partitioned params: {len(muon_params)} for muon, "
        f"{len(adam_params_default) + len(adam_params_embeddings) + len(adam_params_head)} for adamw."
    )
    param_groups = [
        {"params": muon_params, "use_muon": True},
        {"params": adam_params_default, "use_muon": False, "group_name": "adam_default"},
        {"params": adam_params_embeddings, "use_muon": False, "group_name": "adam_embed"},
        {"params": adam_params_head, "use_muon": False, "group_name": "adam_head"},
    ]
    return param_groups


def resolve_train_bucket_subset(
    lengths: torch.Tensor,
    bucket_boundaries: list[int],
    allowed_bucket_boundaries: tuple[int, ...],
) -> tuple[torch.Tensor, list[int]]:
    """
    selects dataset indices belonging only to the requested training buckets.
    """
    if not allowed_bucket_boundaries:
        raise ConfigurationError(
            "allowed_train_bucket_boundaries must not be empty.",
            code="config.allowed_train_bucket_boundaries_empty",
        )

    sorted_boundaries = sorted(bucket_boundaries)
    allowed_boundaries = sorted(allowed_bucket_boundaries)
    invalid_boundaries = [boundary for boundary in allowed_boundaries if boundary not in sorted_boundaries]
    if invalid_boundaries:
        raise ConfigurationError(
            "allowed_train_bucket_boundaries must be drawn from config.data.bucket_boundaries.",
            code="config.allowed_train_bucket_boundaries_invalid",
            context={
                "invalid_boundaries": invalid_boundaries,
                "available_boundaries": sorted_boundaries,
            },
        )

    boundary_tensor = torch.tensor(sorted_boundaries, dtype=lengths.dtype, device=lengths.device)
    bucket_ids = torch.bucketize(lengths, boundary_tensor, right=True)
    bucket_ids = torch.clamp(bucket_ids, max=len(sorted_boundaries) - 1)

    boundary_to_bucket_id = {boundary: idx for idx, boundary in enumerate(sorted_boundaries)}
    allowed_bucket_ids = torch.tensor(
        [boundary_to_bucket_id[boundary] for boundary in allowed_boundaries],
        dtype=bucket_ids.dtype,
        device=bucket_ids.device,
    )
    keep_mask = torch.isin(bucket_ids, allowed_bucket_ids)
    keep_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(1)
    if keep_indices.numel() == 0:
        raise ConfigurationError(
            "the requested train bucket subset excludes all training samples.",
            code="config.allowed_train_bucket_boundaries_empty_subset",
            context={
                "allowed_boundaries": allowed_boundaries,
            },
        )

    return keep_indices, allowed_boundaries


def launch_training(
    config: TrainConfig,
    dry_run: bool = False,
    *,
    runtime_options: TrainRuntimeOptions | None = None,
) -> None:
    """
    sets up and launches the training session from a config object.
    this is the main entry point for the training package.
    """
    runtime_options = runtime_options or TrainRuntimeOptions()
    # 1. setup accelerator and seed
    accelerator = Accelerator(gradient_accumulation_steps=config.gradient_accumulation_steps)
    torch.manual_seed(config.seed)

    training_state = TrainingStateTracker()
    accelerator.register_for_checkpointing(training_state)

    # 2. setup logging and checkpointing dirs
    if accelerator.is_main_process:
        config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config.metrics_dir.mkdir(parents=True, exist_ok=True)

    logger = CSVLogger(log_dir=config.metrics_dir)

    # 3. load tokenizer and data
    tokenizer = SExpressionTokenizer()
    # assuming a helper like this exists to load the vocab file
    tokenizer.set_vocab(load_vocab_config(config.data.vocab_name))
    assert tokenizer.vocab is not None
    vocab_size = len(tokenizer.vocab)
    if config.model.vocab_dim != vocab_size:
        raise ConfigurationError(
            "model vocab_dim does not match the configured tokenizer vocabulary size.",
            code="config.vocab_dim_mismatch",
            context={
                "run_name": config.run_name,
                "configured_vocab_name": config.data.vocab_name,
                "configured_vocab_dim": config.model.vocab_dim,
                "actual_vocab_dim": vocab_size,
            },
        )
    pad_token_id = tokenizer.vocab[tokenizer.pad_token]
    structural_token_ids = {tokenizer.vocab[token] for token in tokenizer.STRUCTURAL_TOKENS if token in tokenizer.vocab}
    right_paren_token_id: int | None = None
    spec_field_token_ids: dict[str, int] | None = None
    digit_token_ids: dict[int, int] | None = None
    active_spec_fields: set[str] = set()
    if config.direct_spec_field_ce is not None and config.direct_spec_field_ce.enabled:
        active_spec_fields.update(config.direct_spec_field_ce.fields)
    if config.numeric_spec_field_aux is not None and config.numeric_spec_field_aux.enabled:
        active_spec_fields.update(config.numeric_spec_field_aux.fields)
    if active_spec_fields:
        right_paren_token_id = tokenizer.vocab[")"]
        spec_field_token_ids = {field: tokenizer.vocab[field] for field in active_spec_fields}
    if config.numeric_spec_field_aux is not None and config.numeric_spec_field_aux.enabled:
        requested_values = {
            value
            for field in config.numeric_spec_field_aux.fields
            for value in config.numeric_spec_field_aux.values_by_field.get(field, [])
        }
        digit_token_ids = {
            value: tokenizer.vocab[str(value)]
            for value in requested_values
            if 0 <= value <= 9 and str(value) in tokenizer.vocab
        }

    cli_logger.info("Finished setting up utils")

    train_dataset = IndexedSequenceDataset(config.data.train_path, tokenizer)
    train_bucket_boundaries = list(config.data.bucket_boundaries)
    val_bucket_boundaries = list(config.data.bucket_boundaries)

    train_collate_fn = partial(
        collate_synthesis_routes,
        pad_token_id=pad_token_id,
        bucket_boundaries=train_bucket_boundaries,
        tokenizer=tokenizer,
    )
    val_collate_fn = partial(
        collate_synthesis_routes,
        pad_token_id=pad_token_id,
        bucket_boundaries=val_bucket_boundaries,
        tokenizer=tokenizer,
    )
    train_lengths_path = (
        train_dataset.data_path.with_suffix("") if train_dataset.data_path.suffix == ".gz" else train_dataset.data_path
    ).with_suffix(".lengths.pt")
    train_lengths = torch.load(train_lengths_path)

    if runtime_options.allowed_train_bucket_boundaries is not None:
        keep_indices, allowed_boundaries = resolve_train_bucket_subset(
            train_lengths,
            config.data.bucket_boundaries,
            runtime_options.allowed_train_bucket_boundaries,
        )
        train_dataset = Subset(train_dataset, keep_indices.tolist())
        train_lengths = train_lengths[keep_indices]
        train_bucket_boundaries = allowed_boundaries
        train_collate_fn = partial(
            collate_synthesis_routes,
            pad_token_id=pad_token_id,
            bucket_boundaries=train_bucket_boundaries,
            tokenizer=tokenizer,
        )
        accelerator.print(
            "runtime override: restricting training to bucket boundaries "
            f"{train_bucket_boundaries} ({keep_indices.numel():,} sequences)."
        )

    torch._dynamo.config.recompile_limit = len(train_bucket_boundaries) + 4  # type: ignore
    train_sampler = BucketSampler(train_lengths, train_bucket_boundaries, config.data.batch_size, drop_last=True)

    dataloader_kwargs: dict[str, Any] = {
        "num_workers": config.data.num_workers,
        "pin_memory": accelerator.device.type == "cuda",
    }
    if config.data.num_workers > 0:
        dataloader_kwargs["persistent_workers"] = True

    cli_logger.info("Loaded training and validation datasets")
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=train_collate_fn,
        **dataloader_kwargs,
    )

    eval_loaders: dict[str, dict[str, DataLoader[Any]]] = {}
    for split_name, paths in config.data.loss_eval_paths.items():
        eval_loaders[split_name] = {}
        for name, path in paths.items():
            eval_dataset = IndexedSequenceDataset(path, tokenizer)
            eval_lengths_path = (
                eval_dataset.data_path.with_suffix("")
                if eval_dataset.data_path.suffix == ".gz"
                else eval_dataset.data_path
            ).with_suffix(".lengths.pt")
            eval_lengths = torch.load(eval_lengths_path)
            eval_sampler = BucketSampler(eval_lengths, config.data.bucket_boundaries, config.data.val_batch_size)
            eval_loaders[split_name][name] = DataLoader(
                eval_dataset,
                batch_sampler=eval_sampler,
                collate_fn=val_collate_fn,
                **dataloader_kwargs,
            )

    # 4. build model, optimizer, and scheduler
    model = create_model(config.model)
    # ---initialize from pretrained weights ---
    if config.initial_weights_path is not None:
        # check that we aren't about to resume a run, which would overwrite these weights.
        if not find_latest_checkpoint(config.checkpoint_dir):
            accelerator.print(f"initializing model from weights at: {config.initial_weights_path}")
            # we expect a path to a checkpoint *folder*, so we grab the model file from it.
            model_weights_file = config.initial_weights_path / "model.safetensors"
            if not model_weights_file.exists():
                raise FileIOError(
                    f"model.safetensors not found in {config.initial_weights_path}",
                    code="io.not_found",
                    context={"path": str(model_weights_file)},
                )
            state_dict = load_file(model_weights_file, device="cpu")
            missing_keys, unexpected_keys = load_compatible_state_dict(model, state_dict)
            if missing_keys:
                accelerator.print("weights not loaded from checkpoint:", missing_keys)
            if unexpected_keys:
                accelerator.print("checkpoint weights not used by model:", unexpected_keys)
        else:
            accelerator.print("checkpoint found for current run, skipping initial_weights_path.")
    #
    optimizer: torch.optim.Optimizer
    if config.optimizer.use_muon:
        param_groups = partition_parameters(model)
        opt_config = config.optimizer

        # configure lrs for each adam group
        for group in param_groups:
            if not group["use_muon"]:
                group_name = group.pop("group_name")
                group["lr"] = opt_config.adam_lrs.get(group_name, opt_config.adam_lrs["default"])
                group["weight_decay"] = opt_config.weight_decay

        # configure muon group
        for group in param_groups:
            if group["use_muon"]:
                group["lr"] = opt_config.muon_lr
                group["weight_decay"] = opt_config.weight_decay
                group["momentum"] = opt_config.muon_momentum

        optimizer = Muon(param_groups)
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=config.optimizer.adam_lrs["default"],
            weight_decay=config.optimizer.weight_decay,
        )

    # 4a. calculate step-based schedule from token-based config
    avg_seq_len = train_lengths.float().mean().item()
    accelerator.print(f"average sequence length estimated at: {avg_seq_len:.2f}")
    # global batch size in tokens = per_gpu_batch_size * avg_len * grad_accum * num_gpus
    gbs_tokens = config.data.batch_size * avg_seq_len * config.gradient_accumulation_steps * accelerator.num_processes
    accelerator.print(f"global batch size (gbs) in tokens: {gbs_tokens:,.0f}")

    max_steps = int(config.total_tokens_to_train // gbs_tokens)
    warmup_steps = int(config.optimizer.warmup_tokens // gbs_tokens)
    decay_steps = int(config.optimizer.decay_tokens // gbs_tokens)

    if runtime_options.max_steps_override is not None:
        if runtime_options.max_steps_override <= 0:
            raise ConfigurationError(
                "max_steps_override must be > 0.",
                code="config.max_steps_override_invalid",
                context={"max_steps_override": runtime_options.max_steps_override},
            )
        original_max_steps = max_steps
        max_steps = min(max_steps, runtime_options.max_steps_override)
        accelerator.print(f"runtime override: limiting max_steps to {max_steps} (from {original_max_steps}).")

    cooldown_steps = max(0, max_steps - warmup_steps - decay_steps)
    accelerator.print(f"training schedule: {max_steps=}, {warmup_steps=}, {decay_steps=}")
    if max_steps < warmup_steps + decay_steps:
        accelerator.print("runtime-bounded run truncates the configured warmup/decay schedule before min_lr hold.")
    else:
        accelerator.print(f"model will train for {cooldown_steps} steps at min_lr.")

    if dry_run:
        accelerator.print("\n--- DRY RUN COMPLETE ---")
        accelerator.print("execution plan based on config:")
        accelerator.print(f"  - run name: {config.run_name}")
        accelerator.print(f"  - model vocab size: {config.model.vocab_dim}")
        accelerator.print(f"  - total tokens to train: {config.total_tokens_to_train:,}")
        accelerator.print(f"  - global batch size (tokens): {gbs_tokens:,.0f}")
        accelerator.print(f"  - max steps: {max_steps:,}")
        accelerator.print(f"  - warmup steps: {warmup_steps:,}")
        accelerator.print(f"  - decay steps: {decay_steps:,}")
        accelerator.print(f"  - cooldown steps: {cooldown_steps:,}")
        accelerator.print("\nexiting without launching training.")
        return

    lr_schedule_fn = smooth_warmup_and_cosine_decay(
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        decay_factor=config.optimizer.decay_factor,
    )
    scheduler = LambdaLR(optimizer, lr_lambda=lr_schedule_fn)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 5. prepare with accelerator
    eval_loader_items = [
        (split_name, name, loader) for split_name, loaders in eval_loaders.items() for name, loader in loaders.items()
    ]
    model, optimizer, scheduler, train_loader, *prepared_eval_loaders = accelerator.prepare(
        model, optimizer, scheduler, train_loader, *(loader for _, _, loader in eval_loader_items)
    )
    eval_loaders = {}
    for (split_name, name, _), loader in zip(eval_loader_items, prepared_eval_loaders, strict=True):
        eval_loaders.setdefault(split_name, {})[name] = loader
    accelerator.register_for_checkpointing(train_sampler)
    cli_logger.info("Executed accelerator preparation")

    # 6. load checkpoint if available
    latest_checkpoint = find_latest_checkpoint(config.checkpoint_dir)
    if latest_checkpoint:
        accelerator.print(f"resuming training from checkpoint: {latest_checkpoint}")
        accelerator.load_state(str(latest_checkpoint))
        accelerator.print(f"resumed. global_step is now {training_state.global_step}")
        config.checkpoint.resume_from = str(latest_checkpoint)

    if runtime_options.enable_torch_compile:
        compile_kwargs = build_torch_compile_kwargs(runtime_options)
        accelerator.print(
            "runtime override: enabling torch.compile("
            f"dynamic={compile_kwargs['dynamic']}, "
            f"mode='{compile_kwargs['mode']}', "
            f"fullgraph={compile_kwargs['fullgraph']})."
        )
        model = torch.compile(model, **compile_kwargs)

    # 7. launch training engine
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        eval_loaders=eval_loaders,
        pad_token_id=pad_token_id,
        structural_token_ids=structural_token_ids,
        logger=logger,
        training_state=training_state,
        n_params=n_params,
        max_steps=max_steps,
        spec_field_token_ids=spec_field_token_ids,
        digit_token_ids=digit_token_ids,
        right_paren_token_id=right_paren_token_id,
    )


def launch_lr_finder(config: TrainConfig) -> None:
    """sets up and launches the lr range test."""
    if config.lr_finder is None:
        raise ConfigurationError(
            "TrainConfig must have an 'lr_finder' section to run the lr finder.",
            code="training.lr_finder_config_missing",
            context={"run_name": config.run_name},
        )

    # 1. setup accelerator and seed
    accelerator = Accelerator()
    torch.manual_seed(config.seed)

    # 2. setup logging dir
    if accelerator.is_main_process:
        config.metrics_dir.mkdir(parents=True, exist_ok=True)

    # 3. load tokenizer and data
    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config(config.data.vocab_name))
    assert tokenizer.vocab is not None
    pad_token_id = tokenizer.vocab[tokenizer.pad_token]

    train_dataset = StreamedSequenceDataset(
        config.data.train_file_gz, tokenizer, manifest_path=config.data.train_manifest
    )
    collate_fn = partial(
        collate_synthesis_routes,
        pad_token_id=pad_token_id,
        tokenizer=tokenizer,
        bucket_boundaries=config.data.bucket_boundaries,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=accelerator.device.type == "cuda",
        persistent_workers=config.data.num_workers > 0,
    )

    # 4. build model
    model = create_model(config.model)

    # 5. launch lr finder engine
    find_lr(
        config=config,
        accelerator=accelerator,
        model=model,
        train_loader=train_loader,
        pad_token_id=pad_token_id,
    )
