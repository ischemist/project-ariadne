from functools import partial

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from directmultistep.data.dataset import (
    BucketSampler,
    IndexedSequenceDataset,
    StreamedSequenceDataset,
    collate_synthesis_routes,
)
from directmultistep.data.io import load_vocab_config
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.logging import logger as cli_logger
from directmultistep.model import create_model
from directmultistep.training.config import TrainConfig
from directmultistep.training.engine import TrainingStateTracker, find_lr, train
from directmultistep.training.logging import CSVLogger
from directmultistep.training.utils import find_latest_checkpoint, warmup_and_cosine_decay


def launch_training(config: TrainConfig) -> None:
    """
    sets up and launches the training session from a config object.
    this is the main entry point for the training package.
    """
    # 1. setup accelerator and seed
    accelerator = Accelerator()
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
    pad_token_id = tokenizer.vocab[tokenizer.pad_token]

    cli_logger.info("Finished setting up utils")

    train_dataset = IndexedSequenceDataset(config.data.train_path, tokenizer)
    val_dataset = IndexedSequenceDataset(config.data.val_path, tokenizer)

    collate_fn = partial(collate_synthesis_routes, pad_token_id=pad_token_id)
    train_lengths = torch.load(config.data.train_path.with_suffix(".sexpr.lengths"))
    val_lengths = torch.load(config.data.val_path.with_suffix(".sexpr.lengths"))
    # train_lengths = [len(train_dataset[i]["input_ids"]) for i in range(len(train_dataset))]
    # val_lengths = [len(val_dataset[i]["input_ids"]) for i in range(len(val_dataset))]

    torch._dynamo.config.recompile_limit = len(config.data.bucket_boundaries) + 4  # type: ignore
    train_sampler = BucketSampler(train_lengths, config.data.bucket_boundaries, config.data.batch_size)
    val_sampler = BucketSampler(val_lengths, config.data.bucket_boundaries, config.data.batch_size)

    cli_logger.info("Loaded training and validation datasets")
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # 4. build model, optimizer, and scheduler
    model = create_model(config.model)

    optimizer = AdamW(
        model.parameters(),
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
    )

    lr_schedule_fn = warmup_and_cosine_decay(
        warmup_steps=config.optimizer.warmup_steps,
        decay_steps=config.optimizer.decay_steps,
        decay_factor=config.optimizer.decay_factor,
    )
    scheduler = LambdaLR(optimizer, lr_lambda=lr_schedule_fn)

    # 5. prepare with accelerator
    model, optimizer, scheduler, train_loader, val_loader = accelerator.prepare(
        model, optimizer, scheduler, train_loader, val_loader
    )
    cli_logger.info("Executed accelerator preparation")

    # 6. load checkpoint if available
    latest_checkpoint = find_latest_checkpoint(config.checkpoint_dir)
    if latest_checkpoint:
        accelerator.print(f"resuming training from checkpoint: {latest_checkpoint}")
        import numpy

        with torch.serialization.safe_globals([numpy._core.multiarray.scalar, numpy.dtypes.Float64DType]):
            accelerator.load_state(str(latest_checkpoint))
        accelerator.print(f"resumed. global_step is now {training_state.global_step}")
        config.checkpoint.resume_from = str(latest_checkpoint)

    # 7. launch training engine
    train(
        config=config,
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        pad_token_id=pad_token_id,
        logger=logger,
        training_state=training_state,
    )


def launch_lr_finder(config: TrainConfig) -> None:
    """sets up and launches the lr range test."""
    if config.lr_finder is None:
        raise ValueError("TrainConfig must have an 'lr_finder' section to run the lr finder.")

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
    collate_fn = partial(collate_synthesis_routes, pad_token_id=pad_token_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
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
