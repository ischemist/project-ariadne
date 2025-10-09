import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from directmultistep.training.config import TrainConfig
from directmultistep.training.logging import CSVLogger

type Tensor = torch.Tensor


def train_step(model: nn.Module, batch: dict[str, Tensor], pad_token_id: int) -> Tensor:
    """performs a single forward and loss calculation."""
    input_ids_BL = batch["input_ids"]
    attention_mask_BL = batch["attention_mask"]

    # forward pass using the attention mask
    logits_BLV = model(input_ids_BL=input_ids_BL[:, :-1], padding_mask_BL=attention_mask_BL[:, :-1])

    # prepare labels for loss calculation
    labels_BL = input_ids_BL.clone()
    labels_BL[labels_BL == pad_token_id] = -100  # cross_entropy ignores -100

    loss = F.cross_entropy(logits_BLV.reshape(-1, logits_BLV.size(-1)), labels_BL[:, 1:].reshape(-1))
    return loss


def evaluate(
    model: nn.Module, val_loader: DataLoader[dict[str, Tensor]], pad_token_id: int, accelerator: Accelerator
) -> float:
    """runs the evaluation loop."""
    model.eval()
    losses = []
    for batch in tqdm(val_loader, desc="evaluating", disable=not accelerator.is_local_main_process):
        with torch.no_grad():
            loss = train_step(model, batch, pad_token_id)
        losses.append(accelerator.gather(loss.repeat(len(batch["input_ids"]))))

    all_losses = torch.cat(losses)
    return torch.mean(all_losses).item()


def train(
    config: TrainConfig,
    accelerator: Accelerator,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    train_loader: DataLoader[dict[str, Tensor]],
    val_loader: DataLoader[dict[str, Tensor]],
    pad_token_id: int,
    logger: CSVLogger,
) -> None:
    """the main training engine."""
    global_step = 0
    tokens_processed = 0

    for epoch in range(config.max_epochs):
        model.train()
        progress_bar = tqdm(
            train_loader, disable=not accelerator.is_local_main_process, desc=f"epoch {epoch + 1}", dynamic_ncols=True
        )

        for batch in progress_bar:
            with accelerator.accumulate(model):
                loss = train_step(model, batch, pad_token_id)
                accelerator.backward(loss)

                if accelerator.sync_gradients and config.optimizer.grad_clip > 0:
                    accelerator.clip_grad_norm_(model.parameters(), config.optimizer.grad_clip)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if accelerator.is_main_process:
                tokens_in_batch = batch["attention_mask"].sum().item()
                tokens_processed += tokens_in_batch

                if global_step % config.log_every_n_steps == 0:
                    logs = {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "train_loss": loss.item(),
                        "lr": scheduler.get_last_lr()[0],
                        "tokens_processed": tokens_processed,
                    }
                    logger.log(logs)
                    progress_bar.set_postfix({"loss": loss.item()})

            global_step += 1

            # checkpointing based on steps
            if config.checkpoint.save_every_n_steps and global_step % config.checkpoint.save_every_n_steps == 0:
                accelerator.save_state(config.checkpoint_dir / f"step_{global_step}")

        # --- end of epoch ---
        accelerator.print(f"end of epoch {epoch + 1}. running validation...")
        val_loss = evaluate(model, val_loader, pad_token_id, accelerator)
        accelerator.print(f"validation loss: {val_loss:.4f}")

        if accelerator.is_main_process:
            logger.log({"epoch": epoch + 1, "step": global_step, "val_loss": val_loss})

        # checkpointing based on epochs
        if config.checkpoint.save_every_n_epochs and (epoch + 1) % config.checkpoint.save_every_n_epochs == 0:
            accelerator.save_state(config.checkpoint_dir / f"epoch_{epoch + 1}")
