"""
train the optional sequence-level confidence head from offline candidate labels.

example:
    uv run scripts/training/train-confidence-head.py \
        --template-run-folder data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3 \
        --checkpoint data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3/training/checkpoints/tokens_19957859414 \
        --dataset data/confidence/t-parent-mkt-cnv-160.jsonl.gz \
        --output-dir data/logbooks/confidence-t-parent/training/checkpoints/tokens_19957859414 \
        --labels route_valid task_valid solv_0 matches_acceptable
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from icariadne.data.io import load_vocab_config
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.model import create_model
from icariadne.model.config import ModelConfig
from icariadne.model.utils import load_compatible_state_dict
from icariadne.training.confidence import ConfidenceDataset, collate_confidence_examples, compute_confidence_loss

BASE_DIR = Path(__file__).resolve().parents[2]
LOGBOOK_ROOT = BASE_DIR / "data" / "logbooks"
DEFAULT_LABELS = ("route_valid", "task_valid", "solv_0", "matches_acceptable")


def main() -> None:
    parser = argparse.ArgumentParser(description="train an optional ariadne confidence head")
    parser.add_argument("--template-run-folder", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--labels", nargs="*", default=list(DEFAULT_LABELS))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--unfreeze-trunk", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {args.output_dir}. pass --overwrite to replace it.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    template_run_folder = _resolve_run_folder(args.template_run_folder)
    model_config, vocab_name = _load_model_config(template_run_folder, tuple(args.labels))
    model = create_model(model_config)
    state_dict = load_file(args.checkpoint / "model.safetensors", device="cpu")
    missing_keys, unexpected_keys = load_compatible_state_dict(model, state_dict)
    print(f"loaded trunk checkpoint; missing={missing_keys}, unexpected={unexpected_keys}")

    if not args.unfreeze_trunk:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("confidence_head.")

    tokenizer = SExpressionTokenizer()
    tokenizer.set_vocab(load_vocab_config(vocab_name))
    assert tokenizer.vocab is not None
    dataset = ConfidenceDataset(args.dataset, tokenizer, tuple(args.labels))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=partial(
            collate_confidence_examples,
            pad_token_id=tokenizer.vocab[tokenizer.pad_token],
            tokenizer=tokenizer,
        ),
    )

    device = torch.device(args.device)
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=args.lr)

    step = 0
    for epoch in range(args.epochs):
        progress = tqdm(loader, desc=f"confidence epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            input_ids_BL = batch["input_ids"].to(device)
            attention_mask_BL = batch["attention_mask"].to(device)
            prompt_lengths_B = batch["prompt_lengths"].to(device)
            labels_BL = batch["labels"].to(device)

            logits_BL = model.confidence_logits(
                input_ids_BL=input_ids_BL,
                padding_mask_BL=attention_mask_BL,
                prompt_lengths_B=prompt_lengths_B,
                pooling=model_config.confidence_head_pooling,
            )
            loss = compute_confidence_loss(logits_BL, labels_BL)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            progress.set_postfix({"loss": f"{loss.item():.4f}"})
            if args.max_steps is not None and step >= args.max_steps:
                break
        if args.max_steps is not None and step >= args.max_steps:
            break

    save_file(model.state_dict(), args.output_dir / "model.safetensors")
    with open(args.output_dir / "confidence-head-manifest.json", "w") as f:
        json.dump(
            {
                "action": "scripts/training/train-confidence-head.py",
                "template_run_folder": str(template_run_folder),
                "checkpoint": str(args.checkpoint),
                "dataset": str(args.dataset),
                "vocab_name": vocab_name,
                "labels": list(args.labels),
                "epochs": args.epochs,
                "steps": step,
                "lr": args.lr,
                "freeze_trunk": not args.unfreeze_trunk,
            },
            f,
            indent=2,
        )
        f.write("\n")
    with open(args.output_dir / "model-config.yaml", "w") as f:
        yaml.safe_dump(model_config.model_dump(mode="json"), f, sort_keys=False)
    print(f"wrote {args.output_dir / 'model.safetensors'}")


def _resolve_run_folder(run_folder: Path) -> Path:
    if run_folder.is_absolute():
        return run_folder
    return LOGBOOK_ROOT / run_folder


def _load_model_config(run_folder: Path, labels: tuple[str, ...]) -> tuple[ModelConfig, str]:
    config_path = run_folder / "config.yaml"
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)
    model_config = ModelConfig.model_validate(config_dict["model"])
    model_config = model_config.model_copy(update={"confidence_head_labels": labels})
    return model_config, str(config_dict["data"]["vocab_name"])


if __name__ == "__main__":
    main()
