"""
average model weights from multiple ariadne checkpoints.

example:
    uv run scripts/training/soup-checkpoints.py \
        --checkpoint data/logbooks/run-a/training/checkpoints/tokens_25000000 \
        --checkpoint data/logbooks/run-b/training/checkpoints/tokens_25000000 \
        --output-dir data/logbooks/soup-a-b/training/checkpoints/tokens_25000000
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MODEL_FILENAME = "model.safetensors"


def main() -> None:
    parser = argparse.ArgumentParser(description="average model.safetensors files from checkpoint folders")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    checkpoint_dirs = args.checkpoint
    if len(checkpoint_dirs) < 2:
        raise ValueError("at least two --checkpoint folders are required.")
    if args.output_dir.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {args.output_dir}. pass --overwrite to replace it.")
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    state_dicts = [_load_checkpoint_state(path) for path in checkpoint_dirs]
    averaged_state = _average_state_dicts(state_dicts)
    save_file(averaged_state, args.output_dir / MODEL_FILENAME)
    _write_manifest(args.output_dir, checkpoint_dirs)
    print(f"wrote averaged checkpoint to {args.output_dir}")


def _load_checkpoint_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    model_path = checkpoint_dir / MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"missing {MODEL_FILENAME}: {model_path}")
    return load_file(model_path, device="cpu")


def _average_state_dicts(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    reference_keys = set(state_dicts[0])
    for state_dict in state_dicts[1:]:
        if set(state_dict) != reference_keys:
            missing = sorted(reference_keys - set(state_dict))
            extra = sorted(set(state_dict) - reference_keys)
            raise ValueError(f"checkpoint key mismatch; missing={missing[:10]}, extra={extra[:10]}")

    averaged = {}
    for key in sorted(reference_keys):
        tensors = [state_dict[key] for state_dict in state_dicts]
        reference_shape = tensors[0].shape
        reference_dtype = tensors[0].dtype
        if any(tensor.shape != reference_shape for tensor in tensors):
            raise ValueError(f"shape mismatch for {key}: {[tuple(tensor.shape) for tensor in tensors]}")
        if not torch.is_floating_point(tensors[0]):
            if any(not torch.equal(tensor, tensors[0]) for tensor in tensors[1:]):
                raise ValueError(f"non-floating tensor differs across checkpoints: {key}")
            averaged[key] = tensors[0]
            continue
        stacked = torch.stack([tensor.to(torch.float32) for tensor in tensors], dim=0)
        averaged[key] = stacked.mean(dim=0).to(reference_dtype)
    return averaged


def _write_manifest(output_dir: Path, checkpoint_dirs: list[Path]) -> None:
    manifest = {
        "action": "scripts/training/soup-checkpoints.py",
        "checkpoints": [str(path) for path in checkpoint_dirs],
        "model_file": MODEL_FILENAME,
    }
    with open(output_dir / "soup-manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
