"""
Usage:
    CUDA_VISIBLE_DEVICES=0 accelerate launch scripts/training/run-train.py --run-folder r2-causal-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-4
    CUDA_VISIBLE_DEVICES=1 accelerate launch scripts/training/run-train.py --run-folder r2-causal-68x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-4

    CUDA_VISIBLE_DEVICES=2 accelerate launch scripts/training/run-train.py --run-folder r2-causal-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=3e-4
    CUDA_VISIBLE_DEVICES=3 accelerate launch scripts/training/run-train.py --run-folder r2-causal-68x3-0x0-256-T-TL-TLSe-TSe-muon-lr=3e-4

    uv run scripts/training/run-train.py --run-folder 24x3-2x4-256-TLSe --dry-run
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.training.config import TrainConfig
from directmultistep.training.runner import launch_training
from directmultistep.training.utils import vibe_check_config_and_path

base_dir = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="run a training session from a yaml config.")
    parser.add_argument(
        "--run-folder",
        type=Path,
        required=True,
        help="path to the run folder.",
    )
    parser.add_argument("--dry-run", action="store_true", help="run in dry mode")
    args = parser.parse_args()

    # load config from yaml
    config_path = base_dir / "data" / "logbooks" / args.run_folder / "config.yaml"
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    # validate and build the config object
    config = TrainConfig.model_validate(config_dict)

    try:
        run_folder_path = config_path.parent
        vibe_check_config_and_path(config, run_folder_path)
        print("✅ all configuration consistency checks passed.")
    except (ValueError, AssertionError) as e:
        print(f"❌ configuration check failed: {e}")
        exit(1)  # exit with an error code

    # launch the training session
    launch_training(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
