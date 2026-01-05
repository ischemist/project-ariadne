"""
launches a reinforcement learning (grpo) training session.

usage:
    DMS=ERROR CUDA_VISIBLE_DEVICES=0 python scripts/training/run-grpo.py --run-folder r2-grpo-binary-TLSd-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-5
    DMS=ERROR CUDA_VISIBLE_DEVICES=1 python scripts/training/run-grpo.py --run-folder r2-grpo-shaped-TLSd-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-5
    DMS=ERROR CUDA_VISIBLE_DEVICES=2 python scripts/training/run-grpo.py --run-folder r2-grpo-binary-TLSd-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=2.5e-5
    DMS=ERROR CUDA_VISIBLE_DEVICES=3 python scripts/training/run-grpo.py --run-folder r2-grpo-shaped-TLSd-24x3-0x0-256-T-TL-TLSe-TSe-muon-lr=2.5e-5
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.rl.runner import launch_grpo_training
from directmultistep.training.config import TrainConfig

base_dir = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="run a grpo training session from a yaml config.")
    parser.add_argument(
        "--run-folder",
        type=str,
        required=True,
        help="name of the run folder inside data/logbooks/.",
    )
    parser.add_argument("--dry-run", action="store_true", help="run in dry mode (not implemented for grpo yet)")
    args = parser.parse_args()

    # load config from yaml
    run_folder_path = base_dir / "data" / "logbooks" / args.run_folder
    config_path = run_folder_path / "config.yaml"

    if not config_path.exists():
        print(f"error: config.yaml not found at {config_path}")
        exit(1)

    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    # validate and build the config object
    config = TrainConfig.model_validate(config_dict)

    if config.grpo is None:
        print("error: the 'grpo' section is missing from your config.yaml.")
        print("please add it to run reinforcement learning.")
        exit(1)

    # launch the training session
    launch_grpo_training(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
