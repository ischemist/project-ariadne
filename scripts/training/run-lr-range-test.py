"""
usage:
    uv run --extra train scripts/training/run-lr-range-test.py --run-folder 6x3-0x0-256
"""

import argparse
from pathlib import Path

import yaml

from directmultistep.training.config import TrainConfig
from directmultistep.training.runner import launch_lr_finder

base_dir = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="run a learning rate range test from a yaml config.")
    parser.add_argument(
        "--run-folder",
        type=Path,
        required=True,
        help="path to the run folder containing the config.yaml.",
    )
    args = parser.parse_args()

    # load config from yaml
    config_path = base_dir / "data" / "logbooks" / "training" / args.run_folder / "config.yaml"
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)

    # add default lr_finder config if not present
    if "lr_finder" not in config_dict:
        config_dict["lr_finder"] = {"start_lr": 1e-7, "end_lr": 1.0, "num_steps": 100}

    # validate and build the config object
    config = TrainConfig.model_validate(config_dict)

    # launch the lr finder session
    launch_lr_finder(config)


if __name__ == "__main__":
    main()
