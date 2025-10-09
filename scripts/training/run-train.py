import argparse
from pathlib import Path

import yaml

from directmultistep.training.config import TrainConfig
from directmultistep.training.runner import launch_training


def main() -> None:
    parser = argparse.ArgumentParser(description="run a training session from a yaml config.")
    parser.add_argument(
        "--config_path",
        type=Path,
        required=True,
        help="path to the training configuration yaml file.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="optional override for the run name specified in the config.",
    )
    args = parser.parse_args()

    # load config from yaml
    with open(args.config_path) as f:
        config_dict = yaml.safe_load(f)

    # override run_name if provided via cli
    if args.run_name:
        config_dict["run_name"] = args.run_name

    # validate and build the config object
    config = TrainConfig.model_validate(config_dict)

    # launch the training session
    launch_training(config)


if __name__ == "__main__":
    main()
