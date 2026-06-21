"""
Usage:
    source scripts/training/set-cluster-env.sh
    uv run accelerate launch --num_processes 1 scripts/training/run-train.py \
        --run-folder r4-prefix-12x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3

    source scripts/training/set-cluster-env.sh
    uv run accelerate launch --num_processes 1 scripts/training/run-train.py \
        --run-folder r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-n5-ss-tl-control-muon-lr=1e-3

    source scripts/training/set-cluster-env.sh
    uv run accelerate launch --num_processes 1 scripts/training/run-train.py \
        --run-folder r4-prefix-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3

    source scripts/training/set-cluster-env.sh
    uv run accelerate launch --num_processes 1 scripts/training/run-train.py \
        --run-folder r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-adamw-lr=3e-4

    source scripts/training/set-cluster-env.sh
    uv run scripts/training/run-train.py \
        --run-folder r4-causal-12x3-0x0-256-TLSe-muon-lr=1e-3 \
        --dry-run
"""

import argparse
from pathlib import Path

import yaml

from icariadne.training.config import TrainConfig
from icariadne.training.runner import TrainRuntimeOptions, launch_training
from icariadne.training.utils import vibe_check_config_and_path

base_dir = Path(__file__).resolve().parents[2]


def parse_comma_separated_ints(raw_value: str) -> tuple[int, ...]:
    """parses comma-separated integers for runtime CLI overrides."""
    try:
        values = tuple(int(part.strip()) for part in raw_value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got: {raw_value!r}") from exc

    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer value.")
    return values


def parse_torch_compile_dynamic(raw_value: str) -> bool | None:
    """parses a torch.compile dynamic-shapes setting from the CLI."""
    normalized = raw_value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    if normalized == "auto":
        return None
    raise argparse.ArgumentTypeError("expected one of: true, false, auto")


def main() -> None:
    parser = argparse.ArgumentParser(description="run a training session from a yaml config.")
    parser.add_argument(
        "--run-folder",
        type=Path,
        required=True,
        help="path to the run folder.",
    )
    parser.add_argument("--dry-run", action="store_true", help="run in dry mode")
    parser.add_argument("--torch-compile", action="store_true", help="enable torch.compile for the training run")
    parser.add_argument(
        "--torch-compile-mode",
        default="default",
        help="torch.compile mode to use when --torch-compile is enabled",
    )
    parser.add_argument(
        "--torch-compile-dynamic",
        type=parse_torch_compile_dynamic,
        default=None,
        help="torch.compile dynamic setting: true, false, or auto (default: auto)",
    )
    parser.add_argument(
        "--torch-compile-fullgraph",
        action="store_true",
        help="enable torch.compile(fullgraph=True) for graph-break diagnostics",
    )
    parser.add_argument(
        "--max-steps-override",
        type=int,
        help="limit the run to this many optimizer steps for bounded profiling",
    )
    parser.add_argument(
        "--allowed-train-bucket-boundaries",
        type=parse_comma_separated_ints,
        help="restrict training to a comma-separated subset of bucket boundaries for quick compile probes",
    )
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
    runtime_options = TrainRuntimeOptions(
        enable_torch_compile=args.torch_compile,
        torch_compile_mode=args.torch_compile_mode,
        torch_compile_dynamic=args.torch_compile_dynamic,
        torch_compile_fullgraph=args.torch_compile_fullgraph,
        max_steps_override=args.max_steps_override,
        allowed_train_bucket_boundaries=args.allowed_train_bucket_boundaries,
    )
    launch_training(config, dry_run=args.dry_run, runtime_options=runtime_options)


if __name__ == "__main__":
    main()
