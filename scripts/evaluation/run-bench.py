"""
runs the dms-v2 evaluation pipeline using a standardized eval_config.yaml.

this script is the main entry point for evaluating model checkpoints.

usage:
    uv run scripts/evaluation/run-bench.py data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-n5-ss-tl-control-muon-lr=1e-3/evaluations/rc-mkt-cnv-160-prompt=t.yaml --device cuda:0
"""

import argparse
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError
from rich.console import Console

from icariadne.data.prompt import PromptMode
from icariadne.evaluation.config import EvalConfig
from icariadne.evaluation.runner import Evaluator
from icariadne.logging import configure_logging_for_cli

configure_logging_for_cli()
console = Console()


def main() -> None:
    """main entry point for the benchmark evaluation script."""
    parser = argparse.ArgumentParser(description="run the dms-v2 evaluation pipeline from a config file.")
    parser.add_argument("config_path", type=Path, help="path to the evaluation config yaml file.")
    parser.add_argument("--device", type=str, default="cpu", help="device to run evaluation on (e.g., 'cuda:0').")
    parser.add_argument(
        "--prompt",
        type=str,
        choices=[m.value for m in PromptMode],
        help="override the prompt mode defined in the config file (e.g., 'T', 'TL', 'TLSd').",
    )
    parser.add_argument("--beam", type=int, default=None, help="override beam_size in the config (e.g., --beam 10).")
    parser.add_argument("--batch-size", type=int, default=None, help="override generation batch_size in the config.")
    parser.add_argument(
        "--prune-after-tokens",
        type=int,
        default=None,
        help="after this many generated tokens, prune to --continuation-beam.",
    )
    parser.add_argument(
        "--continuation-beam",
        type=int,
        default=None,
        help="beam size to keep after --prune-after-tokens.",
    )
    parser.add_argument(
        "--profile-generation",
        action="store_true",
        help="write raw/generation_profile.jsonl with batch timing and peak cuda memory.",
    )
    parser.add_argument(
        "--recalculate", action="store_true", help="force recalculation of metrics even if results exist."
    )
    parser.add_argument(
        "--require-existing-raw",
        action="store_true",
        help="fail instead of running inference when raw predictions are missing.",
    )
    args = parser.parse_args()

    config_path: Path = args.config_path

    console.log(f"loading evaluation config from: [cyan]{config_path}[/]")
    if not config_path.exists():
        console.log(f"[bold red]error:[/bold red] config file not found: {config_path}")
        sys.exit(1)

    try:
        # --- config loading and validation ---
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)

        # --- runtime override ---
        if args.prompt:
            console.log(f"[yellow]overriding[/] prompt mode to: [bold]'{args.prompt}'[/bold]")
            # update the raw dictionary before pydantic validation kicks in.
            # this ensures any computed fields in EvalConfig (like eval_name/output_dir)
            # are generated correctly using the new prompt mode.
            config_dict["prompt_mode"] = args.prompt

        if args.beam is not None:
            console.log(f"[yellow]overriding[/] beam_size to: [bold]{args.beam}[/bold]")
            config_dict.setdefault("beam_search", {})["beam_size"] = args.beam
        if args.batch_size is not None:
            console.log(f"[yellow]overriding[/] batch_size to: [bold]{args.batch_size}[/bold]")
            config_dict.setdefault("beam_search", {})["batch_size"] = args.batch_size
        if args.prune_after_tokens is not None:
            console.log(f"[yellow]overriding[/] prune_after_tokens to: [bold]{args.prune_after_tokens}[/bold]")
            config_dict.setdefault("beam_search", {})["prune_after_tokens"] = args.prune_after_tokens
        if args.continuation_beam is not None:
            console.log(f"[yellow]overriding[/] continuation_beam_size to: [bold]{args.continuation_beam}[/bold]")
            config_dict.setdefault("beam_search", {})["continuation_beam_size"] = args.continuation_beam
        if args.profile_generation:
            console.log("[yellow]enabling[/] generation profiling")
            config_dict.setdefault("beam_search", {})["profile_generation"] = True

        config = EvalConfig.model_validate(config_dict)

        console.log(f"successfully validated config for run: [bold]'{config.eval_name}'[/bold]")
        console.log(f"  - prompt mode: [cyan]{config.prompt_mode.value}[/cyan]")
        console.log(f"  - prompt benchmark: [cyan]{config.benchmark_path.name}[/cyan]")
        console.log(
            "  - score benchmarks: "
            + ", ".join(f"[cyan]{path.name}[/cyan]" for path in config.resolved_score_benchmark_paths)
        )
        console.log(f"  - training run source: [dim]{config.logbook_dir}[/dim]")
        console.log(f"  - results will be saved to: [dim]{config.retrocast_export_root}[/dim]")

        # --- checkpoint resolution ---
        checkpoints_to_run = config.resolve_checkpoints()
        console.log(
            f"found [cyan]{len(checkpoints_to_run)}[/] checkpoint(s) to evaluate "
            f"based on mode: [bold]'{config.checkpoints.mode}'[/bold]"
        )

        # --- evaluation loop ---
        for i, checkpoint_info in enumerate(checkpoints_to_run):
            console.rule(f"[bold]checkpoint {i + 1}/{len(checkpoints_to_run)}[/]")
            console.log(f"evaluating checkpoint: [yellow]{checkpoint_info.path.name}[/]")

            evaluator = Evaluator(
                config,
                checkpoint_path=checkpoint_info.path,
                token_count=checkpoint_info.tokens,
                device=args.device,
                force_recalculate=args.recalculate,
                require_existing_raw=args.require_existing_raw,
            )
            evaluator.run_pipeline()

        console.rule("[bold green]evaluation complete[/]")

    except (ValidationError, yaml.YAMLError) as e:
        console.log(f"[bold red]error:[/bold red] config file is invalid.\n{e}")
        sys.exit(1)
    except Exception:
        console.log("[bold red]error:[/bold red] an unexpected error occurred during the evaluation.")
        console.print_exception(show_locals=False)
        sys.exit(1)


if __name__ == "__main__":
    main()
