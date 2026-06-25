"""
write a training run folder for depth/cot post-training experiments.

example:
    uv run scripts/training/prepare-depth-cot-run.py \
        --template-run-folder r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3 \
        --run-name r4-causal-24x3-0x0-256-tv-rea-T-n5-ss-t-tl-steps-x8-directcew20-from20b-muon-lr=3e-5 \
        --train-file trainval-sequences-T-n5-ss-t-tl-steps-x8/training-augmented.sexpr.gz \
        --initial-weights-path data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-muon-lr=1e-3/training/checkpoints/tokens_19957859414 \
        --total-tokens 100000000 \
        --muon-lr 3e-5 \
        --adam-lr 3e-5 \
        --direct-field-ce-fields route_depth route_steps \
        --direct-field-ce-weight 20 \
        --numeric-field-aux-fields route_depth \
        --numeric-field-cumulative-bce-weight 0.25 \
        --route-prefix-ce-weight 0.5 \
        --write-evals
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from icariadne.training.config import TrainConfig

BASE_DIR = Path(__file__).resolve().parents[2]
LOGBOOK_ROOT = BASE_DIR / "data" / "logbooks"
BENCHMARK_DIR = "data/retrocast/1-benchmarks/definitions"


def main() -> None:
    parser = argparse.ArgumentParser(description="prepare one depth/cot training run folder")
    parser.add_argument("--logbook-root", type=Path, default=LOGBOOK_ROOT)
    parser.add_argument("--template-run-folder", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5"),
    )
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--initial-weights-path", type=Path)
    parser.add_argument("--total-tokens", type=int, default=100_000_000)
    parser.add_argument("--log-every-tokens", type=int, default=1_000_000)
    parser.add_argument("--val-every-tokens", type=int, default=25_000_000)
    parser.add_argument("--save-every-tokens", type=int, default=25_000_000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--muon-lr", type=float)
    parser.add_argument("--adam-lr", type=float)
    parser.add_argument("--warmup-tokens", type=int, default=5_000_000)
    parser.add_argument("--decay-tokens", type=int, default=100_000_000)
    parser.add_argument("--direct-field-ce-fields", nargs="*", choices=["route_depth", "route_steps"], default=[])
    parser.add_argument("--direct-field-ce-weight", type=float, default=0.0)
    parser.add_argument("--direct-field-ce-all-prompts", action="store_true")
    parser.add_argument("--prompt-ce-weight", type=float, default=0.0)
    parser.add_argument("--prompt-ce-include-direct-prompts", action="store_true")
    parser.add_argument("--prompt-ce-include-route-delimiter", action="store_true")
    parser.add_argument("--route-prefix-ce-weight", type=float, default=0.0)
    parser.add_argument("--route-prefix-ce-n-tokens", type=int, default=32)
    parser.add_argument("--numeric-field-aux-fields", nargs="*", choices=["route_depth", "route_steps"], default=[])
    parser.add_argument("--numeric-field-categorical-ce-weight", type=float, default=0.0)
    parser.add_argument("--numeric-field-soft-ordinal-ce-weight", type=float, default=0.0)
    parser.add_argument("--numeric-field-soft-ordinal-tau", type=float, default=1.0)
    parser.add_argument("--numeric-field-expected-value-mse-weight", type=float, default=0.0)
    parser.add_argument("--numeric-field-cumulative-bce-weight", type=float, default=0.0)
    parser.add_argument("--numeric-field-pairwise-margin-weight", type=float, default=0.0)
    parser.add_argument("--numeric-field-pairwise-margin", type=float, default=1.0)
    parser.add_argument("--numeric-field-direct-prompts-only", action="store_true")
    parser.add_argument("--model-name-prefix")
    parser.add_argument("--eval-token-interval", type=float, default=25_000_000)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-prune-after-tokens", type=int)
    parser.add_argument("--eval-continuation-beam", type=int)
    parser.add_argument("--eval-profile-generation", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--write-evals", action="store_true")
    args = parser.parse_args()

    template_config_path = _resolve_run_folder(args.template_run_folder) / "config.yaml"
    output_run_dir = args.logbook_root / args.run_name
    output_config_path = output_run_dir / "config.yaml"
    if output_config_path.exists() and not args.overwrite:
        raise FileExistsError(f"config already exists: {output_config_path}. pass --overwrite to replace it.")

    with open(template_config_path) as f:
        config = yaml.safe_load(f)

    config["run_name"] = args.run_name
    config["total_tokens_to_train"] = args.total_tokens
    config["log_every_n_tokens"] = args.log_every_tokens
    config["val_every_n_tokens"] = args.val_every_tokens
    if args.initial_weights_path is not None:
        config["initial_weights_path"] = str(args.initial_weights_path)

    if args.gradient_accumulation_steps is not None:
        config["gradient_accumulation_steps"] = args.gradient_accumulation_steps

    data = config["data"]
    data["logbook_dir"] = _display_logbook_dir(args.logbook_root)
    data["dataset_dir"] = str(args.dataset_dir)
    data["train_file"] = args.train_file
    if args.batch_size is not None:
        data["batch_size"] = args.batch_size
    data["bucket_boundaries"] = _resolve_bucket_boundaries(args.dataset_dir / args.train_file)

    optimizer = config["optimizer"]
    if args.muon_lr is not None:
        optimizer["muon_lr"] = args.muon_lr
    if args.adam_lr is not None:
        optimizer["adam_lrs"] = {
            "default": args.adam_lr,
            "embed": args.adam_lr,
            "head": args.adam_lr,
        }
    optimizer["warmup_tokens"] = args.warmup_tokens
    optimizer["decay_tokens"] = args.decay_tokens

    config["checkpoint"]["save_every_n_tokens"] = args.save_every_tokens
    config["checkpoint"]["keep_last_n"] = -1

    if args.direct_field_ce_fields:
        config["direct_spec_field_ce"] = {
            "enabled": True,
            "fields": args.direct_field_ce_fields,
            "weight": args.direct_field_ce_weight,
            "direct_prompts_only": not args.direct_field_ce_all_prompts,
        }
    else:
        config.pop("direct_spec_field_ce", None)

    if args.prompt_ce_weight > 0:
        config["prompt_ce"] = {
            "enabled": True,
            "weight": args.prompt_ce_weight,
            "include_direct_prompts": args.prompt_ce_include_direct_prompts,
            "include_route_delimiter": args.prompt_ce_include_route_delimiter,
        }
    else:
        config.pop("prompt_ce", None)

    if args.route_prefix_ce_weight > 0:
        config["route_prefix_ce"] = {
            "enabled": True,
            "weight": args.route_prefix_ce_weight,
            "n_tokens": args.route_prefix_ce_n_tokens,
        }
    else:
        config.pop("route_prefix_ce", None)

    numeric_field_aux_weights = [
        args.numeric_field_categorical_ce_weight,
        args.numeric_field_soft_ordinal_ce_weight,
        args.numeric_field_expected_value_mse_weight,
        args.numeric_field_cumulative_bce_weight,
        args.numeric_field_pairwise_margin_weight,
    ]
    if any(weight > 0 for weight in numeric_field_aux_weights):
        config["numeric_spec_field_aux"] = {
            "enabled": True,
            "fields": args.numeric_field_aux_fields or ["route_depth"],
            "direct_prompts_only": args.numeric_field_direct_prompts_only,
            "categorical_ce_weight": args.numeric_field_categorical_ce_weight,
            "soft_ordinal_ce_weight": args.numeric_field_soft_ordinal_ce_weight,
            "soft_ordinal_tau": args.numeric_field_soft_ordinal_tau,
            "expected_value_mse_weight": args.numeric_field_expected_value_mse_weight,
            "cumulative_bce_weight": args.numeric_field_cumulative_bce_weight,
            "pairwise_margin_weight": args.numeric_field_pairwise_margin_weight,
            "pairwise_margin": args.numeric_field_pairwise_margin,
        }
    else:
        config.pop("numeric_spec_field_aux", None)

    TrainConfig.model_validate(config)

    output_run_dir.mkdir(parents=True, exist_ok=True)
    with open(output_config_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print(f"wrote {output_config_path}")

    if args.write_evals:
        model_name_prefix = args.model_name_prefix or args.run_name
        eval_dir = output_run_dir / "evaluations"
        eval_dir.mkdir(exist_ok=True)
        _write_eval_configs(
            eval_dir=eval_dir,
            run_dir=output_run_dir,
            model_name_prefix=model_name_prefix,
            token_interval=args.eval_token_interval,
            batch_size=args.eval_batch_size,
            prune_after_tokens=args.eval_prune_after_tokens,
            continuation_beam_size=args.eval_continuation_beam,
            profile_generation=args.eval_profile_generation,
        )


def _resolve_run_folder(run_folder: Path) -> Path:
    if run_folder.is_absolute():
        return run_folder
    return LOGBOOK_ROOT / run_folder


def _display_logbook_dir(run_dir: Path) -> str:
    try:
        return str(run_dir.resolve().relative_to(BASE_DIR.resolve()))
    except ValueError:
        return str(run_dir)


def _resolve_bucket_boundaries(train_path: Path) -> list[int]:
    bucket_manifest_path = train_path.parent / "bucketing.manifest.json"
    if not bucket_manifest_path.exists():
        raise FileNotFoundError(
            f"missing bucket manifest: {bucket_manifest_path}. run build-depth-cot-corpus.py --write-buckets first."
        )
    with open(bucket_manifest_path) as f:
        manifest = yaml.safe_load(f)
    boundaries = manifest.get("suggested_boundaries")
    if not isinstance(boundaries, list) or not boundaries:
        raise ValueError(f"bucket manifest lacks suggested_boundaries: {bucket_manifest_path}")
    return [int(boundary) for boundary in boundaries]


def _write_eval_configs(
    *,
    eval_dir: Path,
    run_dir: Path,
    model_name_prefix: str,
    token_interval: float,
    batch_size: int,
    prune_after_tokens: int | None,
    continuation_beam_size: int | None,
    profile_generation: bool,
) -> None:
    beam_search: dict[str, Any] = {
        "beam_size": 50,
        "max_new_tokens": 1200,
        "length_penalty": 0.5,
        "batch_size": batch_size,
    }
    if prune_after_tokens is not None:
        beam_search["prune_after_tokens"] = prune_after_tokens
    if continuation_beam_size is not None:
        beam_search["continuation_beam_size"] = continuation_beam_size
    if profile_generation:
        beam_search["profile_generation"] = True

    common: dict[str, Any] = {
        "logbook_dir": _display_logbook_dir(run_dir),
        "model_name_prefix": model_name_prefix,
        "checkpoints": {
            "mode": "interval",
            "token_interval": token_interval,
            "reverse": True,
        },
        "beam_search": beam_search,
    }
    configs = {
        "rc-mkt-cnv-160-prompt=t.yaml": {
            **common,
            "eval_name_prefix": "rc-mkt-cnv-160",
            "prompt_mode": "T",
            "benchmark_path": f"{BENCHMARK_DIR}/mkt-cnv-160.json.gz",
        },
        "rc-mkt-cnv-160-depth-prompt=tl.yaml": {
            **common,
            "eval_name_prefix": "rc-mkt-cnv-160-depth",
            "prompt_mode": "TL",
            "benchmark_path": f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz",
            "score_benchmark_paths": [f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz"],
        },
        "rc-mkt-cnv-160-depth-prompt=tl-score-plain.yaml": {
            **common,
            "eval_name_prefix": "rc-mkt-cnv-160-depth-score-plain",
            "prompt_mode": "TL",
            "benchmark_path": f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz",
            "score_benchmark_paths": [
                f"{BENCHMARK_DIR}/mkt-cnv-160.json.gz",
                f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz",
            ],
        },
    }
    for filename, config in configs.items():
        path = eval_dir / filename
        with open(path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
