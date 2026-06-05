"""
queue r4 retrocast v0.7 re-evaluations.

example:
    uv run scripts/evaluation/queue-r4-retrocast-evals.py \
        --storage-logbook-root /home/ubuntu/ischemist/logbooks \
        --device cuda:0
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parents[2]
RUN_NAMES = [
    "r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3",
    "r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3",
    "r4-causal-12x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3",
    "r4-causal-12x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3",
]
BENCHMARK_DIR = "data/retrocast/1-benchmarks/definitions"
SCORE_BENCHMARKS = [
    f"{BENCHMARK_DIR}/mkt-cnv-160.json.gz",
    f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz",
    f"{BENCHMARK_DIR}/mkt-cnv-160-leaf.json.gz",
    f"{BENCHMARK_DIR}/mkt-cnv-160-leaf-depth.json.gz",
]
EVALS = [
    {
        "filename": "rc-mkt-cnv-160-depth.yaml",
        "eval_name_prefix": "rc-mkt-cnv-160-depth",
        "prompt_mode": "TL",
        "benchmark_path": f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz",
    },
    {
        "filename": "rc-mkt-cnv-160-leaf.yaml",
        "eval_name_prefix": "rc-mkt-cnv-160-leaf",
        "prompt_mode": "TSd",
        "benchmark_path": f"{BENCHMARK_DIR}/mkt-cnv-160-leaf.json.gz",
    },
]


def load_existing_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "evaluations" / "rc-mkt-cnv-160.yaml"
    if not path.exists():
        raise FileNotFoundError(f"missing seed eval config: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def stage_run(storage_run_dir: Path, stage_run_dir: Path, relink_checkpoints: bool) -> None:
    if not storage_run_dir.is_dir():
        raise FileNotFoundError(f"missing storage run dir: {storage_run_dir}")

    storage_checkpoint_dir = storage_run_dir / "training" / "checkpoints"
    if not storage_checkpoint_dir.is_dir():
        raise FileNotFoundError(f"missing storage checkpoints: {storage_checkpoint_dir}")

    stage_run_dir.mkdir(parents=True, exist_ok=True)
    (stage_run_dir / "evaluations").mkdir(exist_ok=True)
    shutil.copy2(storage_run_dir / "config.yaml", stage_run_dir / "config.yaml")
    shutil.copy2(
        storage_run_dir / "evaluations" / "rc-mkt-cnv-160.yaml",
        stage_run_dir / "evaluations" / "rc-mkt-cnv-160.yaml",
    )

    stage_training_dir = stage_run_dir / "training"
    stage_training_dir.mkdir(exist_ok=True)
    stage_checkpoint_dir = stage_training_dir / "checkpoints"
    if stage_checkpoint_dir.is_symlink():
        if stage_checkpoint_dir.resolve() == storage_checkpoint_dir.resolve():
            return
        if not relink_checkpoints:
            raise FileExistsError(f"checkpoint symlink points elsewhere: {stage_checkpoint_dir}")
        stage_checkpoint_dir.unlink()
    elif stage_checkpoint_dir.exists():
        if not relink_checkpoints:
            raise FileExistsError(f"checkpoint path exists and is not a symlink: {stage_checkpoint_dir}")
        if stage_checkpoint_dir.is_dir():
            shutil.rmtree(stage_checkpoint_dir)
        else:
            stage_checkpoint_dir.unlink()
    stage_checkpoint_dir.symlink_to(storage_checkpoint_dir, target_is_directory=True)


def write_eval_configs(run_dir: Path, dry_run: bool) -> list[Path]:
    eval_dir = run_dir / "evaluations"
    if not dry_run:
        existing = load_existing_config(run_dir)
        eval_dir.mkdir(parents=True, exist_ok=True)
    else:
        existing = {
            "model_name_prefix": "<from-storage-config>",
            "checkpoints": {},
            "beam_search": {},
        }

    config_paths = []
    for eval_spec in EVALS:
        config = {
            "logbook_dir": str(run_dir),
            "model_name_prefix": existing["model_name_prefix"],
            "eval_name_prefix": eval_spec["eval_name_prefix"],
            "prompt_mode": eval_spec["prompt_mode"],
            "benchmark_path": eval_spec["benchmark_path"],
            "score_benchmark_paths": SCORE_BENCHMARKS,
            "checkpoints": existing["checkpoints"],
            "beam_search": existing["beam_search"],
        }
        path = eval_dir / eval_spec["filename"]
        if not dry_run:
            with open(path, "w") as f:
                yaml.dump(config, f, sort_keys=False, indent=2)
        config_paths.append(path)
    return config_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="queue r4 retrocast v0.7 eval reruns.")
    parser.add_argument("--storage-logbook-root", type=Path, default=Path("/home/ubuntu/ischemist/logbooks"))
    parser.add_argument("--stage-logbook-root", type=Path, default=BASE_DIR / "data" / "logbooks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them.")
    parser.add_argument("--write-only", action="store_true", help="write configs, then stop.")
    parser.add_argument("--relink-checkpoints", action="store_true", help="replace existing stage checkpoint paths.")
    args = parser.parse_args()

    config_paths = []
    for run_name in RUN_NAMES:
        storage_run_dir = args.storage_logbook_root / run_name
        stage_run_dir = args.stage_logbook_root / run_name
        if args.dry_run:
            print(f"stage {stage_run_dir}")
            print(
                f"link  {stage_run_dir / 'training' / 'checkpoints'} -> {storage_run_dir / 'training' / 'checkpoints'}"
            )
        else:
            stage_run(storage_run_dir, stage_run_dir, relink_checkpoints=args.relink_checkpoints)

        config_paths.extend(write_eval_configs(stage_run_dir, dry_run=args.dry_run))

    commands = [
        [sys.executable, str(BASE_DIR / "scripts" / "evaluation" / "run-bench.py"), str(path), "--device", args.device]
        for path in config_paths
    ]

    for command in commands:
        print(" ".join(command))
        if not args.dry_run and not args.write_only:
            subprocess.run(command, cwd=BASE_DIR, check=True)


if __name__ == "__main__":
    main()
