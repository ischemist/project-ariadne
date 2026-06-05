"""
rescore existing r4 mkt-cnv-160 raw predictions under new benchmark variants.

this is the cheap retrocast path: run-bench skips inference when raw artifacts
already exist, then --recalculate forces ingest/score/analyze to refresh.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = "data/retrocast/1-benchmarks/definitions"
BASE_BENCHMARK = f"{BENCHMARK_DIR}/mkt-cnv-160.json.gz"
DEPTH_BENCHMARK = f"{BENCHMARK_DIR}/mkt-cnv-160-depth.json.gz"
LEAF_BENCHMARK = f"{BENCHMARK_DIR}/mkt-cnv-160-leaf.json.gz"
TL_RESCORE_EVAL = {
    "filename": "rc-mkt-cnv-160-rescore-tl-depth.yaml",
    "prompt_mode": "TL",
    "score_benchmark_paths": [DEPTH_BENCHMARK],
}
T_RESCORE_EVAL = {
    "filename": "rc-mkt-cnv-160-rescore-t-depth-leaf.yaml",
    "prompt_mode": "T",
    "score_benchmark_paths": [DEPTH_BENCHMARK, LEAF_BENCHMARK],
}


def discover_r4_run_names(logbook_root: Path) -> list[str]:
    if not logbook_root.is_dir():
        raise FileNotFoundError(f"missing logbook root: {logbook_root}")
    return sorted(path.name for path in logbook_root.iterdir() if path.is_dir() and path.name.startswith("r4-"))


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
            pass
        elif not relink_checkpoints:
            raise FileExistsError(f"checkpoint symlink points elsewhere: {stage_checkpoint_dir}")
        else:
            stage_checkpoint_dir.unlink()
            stage_checkpoint_dir.symlink_to(storage_checkpoint_dir, target_is_directory=True)
    elif stage_checkpoint_dir.exists():
        if not relink_checkpoints:
            raise FileExistsError(f"checkpoint path exists and is not a symlink: {stage_checkpoint_dir}")
        if stage_checkpoint_dir.is_dir():
            shutil.rmtree(stage_checkpoint_dir)
        else:
            stage_checkpoint_dir.unlink()
        stage_checkpoint_dir.symlink_to(storage_checkpoint_dir, target_is_directory=True)
    else:
        stage_checkpoint_dir.symlink_to(storage_checkpoint_dir, target_is_directory=True)

    storage_raw_dir = storage_run_dir / "evaluations" / "retrocast_export" / "2-raw"
    if not storage_raw_dir.is_dir():
        raise FileNotFoundError(f"missing storage raw evals: {storage_raw_dir}")

    stage_export_dir = stage_run_dir / "evaluations" / "retrocast_export"
    stage_export_dir.mkdir(exist_ok=True)
    stage_raw_dir = stage_export_dir / "2-raw"
    if stage_raw_dir.is_symlink():
        if stage_raw_dir.resolve() == storage_raw_dir.resolve():
            return
        if not relink_checkpoints:
            raise FileExistsError(f"raw eval symlink points elsewhere: {stage_raw_dir}")
        stage_raw_dir.unlink()
    elif stage_raw_dir.exists():
        if not relink_checkpoints:
            raise FileExistsError(f"raw eval path exists and is not a symlink: {stage_raw_dir}")
        if stage_raw_dir.is_dir():
            shutil.rmtree(stage_raw_dir)
        else:
            stage_raw_dir.unlink()
    stage_raw_dir.symlink_to(storage_raw_dir, target_is_directory=True)


def rescore_evals_for_run(run_name: str) -> list[dict[str, Any]]:
    evals = []
    if "-T-TL-" in run_name:
        evals.append(TL_RESCORE_EVAL)
    evals.append(T_RESCORE_EVAL)
    return evals


def write_rescore_configs(run_dir: Path, dry_run: bool, eval_specs: list[dict[str, Any]]) -> list[Path]:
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
    for eval_spec in eval_specs:
        config = {
            "logbook_dir": str(run_dir),
            "model_name_prefix": existing["model_name_prefix"],
            "eval_name_prefix": "rc-mkt-cnv-160",
            "prompt_mode": eval_spec["prompt_mode"],
            "benchmark_path": BASE_BENCHMARK,
            "score_benchmark_paths": eval_spec["score_benchmark_paths"],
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
    parser = argparse.ArgumentParser(description="rescore existing r4 mkt-cnv-160 raw predictions.")
    parser.add_argument("--storage-logbook-root", type=Path, default=Path("/home/ubuntu/ischemist/logbooks"))
    parser.add_argument("--stage-logbook-root", type=Path, default=BASE_DIR / "data" / "logbooks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them.")
    parser.add_argument("--write-only", action="store_true", help="write configs, then stop.")
    parser.add_argument("--relink-checkpoints", action="store_true", help="replace existing stage checkpoint paths.")
    args = parser.parse_args()

    run_names = discover_r4_run_names(args.storage_logbook_root)
    config_paths = []
    for run_name in run_names:
        storage_run_dir = args.storage_logbook_root / run_name
        stage_run_dir = args.stage_logbook_root / run_name
        if args.dry_run:
            print(f"stage {stage_run_dir}")
            print(
                f"link  {stage_run_dir / 'training' / 'checkpoints'} -> {storage_run_dir / 'training' / 'checkpoints'}"
            )
            print(
                "link  "
                f"{stage_run_dir / 'evaluations' / 'retrocast_export' / '2-raw'} -> "
                f"{storage_run_dir / 'evaluations' / 'retrocast_export' / '2-raw'}"
            )
        else:
            stage_run(storage_run_dir, stage_run_dir, relink_checkpoints=args.relink_checkpoints)

        config_paths.extend(
            write_rescore_configs(stage_run_dir, dry_run=args.dry_run, eval_specs=rescore_evals_for_run(run_name))
        )

    commands = [
        [
            sys.executable,
            str(BASE_DIR / "scripts" / "evaluation" / "run-bench.py"),
            str(path),
            "--device",
            args.device,
            "--recalculate",
            "--require-existing-raw",
        ]
        for path in config_paths
    ]

    for command in commands:
        print(" ".join(command))
        if not args.dry_run and not args.write_only:
            subprocess.run(command, cwd=BASE_DIR, check=True)


if __name__ == "__main__":
    main()
