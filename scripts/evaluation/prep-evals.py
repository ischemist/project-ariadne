"""
usage:
    uv run scripts/evaluation/prep-evals.py --run-folder r3-causal-96x3-0x0-256-T-TL-TLSe-TSe-muon-lr=1e-3
"""

import argparse
from pathlib import Path
from typing import Any

import yaml

# this seems like a reasonable place to define your standard eval sets
EVAL_TARGETS = {
    "n1-50-T": "data/processed/paroutes/test_sequences/n1-50/n1-50-query.sexpr.gz",
    "n1-50-TL": "data/processed/paroutes/test_sequences/n1-50/n1-50-query-depth.sexpr.gz",
    "n1-50-TSd": "data/processed/paroutes/test_sequences/n1-50/n1-50-query-leaves-deepest.sexpr.gz",
    "n1-50-TLSd": "data/processed/paroutes/test_sequences/n1-50/n1-50-query-depth-leaves-deepest.sexpr.gz",
}

# base directory of the project
BASE_DIR = Path(__file__).resolve().parents[2]


def create_eval_config(logbook_path_str: str, eval_name: str, benchmark_path_str: str) -> dict[str, Any]:
    """creates the dictionary for the eval_config.yaml content."""
    return {
        "logbook_dir": logbook_path_str,
        "eval_name": eval_name,
        "benchmark_path": benchmark_path_str,
        "stock_path": "data/datasets/paroutes/n1-stock.txt",
        "checkpoints": {
            "mode": "sweep",
            "every_n": 1,
            "reverse": True,
        },
        "beam_search": {
            "beam_size": 50,
            "max_new_tokens": 1200,
            "length_penalty": 0.5,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="prepare standard evaluation folders for a given run.")
    parser.add_argument(
        "--run-folder",
        type=str,
        required=True,
        help="name of the run folder in data/logbooks/.",
    )
    args = parser.parse_args()

    run_folder_path = BASE_DIR / "data" / "logbooks" / args.run_folder
    if not run_folder_path.exists():
        raise FileNotFoundError(f"run folder not found at: {run_folder_path}")

    print(f"prepping evaluation configs for run: {args.run_folder}")

    for eval_name, benchmark_path in EVAL_TARGETS.items():
        # 1. construct paths
        eval_dir = run_folder_path / "evaluations" / eval_name
        config_path = eval_dir / "eval_config.yaml"

        # 2. create directory
        eval_dir.mkdir(parents=True, exist_ok=True)

        # 3. create config content
        logbook_dir_relative = str(run_folder_path.relative_to(BASE_DIR))
        config_data = create_eval_config(logbook_dir_relative, eval_name, benchmark_path)

        # 4. write yaml file
        with open(config_path, "w") as f:
            yaml.dump(config_data, f, sort_keys=False, indent=2)

        print(f"  -> created {config_path.relative_to(BASE_DIR)}")

    print("\ndone.")


if __name__ == "__main__":
    main()
