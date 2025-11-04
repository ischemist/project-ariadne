import json
from pathlib import Path

import yaml
from tqdm import tqdm

from directmultistep.data.io import load_stock
from directmultistep.evaluation import metrics
from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.schemas import BenchmarkResult
from directmultistep.evaluation.utils import load_benchmark
from directmultistep.model.config import ModelConfig
from directmultistep.planner import SynthesisPlanner


class Evaluator:
    """
    a specialized tool for running a trained model against a benchmark dataset.
    it orchestrates the generation, validation, and metric calculation, with
    support for resumption.
    """

    def __init__(self, config: EvalConfig, checkpoint_path: Path, token_count: int, device: str = "cpu") -> None:
        self.config = config
        self.checkpoint_path = checkpoint_path
        self.token_count = token_count

        # derive checkpoint-specific paths
        self.output_dir = self.config.logbook_dir / "evaluations" / self.config.eval_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results_path = self.output_dir / f"results_tokens_{self.token_count}.jsonl"
        self.metrics_path = self.output_dir / f"metrics_tokens_{self.token_count}.json"

        # load model config from the training run's logbook directory
        with open(config.model_config_path) as f:
            train_config_dict = yaml.safe_load(f)
        # assuming the training config has a 'model' key
        model_config = ModelConfig.model_validate(train_config_dict["model"])
        self.planner = SynthesisPlanner(
            checkpoint_path=self.checkpoint_path,
            model_config=model_config,
            device=device,
        )
        self.stock = load_stock(self.config.stock_path) if self.config.stock_path else None
        self.results: list[BenchmarkResult] = []

    def _load_previous_results(self) -> set[str]:
        """loads existing results from the output jsonl file to allow resumption."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        if not self.results_path.exists():
            return set()

        processed_targets = set()
        with open(self.results_path) as f:
            for line in f:
                result = BenchmarkResult.model_validate_json(line)
                self.results.append(result)
                processed_targets.add(result.target)
        return processed_targets

    def _save_result(self, result: BenchmarkResult) -> None:
        """appends a single result to the internal list and the output jsonl file."""
        self.results.append(result)
        with open(self.results_path, "a") as f:
            f.write(result.model_dump_json() + "\n")

    def run_benchmark(self, show_target_pbar: bool = False, recalculate: bool = False) -> None:
        """
        executes the full benchmark evaluation pipeline.
        """
        benchmark_data = load_benchmark(self.config.benchmark_path)
        if not recalculate and self.metrics_path.exists():
            return
        self._load_previous_results()  # populates self.results

        if len(self.results) >= len(benchmark_data):
            print(f"found complete results file at {self.results_path}. skipping generation and recalculating metrics.")
            tasks = []
            if not recalculate:
                return
        else:
            processed_targets = {res.target for res in self.results}
            tasks = [item for item in benchmark_data if item[0].target not in processed_targets]

        if not tasks:
            print("warning: no new tasks to run, but results file seems incomplete vs. benchmark file.")
        else:
            for spec, ground_truth in tqdm(tasks, desc=f"evaluating '{self.config.eval_name}'"):
                predicted_routes = self.planner.predict(
                    specification=spec,
                    stock=self.stock,
                    beam_size=self.config.beam_search.beam_size,
                    max_new_tokens=self.config.beam_search.max_new_tokens,
                    length_penalty=self.config.beam_search.length_penalty,
                    show_pbar=show_target_pbar,
                )

                rank = metrics.calculate_rank(ground_truth=ground_truth, predictions=predicted_routes)

                result = BenchmarkResult(
                    target=spec.target,
                    rank=rank,
                    num_valid_routes=len(predicted_routes),
                    predicted_routes=[route.to_dict() for route in predicted_routes],
                )
                self._save_result(result)

        # --- final aggregation and saving ---
        all_ranks = [res.rank for res in self.results if res.rank is not None]
        top_k_stats = metrics.compute_top_k_accuracies(
            ranks=all_ranks, k_values=[1, 2, 3, 5, 10, 20, 50], total_samples=len(benchmark_data)
        )

        # calculate coverage metrics
        targets_with_valid_routes = sum(1 for res in self.results if res.num_valid_routes > 0)
        total_valid_routes = sum(res.num_valid_routes for res in self.results)
        avg_routes_per_target = total_valid_routes / len(self.results) if self.results else 0.0

        # calculate targets with at least N routes
        targets_with_at_least_5_routes = sum(1 for res in self.results if res.num_valid_routes >= 5)
        targets_with_at_least_10_routes = sum(1 for res in self.results if res.num_valid_routes >= 10)
        targets_with_at_least_15_routes = sum(1 for res in self.results if res.num_valid_routes >= 15)
        targets_with_at_least_20_routes = sum(1 for res in self.results if res.num_valid_routes >= 20)

        final_output = {
            "config": self.config.model_dump(mode="json"),
            "top_k_accuracy": top_k_stats,
            "targets_with_valid_routes": targets_with_valid_routes,
            "targets_with_at_least_5_routes": targets_with_at_least_5_routes,
            "targets_with_at_least_10_routes": targets_with_at_least_10_routes,
            "targets_with_at_least_15_routes": targets_with_at_least_15_routes,
            "targets_with_at_least_20_routes": targets_with_at_least_20_routes,
            "avg_routes_per_target": avg_routes_per_target,
            "per_target_ranks": {res.target: res.rank for res in self.results},
        }

        with open(self.metrics_path, "w") as f:
            json.dump(final_output, f, indent=2)

        print(f"\nevaluation for checkpoint '{self.checkpoint_path.name}' complete.")
        print(f"evaluation complete. metrics saved to {self.metrics_path}")
