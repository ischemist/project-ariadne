from pathlib import Path
from typing import Any

import retrocast
import retrocast.api
import retrocast.io
import yaml

# use retrocast's nice reporting tools
from retrocast.visualization.report import create_single_model_summary_table, generate_markdown_report
from rich.console import Console
from tqdm import tqdm

from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.spec_generator import generate_specs_from_benchmark
from directmultistep.model.config import ModelConfig
from directmultistep.planner import SynthesisPlanner
from directmultistep.types import LegacyRouteDict, SmilesStr

console = Console()


class Evaluator:
    """
    a specialized tool for running a trained model against a retrocast benchmark.
    it orchestrates inference, delegates evaluation to retrocast, and reports results.
    """

    def __init__(self, config: EvalConfig, checkpoint_path: Path, token_count: int, device: str = "cpu") -> None:
        self.config = config
        self.checkpoint_path = checkpoint_path
        self.token_count = token_count
        self.device = device

        # --- path setup (dms-native logbook structure) ---
        self.output_dir = self.config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.raw_results_path = self.output_dir / "raw_predictions.json.gz"
        self.metrics_path = self.output_dir / "retrocast_statistics.json"
        self.report_path = self.output_dir / "report.md"

        # --- component setup ---
        console.log(f"loading model config from [cyan]{config.model_config_path}[/]")
        with open(config.model_config_path) as f:
            model_config_dict = yaml.safe_load(f)

        assert "model" in model_config_dict, "Model config not found"
        model_config = ModelConfig.model_validate(model_config_dict["model"])

        self.planner = SynthesisPlanner(
            checkpoint_path=self.checkpoint_path,
            model_config=model_config,
            device=self.device,
        )
        self.stock: set[SmilesStr] | None = None  # loaded in run_benchmark

    def _load_or_run_inference(self, specs_with_ids: list[tuple[Any, str]]) -> dict[str, list[LegacyRouteDict]]:
        """
        runs inference for specs not found in the cache file.
        loads existing results and appends new ones.
        """
        raw_results: dict[str, list[LegacyRouteDict]] = {}
        if self.raw_results_path.exists():
            console.log(f"found existing raw predictions at [cyan]{self.raw_results_path}[/]. loading...")
            # load_json_gz returns Any, so we trust the format here.
            raw_results = retrocast.io.load_json_gz(self.raw_results_path)

        processed_ids = set(raw_results.keys())
        tasks_to_run = [(spec, tid) for spec, tid in specs_with_ids if tid not in processed_ids]

        if not tasks_to_run:
            console.log("all targets already processed. skipping inference.")
            return raw_results

        console.log(f"running inference for [cyan]{len(tasks_to_run)}[/] new targets...")
        with tqdm(tasks_to_run, desc="evaluating") as pbar:
            for spec, target_id in pbar:
                predicted_routes = self.planner.predict(
                    specification=spec,
                    beam_size=self.config.beam_search.beam_size,
                    max_new_tokens=self.config.beam_search.max_new_tokens,
                    length_penalty=self.config.beam_search.length_penalty,
                )

                raw_prediction_dicts = [route.to_dict() for route in predicted_routes]
                raw_results[target_id] = raw_prediction_dicts

                retrocast.io.save_json_gz(raw_results, self.raw_results_path)

        return raw_results

    def run_benchmark(self, recalculate: bool = False) -> None:
        """executes the full benchmark evaluation pipeline."""
        console.rule(f"[bold]evaluating '{self.config.eval_name}' on checkpoint {self.token_count}[/]")

        if self.metrics_path.exists() and not recalculate:
            console.log(f"final metrics found at [cyan]{self.metrics_path}[/]. skipping.")
            return

        if not self.config.stock_path:
            raise ValueError("EvalConfig.stock_path must be set to run evaluation.")

        # 1. load resources
        console.log(f"loading benchmark: [cyan]{self.config.benchmark_path.name}[/]")
        benchmark = retrocast.io.load_benchmark(self.config.benchmark_path)
        console.log(f"loading stock: [cyan]{self.config.stock_path.name}[/]")
        stock_inchikeys = retrocast.io.load_stock_file(self.config.stock_path)

        # 2. generate specifications
        specs_with_ids = generate_specs_from_benchmark(benchmark, self.config.prompt_mode)

        # 3. run inference (with resumption)
        raw_predictions = self._load_or_run_inference(specs_with_ids)

        # 4. delegate to retrocast for evaluation
        console.rule("[bold]running retrocast analysis[/]")
        adapted_predictions: dict[str, list[retrocast.Route]] = {}
        for target_id, raw_preds in raw_predictions.items():
            target_input = retrocast.TargetInput(id=target_id, smiles=benchmark.targets[target_id].smiles)
            adapted_predictions[target_id] = retrocast.adapt_routes(raw_preds, target_input, adapter_name="dms")

        scored_results = retrocast.api.score_predictions(
            benchmark=benchmark,
            predictions=adapted_predictions,
            stock=stock_inchikeys,
            model_name=f"dms-{self.token_count}",
            stock_name=self.config.stock_path.stem,
        )

        stats = retrocast.api.compute_model_statistics(scored_results)

        # 5. report and save
        console.rule("[bold]results[/]")
        summary_table = create_single_model_summary_table(stats)
        console.print(summary_table)

        with open(self.metrics_path, "w") as f:
            f.write(stats.model_dump_json(indent=2))
        console.log(f"saved full statistics to [green]{self.metrics_path}[/]")

        md_report = generate_markdown_report(stats)
        with open(self.report_path, "w") as f:
            f.write(md_report)
        console.log(f"saved markdown report to [green]{self.report_path}[/]")

        self._export_to_retrocast_dir(adapted_predictions, scored_results, stats, benchmark)

    def _export_to_retrocast_dir(
        self,
        adapted_routes: dict[str, list[retrocast.Route]],
        scored_results: retrocast.EvaluationResults,
        stats: retrocast.ModelStatistics,
        benchmark: retrocast.BenchmarkSet,
    ) -> None:
        """helper to write artifacts to a retrocast-compliant directory."""
        console.rule("[bold]exporting to retrocast directory[/]")

        rc_dir = self.config.retrocast_export_root
        if not self.config.stock_path:  # Should be unreachable due to guard, but satisfies type checker
            return

        model_name = f"dms-{self.token_count}"
        bench_name = self.config.eval_name_prefix
        stock_name = self.config.stock_path.stem

        raw_dir = rc_dir / "2-raw" / model_name / bench_name
        proc_dir = rc_dir / "3-processed" / bench_name / model_name
        scored_dir = rc_dir / "4-scored" / bench_name / model_name / stock_name
        results_dir = rc_dir / "5-results" / bench_name / model_name / stock_name

        for d in [raw_dir, proc_dir, scored_dir, results_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 1. save raw predictions (by re-loading the dms-native cache)
        raw_data = retrocast.io.load_json_gz(self.raw_results_path)
        retrocast.io.save_json_gz(raw_data, raw_dir / "predictions.json.gz")

        # 2. save the processed routes directly from the passed-in argument
        retrocast.io.save_routes(adapted_routes, proc_dir / "routes.json.gz")

        # 3. save scored and final results
        retrocast.io.save_json_gz(scored_results, scored_dir / "evaluation.json.gz")
        retrocast.io.save_json_gz(stats, results_dir / "statistics.json.gz")

        console.log(f"exported artifacts to [green]{rc_dir}[/]")
