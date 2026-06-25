import json
import time
from pathlib import Path

import retrocast.io
import yaml
from retrocast import Benchmark, StockTerminationConstraint
from retrocast.adapters.dms import DirectMultiStepAdapter
from retrocast.chem import InChIKeyLevel
from retrocast.io import (
    load_collected_candidates,
    load_execution_stats,
    save_analysis_report,
    save_collected_candidates,
    save_evaluation,
    save_execution_stats,
)
from retrocast.io.provenance import ManifestOutput, create_manifest
from retrocast.metrics import RequiredLeavesChecker, RouteDepthChecker, StockTerminationChecker
from retrocast.models.provenance import Manifest
from retrocast.utils.timing import ExecutionTimer
from retrocast.visualization.report import create_analysis_table, generate_markdown_report
from retrocast.workflow.analyze import analyze
from retrocast.workflow.ingest import ingest_candidates
from retrocast.workflow.score import score
from rich.console import Console
from tqdm import tqdm

from icariadne.evaluation.config import EvalConfig
from icariadne.evaluation.spec_generator import generate_specs_from_benchmark
from icariadne.evaluation.utils import create_balanced_batches
from icariadne.model.config import ModelConfig
from icariadne.planner import SynthesisPlanner

console = Console()
DMS_ADAPTER = "dms"


def get_real_stem(path: Path) -> str:
    """get filename without ANY extensions."""
    return path.name.removesuffix("".join(path.suffixes))


def benchmark_stock_names(benchmark: Benchmark) -> list[str]:
    names = set()
    for target_id in benchmark.targets:
        for constraint in benchmark.effective_constraints(target_id):
            if isinstance(constraint, StockTerminationConstraint):
                names.add(constraint.stock)
    return sorted(names)


def _append_generation_profile(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _count_jsonl_rows(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


class Evaluator:
    """
    a specialized tool for running a trained model against a retrocast benchmark.
    it orchestrates inference, delegates evaluation to retrocast, and reports results.
    """

    def __init__(
        self,
        config: EvalConfig,
        checkpoint_path: Path,
        token_count: int,
        device: str = "cpu",
        force_recalculate: bool = False,
        require_existing_raw: bool = False,
    ) -> None:
        self.config = config
        self.checkpoint_path = checkpoint_path
        self.token_count = token_count
        self.device = device
        self.retrocast_model_name = config.model_name(token_count)
        self.force_recalculate = force_recalculate
        self.require_existing_raw = require_existing_raw

        # retrocast directory layout setup
        self.rc_root = self.config.retrocast_export_root
        self.rc_benchmark_name = self.config.eval_name
        self.dirs: dict[str, Path] = {
            "benchmarks": self.config.benchmark_path.parent,  # assuming standard layout, or just use path
            "raw": self.rc_root / "2-raw" / self.retrocast_model_name / self.rc_benchmark_name,
            "processed": self.rc_root / "3-processed" / self.rc_benchmark_name / self.retrocast_model_name,
        }

        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        # load model config
        with open(config.model_config_path) as f:
            model_config_dict = yaml.safe_load(f)
        self.model_config = ModelConfig.model_validate(model_config_dict["model"])

    def run_pipeline(self) -> None:
        """orchestrates the full retrocast lifecycle with manifests."""
        console.rule(f"[bold]pipeline: {self.retrocast_model_name} on {self.config.eval_name_prefix}[/]")

        # 1. inference (generate raw)
        raw_path = self._step_inference()

        # 2. ingest (standardize)
        proc_path = self._step_ingest(raw_path)

        for score_benchmark_path in self.config.resolved_score_benchmark_paths:
            scored_path = self._step_score(proc_path, score_benchmark_path)
            self._step_analyze(scored_path, score_benchmark_path)

    def _step_inference(self) -> Path:
        """runs dms beam search -> 2-raw"""
        out_path = self.dirs["raw"] / "predictions.json.gz"
        stats_path = self.dirs["raw"] / "execution_stats.json.gz"
        profile_path = self.dirs["raw"] / "generation_profile.jsonl"
        manifest_path = self.dirs["raw"] / "manifest.json"

        # 1. check for complete run
        if not self.force_recalculate and out_path.exists() and manifest_path.exists():
            console.log(f"[dim]skipping inference (artifact exists: {out_path})[/]")
            return out_path

        if self.require_existing_raw:
            raise FileNotFoundError(f"raw predictions not found: {out_path}")

        # 2. load partial results if they exist (resumption logic)
        results = {}
        if self.force_recalculate and out_path.exists():
            console.log(f"[yellow]forcing inference recalculation of {out_path.name}...[/]")
            if profile_path.exists():
                profile_path.unlink()
        elif out_path.exists():
            console.log(f"[yellow]found partial predictions at {out_path}, resuming...[/]")
            results = retrocast.io.load_json_gz(out_path)

        # load existing stats if resuming
        timer = ExecutionTimer()
        if not self.force_recalculate and stats_path.exists():
            existing_stats = load_execution_stats(stats_path)
            timer.wall_times = existing_stats.wall_time
            timer.cpu_times = existing_stats.cpu_time

        # 3. load benchmark
        benchmark = retrocast.io.load_benchmark(self.config.benchmark_path)
        specs = generate_specs_from_benchmark(benchmark, self.config.prompt_mode)

        # 4. filter out what we've already done
        queue = [(s, tid, hint) for s, tid, hint in specs if tid not in results]

        if not queue:
            console.log("all targets already processed in partial file.")
        else:
            planner = SynthesisPlanner(self.checkpoint_path, self.model_config, device=self.device)

            batch_size = self.config.beam_search.batch_size
            console.log(
                f"running inference on [cyan]{len(queue)}[/] remaining targets "
                f"(batch_size=[bold]{batch_size}[/bold], "
                f"search=[bold]{self.config.beam_search.search_label}[/bold])..."
            )

            batches = create_balanced_batches(queue, batch_size)
            save_interval = 50
            n_processed = 0
            next_save_at = save_interval
            n_profiled_batches = 0

            with tqdm(total=len(queue), desc="inference", unit="mol") as pbar:
                for batch_idx, batch in enumerate(batches):
                    batch_specs = [item[0] for item in batch]
                    batch_ids = [item[1] for item in batch]

                    t_wall_start = time.perf_counter()
                    t_cpu_start = time.process_time()

                    batch_routes = planner.batch_predict(
                        specifications=batch_specs,
                        beam_size=self.config.beam_search.beam_size,
                        max_new_tokens=self.config.beam_search.max_new_tokens,
                        length_penalty=self.config.beam_search.length_penalty,
                        prune_after_tokens=self.config.beam_search.prune_after_tokens,
                        continuation_beam_size=self.config.beam_search.continuation_beam_size,
                        profile_generation=self.config.beam_search.profile_generation,
                    )

                    t_wall_end = time.perf_counter()
                    t_cpu_end = time.process_time()

                    # distribute batch time evenly across targets
                    n = len(batch_ids)
                    wall_per = (t_wall_end - t_wall_start) / n
                    cpu_per = (t_cpu_end - t_cpu_start) / n
                    for tid in batch_ids:
                        timer.wall_times[tid] = wall_per
                        timer.cpu_times[tid] = cpu_per

                    for tid, routes in zip(batch_ids, batch_routes, strict=True):
                        results[tid] = [r.to_dict() for r in routes]

                    if self.config.beam_search.profile_generation and planner.generator.last_profile is not None:
                        _append_generation_profile(
                            profile_path,
                            {
                                **planner.generator.last_profile.to_dict(),
                                "batch_index": batch_idx,
                                "target_ids": batch_ids,
                                "target_count": n,
                                "token_count": self.token_count,
                                "retrocast_model_name": self.retrocast_model_name,
                                "eval_name": self.config.eval_name,
                                "batch_wall_time_s": t_wall_end - t_wall_start,
                                "batch_cpu_time_s": t_cpu_end - t_cpu_start,
                            },
                        )
                        n_profiled_batches += 1

                    n_processed += n
                    pbar.update(n)

                    # periodic save
                    if n_processed >= next_save_at:
                        retrocast.io.save_json_gz(results, out_path)
                        while next_save_at <= n_processed:
                            next_save_at += save_interval

            # final save
            retrocast.io.save_json_gz(results, out_path)
            save_execution_stats(timer.to_model(), stats_path)
        n_profiled_batches = _count_jsonl_rows(profile_path) if profile_path.exists() else 0

        # 5. create manifest
        outputs: list[ManifestOutput] = [(out_path, results, "unknown"), (stats_path, timer.to_model(), "unknown")]
        if profile_path.exists():
            outputs.append((profile_path, {"path": str(profile_path)}, "unknown"))
        manifest = create_manifest(
            action="dms-inference",
            sources=[self.checkpoint_path, self.config.benchmark_path],
            outputs=outputs,
            root_dir=self.rc_root,
            parameters={
                "beam_size": self.config.beam_search.beam_size,
                "final_beam_size": self.config.beam_search.final_beam_size,
                "max_new_tokens": self.config.beam_search.max_new_tokens,
                "length_penalty": self.config.beam_search.length_penalty,
                "batch_size": self.config.beam_search.batch_size,
                "prune_after_tokens": self.config.beam_search.prune_after_tokens,
                "continuation_beam_size": self.config.beam_search.continuation_beam_size,
                "profile_generation": self.config.beam_search.profile_generation,
                "prompt_mode": self.config.prompt_mode.value,
            },
            directives={"adapter": DMS_ADAPTER, "raw_results_filename": out_path.name},
            statistics={"n_targets": len(results), "n_profiled_batches": n_profiled_batches},
        )
        self._write_manifest(manifest, manifest_path)

        return out_path

    def _step_ingest(self, raw_path: Path) -> Path:
        """raw -> 3-processed (standardized candidates)"""
        benchmark = retrocast.io.load_benchmark(self.config.benchmark_path)
        benchmark.name = self.rc_benchmark_name
        out_path = self.dirs["processed"] / "candidates.json.gz"
        manifest_path = self.dirs["processed"] / "manifest.json"

        if not self.force_recalculate and out_path.exists() and manifest_path.exists():
            console.log(f"[dim]skipping ingest (artifact exists: {out_path})[/]")
            return out_path

        if self.force_recalculate and out_path.exists():
            console.log(f"[yellow]forcing re-ingest of {raw_path.name}...[/]")

        raw_data = retrocast.io.load_json_gz(raw_path)
        adapter = DirectMultiStepAdapter()

        candidates = ingest_candidates(
            raw_payload=raw_data,
            adapter=adapter,
            task=benchmark,
        )
        save_collected_candidates(candidates, out_path)

        manifest = create_manifest(
            action="retrocast-ingest",
            sources=[raw_path, self.config.benchmark_path],
            outputs=[(out_path, candidates, "unknown")],
            root_dir=self.rc_root,
            parameters={"adapter": DMS_ADAPTER},
            statistics={
                "n_targets": len(candidates),
                "n_candidates": sum(len(items) for items in candidates.values()),
            },
        )
        self._write_manifest(manifest, manifest_path)
        return out_path

    def _step_score(self, candidates_path: Path, score_benchmark_path: Path) -> Path:
        """processed -> 4-scored"""
        score_dir = self._score_dir(score_benchmark_path)
        score_dir.mkdir(parents=True, exist_ok=True)
        out_path = score_dir / "evaluation.json.gz"
        manifest_path = score_dir / "manifest.json"

        if not self.force_recalculate and out_path.exists() and manifest_path.exists():
            console.log(f"[dim]skipping score (artifact exists: {out_path})[/]")
            return out_path

        if self.force_recalculate and out_path.exists():
            console.log(f"[yellow]forcing re-score of {candidates_path.name}...[/]")

        benchmark = retrocast.io.load_benchmark(score_benchmark_path)
        candidates = load_collected_candidates(candidates_path)
        candidate_ids = set(candidates)
        target_ids = set(benchmark.targets)
        if candidate_ids != target_ids:
            missing = sorted(target_ids - candidate_ids)
            extra = sorted(candidate_ids - target_ids)
            raise ValueError(
                f"{score_benchmark_path.name}: score benchmark targets do not match candidates "
                f"(missing={len(missing)} {missing[:5]}, extra={len(extra)} {extra[:5]})"
            )

        stock_paths = {
            stock_name: score_benchmark_path.parent.parent / "stocks" / f"{stock_name}.csv.gz"
            for stock_name in benchmark_stock_names(benchmark)
        }
        stocks = {
            stock_name: retrocast.io.load_stock_file(stock_path, return_as="inchikey")
            for stock_name, stock_path in stock_paths.items()
        }

        stats_path = self.dirs["raw"] / "execution_stats.json.gz"
        exec_stats = None
        if stats_path.exists():
            exec_stats = load_execution_stats(stats_path)
        else:
            console.log("[yellow]warning: no execution stats found, time metrics will be null[/]")

        results = score(
            predictions=candidates,
            task=benchmark,
            constraint_checkers=[
                StockTerminationChecker(stocks=stocks, match_level=InChIKeyLevel.FULL),
                RequiredLeavesChecker(match_level=InChIKeyLevel.FULL),
                RouteDepthChecker(),
            ],
            acceptable_match_level=InChIKeyLevel.FULL,
            execution_stats=exec_stats,
        )

        save_evaluation(results, out_path)

        manifest = create_manifest(
            action="retrocast-score",
            sources=[candidates_path, *stock_paths.values(), score_benchmark_path],
            outputs=[(out_path, results, "unknown")],  # results object isn't a route dict, use unknown
            root_dir=self.rc_root,
            statistics={
                "n_targets": len(results.targets),
                "n_candidates": sum(len(target.candidates) for target in results.targets.values()),
                "metric_label": results.metric_label,
                "stock_names": sorted(stock_paths),
            },
        )
        self._write_manifest(manifest, manifest_path)
        return out_path

    def _step_analyze(self, scored_path: Path, score_benchmark_path: Path) -> None:
        """scored -> 5-results"""
        results_dir = self._results_dir(score_benchmark_path)
        results_dir.mkdir(parents=True, exist_ok=True)
        out_path = results_dir / "analysis.json.gz"
        manifest_path = results_dir / "manifest.json"

        # always re-run analysis if requested, it's fast
        eval_results = retrocast.io.load_evaluation(scored_path)

        # sidecar file for precise plotting
        metadata_path = results_dir / "ariadne_metadata.json"

        stats = analyze(eval_results)

        save_analysis_report(stats, out_path)

        metadata = {
            "token_count": self.token_count,
            "checkpoint_path": str(self.checkpoint_path),
            "model_name_prefix": self.config.model_name_prefix,
            "retrocast_model_name": self.retrocast_model_name,
            "prompt_benchmark": get_real_stem(self.config.benchmark_path),
            "score_benchmark": get_real_stem(score_benchmark_path),
            "task_label": eval_results.metric_label,
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # generate report
        with open(results_dir / "report.md", "w") as f:
            f.write(generate_markdown_report(stats, title=self.retrocast_model_name))

        manifest = create_manifest(
            action="retrocast-analyze",
            sources=[scored_path],
            outputs=[(out_path, stats, "unknown")],
            root_dir=self.rc_root,
            statistics={"n_metrics": len(stats.metrics)},
        )
        self._write_manifest(manifest, manifest_path)

        # print the summary table to console
        console.print()
        table = create_analysis_table(stats, title=self.retrocast_model_name)
        console.print(table)
        console.log(f"analysis complete. report at [green]{results_dir / 'report.md'}[/]")

    def _score_dir(self, score_benchmark_path: Path) -> Path:
        return (
            self.rc_root
            / "4-scored"
            / self.rc_benchmark_name
            / self.retrocast_model_name
            / f"score={get_real_stem(score_benchmark_path)}"
        )

    def _results_dir(self, score_benchmark_path: Path) -> Path:
        return (
            self.rc_root
            / "5-results"
            / self.rc_benchmark_name
            / self.retrocast_model_name
            / f"score={get_real_stem(score_benchmark_path)}"
        )

    def _write_manifest(self, manifest: Manifest, path: Path) -> None:
        with open(path, "w") as f:
            f.write(manifest.model_dump_json(indent=2))
