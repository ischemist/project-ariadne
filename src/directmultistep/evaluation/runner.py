import json
import time
from pathlib import Path

import retrocast.io
import retrocast.workflow.analyze
import retrocast.workflow.ingest
import retrocast.workflow.score
import yaml
from retrocast.adapters.dms_adapter import DMSAdapter
from retrocast.chem import InchiKeyLevel
from retrocast.io import load_execution_stats, save_execution_stats
from retrocast.io.provenance import create_manifest
from retrocast.utils.timing import ExecutionTimer
from retrocast.visualization.report import create_single_model_summary_table, generate_markdown_report
from rich.console import Console
from tqdm import tqdm

from directmultistep.evaluation.config import EvalConfig
from directmultistep.evaluation.spec_generator import generate_specs_from_benchmark
from directmultistep.evaluation.utils import create_balanced_batches
from directmultistep.model.config import ModelConfig
from directmultistep.planner import SynthesisPlanner

console = Console()


def get_real_stem(path: Path) -> str:
    """get filename without ANY extensions."""
    return path.name.removesuffix("".join(path.suffixes))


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
    ) -> None:
        self.config = config
        self.checkpoint_path = checkpoint_path
        self.token_count = token_count
        self.device = device
        self.retrocast_model_name = config.model_name(token_count)
        self.force_recalculate = force_recalculate

        # retrocast directory layout setup
        self.rc_root = self.config.retrocast_export_root
        assert self.config.stock_path is not None
        self.rc_benchmark_name = self.config.eval_name
        self.dirs: dict[str, Path] = {
            "benchmarks": self.config.benchmark_path.parent,  # assuming standard layout, or just use path
            "raw": self.rc_root / "2-raw" / self.retrocast_model_name / self.rc_benchmark_name,
            "processed": self.rc_root / "3-processed" / self.rc_benchmark_name / self.retrocast_model_name,
            "scored": self.rc_root
            / "4-scored"
            / self.rc_benchmark_name
            / self.retrocast_model_name
            / get_real_stem(self.config.stock_path),
            "results": self.rc_root
            / "5-results"
            / self.rc_benchmark_name
            / self.retrocast_model_name
            / get_real_stem(self.config.stock_path),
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

        # 3. score (evaluate against stock)
        scored_path = self._step_score(proc_path)

        # 4. analyze (statistics)
        self._step_analyze(scored_path)

    def _step_inference(self) -> Path:
        """runs dms beam search -> 2-raw"""
        out_path = self.dirs["raw"] / "predictions.json.gz"
        stats_path = self.dirs["raw"] / "execution_stats.json.gz"
        manifest_path = self.dirs["raw"] / "manifest.json"

        # 1. check for complete run
        if out_path.exists() and manifest_path.exists():
            console.log(f"[dim]skipping inference (artifact exists: {out_path})[/]")
            return out_path

        # 2. load partial results if they exist (resumption logic)
        results = {}
        if out_path.exists():
            console.log(f"[yellow]found partial predictions at {out_path}, resuming...[/]")
            results = retrocast.io.load_json_gz(out_path)

        # load existing stats if resuming
        timer = ExecutionTimer()
        if stats_path.exists():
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
                f"(batch_size=[bold]{batch_size}[/bold])..."
            )

            batches = create_balanced_batches(queue, batch_size)
            save_interval = 50
            n_processed = 0
            next_save_at = save_interval

            with tqdm(total=len(queue), desc="inference", unit="mol") as pbar:
                for batch in batches:
                    batch_specs = [item[0] for item in batch]
                    batch_ids = [item[1] for item in batch]

                    t_wall_start = time.perf_counter()
                    t_cpu_start = time.process_time()

                    batch_routes = planner.batch_predict(
                        specifications=batch_specs,
                        beam_size=self.config.beam_search.beam_size,
                        max_new_tokens=self.config.beam_search.max_new_tokens,
                        length_penalty=self.config.beam_search.length_penalty,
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

        # 5. create manifest
        manifest = create_manifest(
            action="dms-inference",
            sources=[self.checkpoint_path, self.config.benchmark_path],
            outputs=[(out_path, results, "unknown"), (stats_path, timer.to_model(), "unknown")],
            root_dir=self.rc_root,
            parameters={"beam_size": self.config.beam_search.beam_size, "prompt_mode": self.config.prompt_mode.value},
            statistics={"n_targets": len(results)},
        )
        self._write_manifest(manifest, manifest_path)

        return out_path

    def _step_ingest(self, raw_path: Path) -> Path:
        """raw -> 3-processed (standardized routes)"""
        benchmark = retrocast.io.load_benchmark(self.config.benchmark_path)
        benchmark.name = self.rc_benchmark_name
        processed_root = self.rc_root / "3-processed"

        # calculate the actual path where files will land
        expected_dir = processed_root / benchmark.name / self.retrocast_model_name
        out_path = expected_dir / "routes.json.gz"
        manifest_path = expected_dir / "manifest.json"

        if not self.force_recalculate and out_path.exists() and manifest_path.exists():
            console.log(f"[dim]skipping ingest (artifact exists: {out_path})[/]")
            return out_path

        if self.force_recalculate and out_path.exists():
            console.log(f"[yellow]forcing re-ingest of {raw_path.name}...[/]")

        raw_data = retrocast.io.load_json_gz(raw_path)
        adapter = DMSAdapter()  # or get_adapter("dms")

        routes, _, stats = retrocast.workflow.ingest.ingest_model_predictions(
            model_name=self.retrocast_model_name,
            benchmark=benchmark,
            raw_data=raw_data,
            adapter=adapter,
            output_dir=processed_root,
            anonymize=False,
            sampling_strategy=None,  # or config.sampling
            sample_k=None,
        )

        # retrocast ingest workflow saves the file, we just need to manifest it
        # note: ingest_model_predictions writes to a specific path structure.
        # ensure self.dirs["processed"] matches where ingest wrote it.

        manifest = create_manifest(
            action="retrocast-ingest",
            sources=[raw_path, self.config.benchmark_path],
            outputs=[(out_path, routes, "predictions")],
            root_dir=self.rc_root,
            parameters={"adapter": "dms"},
            statistics=stats.to_manifest_dict(),
        )
        self._write_manifest(manifest, manifest_path)
        return out_path

    def _step_score(self, routes_path: Path) -> Path:
        """processed -> 4-scored"""
        out_path = self.dirs["scored"] / "evaluation.json.gz"
        manifest_path = self.dirs["scored"] / "manifest.json"

        if not self.force_recalculate and out_path.exists() and manifest_path.exists():
            console.log(f"[dim]skipping score (artifact exists: {out_path})[/]")
            return out_path

        if self.force_recalculate and out_path.exists():
            console.log(f"[yellow]forcing re-score of {routes_path.name}...[/]")

        benchmark = retrocast.io.load_benchmark(self.config.benchmark_path)
        benchmark.name = self.rc_benchmark_name
        routes = retrocast.io.load_routes(routes_path)
        assert self.config.stock_path is not None
        stock = retrocast.io.load_stock_file(self.config.stock_path)

        stats_path = self.dirs["raw"] / "execution_stats.json.gz"
        exec_stats = None
        if stats_path.exists():
            exec_stats = load_execution_stats(stats_path)
        else:
            console.log("[yellow]warning: no execution stats found, time metrics will be null[/]")

        results = retrocast.workflow.score.score_model(
            benchmark=benchmark,
            predictions=routes,
            stock=stock,
            stock_name=get_real_stem(self.config.stock_path),
            model_name=self.retrocast_model_name,
            match_level=InchiKeyLevel.FULL,
            execution_stats=exec_stats,
        )

        retrocast.io.save_json_gz(results, out_path)

        manifest = create_manifest(
            action="retrocast-score",
            sources=[routes_path, self.config.stock_path, self.config.benchmark_path],
            outputs=[(out_path, results, "unknown")],  # results object isn't a route dict, use unknown
            root_dir=self.rc_root,
            statistics={"n_solvable": sum(1 for r in results.results.values() if r.is_solvable)},
        )
        self._write_manifest(manifest, manifest_path)
        return out_path

    def _step_analyze(self, scored_path: Path) -> None:
        """scored -> 5-results"""
        out_path = self.dirs["results"] / "statistics.json.gz"
        manifest_path = self.dirs["results"] / "manifest.json"

        # always re-run analysis if requested, it's fast
        eval_results = retrocast.EvaluationResults.model_validate(retrocast.io.load_json_gz(scored_path))

        # sidecar file for precise plotting
        metadata_path = self.dirs["results"] / "ariadne_metadata.json"

        stats = retrocast.workflow.analyze.compute_model_statistics(eval_results)

        retrocast.io.save_json_gz(stats, out_path)

        metadata = {
            "token_count": self.token_count,
            "checkpoint_path": str(self.checkpoint_path),
            "model_name_prefix": self.config.model_name_prefix,
            "retrocast_model_name": self.retrocast_model_name,
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # generate report
        with open(self.dirs["results"] / "report.md", "w") as f:
            f.write(generate_markdown_report(stats))

        manifest = create_manifest(
            action="retrocast-analyze",
            sources=[scored_path],
            outputs=[(out_path, stats, "unknown")],
            root_dir=self.rc_root,
            statistics={"top_1": stats.top_k_accuracy[1].overall.value if 1 in stats.top_k_accuracy else 0.0},
        )
        self._write_manifest(manifest, manifest_path)

        # print the summary table to console
        console.print()
        table = create_single_model_summary_table(stats)
        console.print(table)
        console.log(f"analysis complete. report at [green]{self.dirs['results'] / 'report.md'}[/]")

    def _write_manifest(self, manifest: retrocast.Manifest, path: Path) -> None:
        with open(path, "w") as f:
            f.write(manifest.model_dump_json(indent=2))
