import gzip
from contextlib import ExitStack
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path

from retrocast.models.benchmark import BenchmarkSet
from tqdm import tqdm

from directmultistep.data.curation._common import (
    GeneratedTextFileSummary,
    summarize_text_output,
)
from directmultistep.data.io import ContentHasher
from directmultistep.data.representation import RouteNode
from directmultistep.logging import logger


@dataclass(frozen=True)
class BenchmarkRouteGenerationSummary:
    benchmark_name: str
    stock_name: str | None
    targets_total: int
    routes_written: int
    targets_skipped_without_primary_route: int
    output_file: GeneratedTextFileSummary


def write_benchmark_primary_routes_to_sexpr(
    benchmark: BenchmarkSet,
    *,
    output_path: Path,
) -> BenchmarkRouteGenerationSummary:
    """write the primary acceptable route for each benchmark target as line-delimited s-expressions."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hasher = ContentHasher()
    route_count = 0
    skipped_count = 0

    with ExitStack() as stack:
        raw_file = stack.enter_context(output_path.open("wb"))
        gzip_file = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw_file, mode="wb", mtime=0))
        writer = stack.enter_context(TextIOWrapper(gzip_file, encoding="utf-8"))
        pbar = tqdm(
            benchmark.targets.values(),
            desc=f"converting {benchmark.name}",
            unit="target",
            dynamic_ncols=True,
        )
        for target in pbar:
            if target.primary_route is None:
                skipped_count += 1
                continue

            route = RouteNode.from_retrocast_route(target.primary_route)
            sexpr = route.to_s_expr()
            writer.write(sexpr + "\n")
            hasher.update(sexpr)
            route_count += 1

    logger.info(f"converted {route_count} retrocast benchmark routes into {output_path}")
    return BenchmarkRouteGenerationSummary(
        benchmark_name=benchmark.name,
        stock_name=benchmark.stock_name,
        targets_total=len(benchmark.targets),
        routes_written=route_count,
        targets_skipped_without_primary_route=skipped_count,
        output_file=summarize_text_output(output_path, line_count=route_count, hasher=hasher),
    )
