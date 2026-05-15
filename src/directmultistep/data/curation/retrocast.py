from collections.abc import Iterator

from retrocast.models.benchmark import BenchmarkSet

from directmultistep.data.representation import RouteNode


def stream_primary_routes_from_benchmark(benchmark: BenchmarkSet) -> Iterator[RouteNode]:
    """stream the primary acceptable route for each benchmark target."""
    for target in benchmark.targets.values():
        if target.primary_route is None:
            continue
        yield RouteNode.from_retrocast_route(target.primary_route)
