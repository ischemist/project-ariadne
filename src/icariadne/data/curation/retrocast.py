from collections.abc import Iterator

from retrocast.models.task import Benchmark

from icariadne.data.representation import RouteNode


def stream_primary_routes_from_benchmark(benchmark: Benchmark) -> Iterator[RouteNode]:
    """stream the first acceptable route for each benchmark target."""
    for target in benchmark.targets.values():
        if not target.acceptable_routes:
            continue
        yield RouteNode.from_retrocast_route(target.acceptable_routes[0])
