from pydantic import BaseModel

from directmultistep.types import LegacyRouteDict


class BenchmarkResult(BaseModel):
    """a pydantic model for a single, serializable benchmark result."""

    target: str
    rank: int | None
    num_valid_routes: int
    predicted_routes: list[LegacyRouteDict]
