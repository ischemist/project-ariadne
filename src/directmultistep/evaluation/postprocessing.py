from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException


def parse_and_canonicalize(generation_str: str) -> RouteNode | None:
    """
    tries to parse a full generation sequence, then canonicalizes the route.
    returns none on any failure (syntax, invalid smiles, etc.).

    note: this currently assumes the generation_str is *just* the s-expression of the route.
    if it includes the spec prefix, this will need to call `parse_synthesis_generation`.
    for now, we'll keep it simple, assuming the generator gives us the route part.
    """
    try:
        # TODO: clarify if generator output includes spec prefix. assuming not for now.
        result = parse_synthesis_generation(generation_str)
        return result.route.canonicalize()
    except DMSException:
        # catches RouteParsingError, InvalidSmilesError, etc.
        return None


def is_route_valid_for_spec(route: RouteNode, spec: SynthesisSpec) -> bool:
    """checks if a route satisfies a given synthesis specification."""
    is_valid, _ = spec.validate_route(route)
    return is_valid


def is_route_valid_for_stock(route: RouteNode, stock: set[str]) -> bool:
    """checks if all starting materials (leaves) of a route are in the stock."""
    return set(route.starting_materials).issubset(stock)


def filter_and_deduplicate_beam(
    *,
    generations: list[str],
    spec: SynthesisSpec,
    stock: set[str] | None = None,
) -> list[RouteNode]:
    """
    takes raw beam output and returns a list of unique, valid RouteNodes.
    this is the main post-processing pipeline coordinator.
    """
    # use a dict as an ordered set to preserve model ranking
    unique_valid_routes: dict[RouteNode, bool] = {}

    for gen_str in generations:
        route = parse_and_canonicalize(gen_str)
        if route is None:
            continue

        # check for duplicates before doing more expensive checks
        if route in unique_valid_routes:
            continue

        if not is_route_valid_for_spec(route, spec):
            continue

        if stock and not is_route_valid_for_stock(route, stock):
            continue

        unique_valid_routes[route] = True

    return list(unique_valid_routes.keys())
