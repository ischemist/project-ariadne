from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException
from directmultistep.types import SmilesStr


def parse_and_canonicalize(generation_str: str) -> tuple[SynthesisSpec, RouteNode] | None:
    """
    tries to parse a full generation sequence, then canonicalizes the route.
    returns none on any failure (syntax, invalid smiles, etc.).

    note: this currently assumes the generation_str is *just* the s-expression of the route.
    if it includes the spec prefix, this will need to call `parse_synthesis_generation`.
    for now, we'll keep it simple, assuming the generator gives us the route part.
    """
    try:
        result = parse_synthesis_generation(generation_str)
        return result.spec, result.route.canonicalize()
    except DMSException:
        # catches RouteParsingError, InvalidSmilesError, etc.
        return None


def is_route_valid_for_spec(route: RouteNode, spec: SynthesisSpec) -> bool:
    """checks if a route satisfies a given synthesis specification."""
    is_valid, _ = spec.validate_route(route)
    return is_valid


def is_route_valid_for_stock(route: RouteNode, stock: set[SmilesStr]) -> bool:
    """checks if all starting materials (leaves) of a route are in the stock."""
    return set(route.starting_materials).issubset(stock)


def filter_and_deduplicate_beam(
    *,
    generations: list[str],
    spec: SynthesisSpec,
    stock: set[SmilesStr] | None = None,
) -> list[RouteNode]:
    """
    takes raw beam output and returns a list of unique, valid RouteNodes.
    this is the main post-processing pipeline coordinator.
    """
    unique_valid_routes: list[RouteNode] = []

    for gen_str in generations:
        parsed_result = parse_and_canonicalize(gen_str)
        if parsed_result is None:
            continue

        parsed_spec, route = parsed_result

        # sanity check: did the model hallucinate a different target?
        if parsed_spec.target != spec.target:
            continue

        # check for duplicates before doing more expensive checks
        if route in unique_valid_routes:
            continue

        if not is_route_valid_for_spec(route, parsed_spec):
            continue

        if stock and not is_route_valid_for_stock(route, stock):
            continue

        unique_valid_routes.append(route)

    return unique_valid_routes
