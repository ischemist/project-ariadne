from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException
from directmultistep.types import SmilesStr


def filter_and_deduplicate_beam(
    *,
    generations: list[str],
    spec: SynthesisSpec,
    stock: set[SmilesStr] | None = None,
) -> list[RouteNode]:
    """
    takes raw beam output strings and returns a list of unique, valid RouteNodes.
    this is the main post-processing pipeline.
    """
    unique_valid_routes: list[RouteNode] = []

    for gen_str in generations:
        try:
            # 1. parse and canonicalize
            parsed_result = parse_synthesis_generation(gen_str)
            parsed_spec, route = parsed_result.spec, parsed_result.route.canonicalize()

            # 2. validate against spec
            if parsed_spec.target != spec.target:
                continue
            is_valid_for_spec, _ = spec.validate_route(route)
            if not is_valid_for_spec:
                continue

            # 3. validate against stock
            if stock and not set(route.starting_materials).issubset(stock):
                continue

            # 4. deduplicate
            if route in unique_valid_routes:
                continue

            unique_valid_routes.append(route)

        except DMSException:
            # catches parsing errors, invalid smiles, etc.
            continue

    return unique_valid_routes
