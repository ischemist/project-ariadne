from retrocast.models.benchmark import BenchmarkSet
from rich.console import Console

from directmultistep.data.prompt import PromptMode, SmStrategy, SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.logging import logger

console = Console()

# (spec, benchmark_id, route_depth_hint)
# route_depth_hint is always the primary-route depth when available, regardless of
# prompt mode. it is used purely for batching complexity grouping and never written
# into the prompt (spec.route_depth controls that separately).
type SpecWithMeta = tuple[SynthesisSpec, str, int | None]


def generate_specs_from_benchmark(
    benchmark: BenchmarkSet,
    prompt_mode: PromptMode,
) -> list[SpecWithMeta]:
    """
    generates a list of synthesis specifications from a retrocast benchmark.

    handles different prompt modes (t, tl, ts, tls) by extracting the necessary
    information (query, route depth, required leaves) from the benchmark entries.

    args:
        benchmark: the loaded retrocast benchmark set.
        prompt_mode: the type of prompt to generate ('t', 'tl', 'ts', 'tls').

    returns:
        a list of SpecWithMeta tuples, where each tuple contains:
        - a `SynthesisSpec` object for the model.
        - the original benchmark target id for result tracking.
        - the route depth hint from the primary route (for batching complexity
          grouping), or None if no primary route exists. this value is never
          written into the prompt; spec.route_depth controls that separately.
    """
    specs_with_ids: list[SpecWithMeta] = []
    skipped_count = 0

    for target_bm in benchmark.targets.values():
        target_id = target_bm.id

        # always build dms_route when a primary route is available so we can
        # extract route depth as a batching hint even in T/TS modes.
        if target_bm.primary_route:
            dms_route = RouteNode.from_retrocast_route(target_bm.primary_route)
            route_depth = dms_route.route_depth
        else:
            dms_route = None
            route_depth = None

        # modes that condition on route info require a primary route to exist.
        if (prompt_mode.requires_length or prompt_mode.sm_strategy != SmStrategy.NONE) and dms_route is None:
            skipped_count += 1
            continue

        # determine the list of sm lists to iterate over.
        # for most modes, this is just a list with one element.
        # for 'EACH' mode, it's a list of lists, one for each sm.
        required_leaves_list: list[list[str] | None] = [None]
        if prompt_mode.sm_strategy == SmStrategy.DEEPEST:
            assert dms_route is not None
            required_leaves_list = [[dms_route.get_deepest_leaf()]]
        elif prompt_mode.sm_strategy == SmStrategy.EACH:
            assert dms_route is not None
            required_leaves_list = [[sm] for sm in dms_route.starting_materials]
        elif prompt_mode.sm_strategy == SmStrategy.COMBINED:
            assert dms_route is not None
            required_leaves_list = [list(dms_route.starting_materials)]

        # now, create a spec for each sm combination
        for leaves_to_require in required_leaves_list:
            spec = SynthesisSpec.from_str(
                query=target_bm.smiles,
                route_depth=route_depth if prompt_mode.requires_length else None,
                required_leaves=leaves_to_require,
            )
            specs_with_ids.append((spec, target_id, route_depth))

    if skipped_count > 0:
        logger.warning(
            f"skipped {skipped_count} targets because they lacked a ground truth route, "
            f"which is required for prompt mode '{prompt_mode.value}'."
        )

    console.log(
        f"generated [cyan]{len(specs_with_ids)}[/] synthesis specs for prompt mode [bold]'{prompt_mode.value}'[/]."
    )
    return specs_with_ids
