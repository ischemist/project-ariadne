from retrocast.models.benchmark import BenchmarkSet
from rich.console import Console

from directmultistep.data.prompt import PromptMode, SmStrategy, SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.logging import logger

console = Console()


def generate_specs_from_benchmark(
    benchmark: BenchmarkSet,
    prompt_mode: PromptMode,
) -> list[tuple[SynthesisSpec, str]]:
    """
    generates a list of synthesis specifications from a retrocast benchmark.

    handles different prompt modes (t, tl, ts, tls) by extracting the necessary
    information (target, length, starting materials) from the benchmark targets.

    args:
        benchmark: the loaded retrocast benchmark set.
        prompt_mode: the type of prompt to generate ('t', 'tl', 'ts', 'tls').

    returns:
        a list of tuples, where each tuple contains:
        - a `SynthesisSpec` object for the model.
        - the original `target_id` from the benchmark for result tracking.
    """
    specs_with_ids: list[tuple[SynthesisSpec, str]] = []
    skipped_count = 0

    for target_bm in benchmark.targets.values():
        target_id = target_bm.id

        if prompt_mode.requires_length or prompt_mode.sm_strategy != SmStrategy.NONE:
            if not target_bm.primary_route:
                skipped_count += 1
                continue

            # convert to dms representation once if needed for route info
            dms_route = RouteNode.from_retrocast_route(target_bm.primary_route)
            route_len = dms_route.route_length
        else:
            dms_route = None
            route_len = None

        # determine the list of sm lists to iterate over.
        # for most modes, this is just a list with one element.
        # for 'EACH' mode, it's a list of lists, one for each sm.
        required_sms_list: list[list[str] | None] = [None]
        if prompt_mode.sm_strategy == SmStrategy.DEEPEST:
            assert dms_route is not None
            required_sms_list = [[dms_route.get_deepest_leaf()]]
        elif prompt_mode.sm_strategy == SmStrategy.EACH:
            assert dms_route is not None
            required_sms_list = [[sm] for sm in dms_route.starting_materials]
        elif prompt_mode.sm_strategy == SmStrategy.COMBINED:
            assert dms_route is not None
            required_sms_list = [list(dms_route.starting_materials)]

        # now, create a spec for each sm combination
        for sms_to_require in required_sms_list:
            spec = SynthesisSpec.from_str(
                target=target_bm.smiles,
                route_length=route_len if prompt_mode.requires_length else None,
                required_sms=sms_to_require,
            )
            specs_with_ids.append((spec, target_id))

    if skipped_count > 0:
        logger.warning(
            f"skipped {skipped_count} targets because they lacked a ground truth route, "
            f"which is required for prompt mode '{prompt_mode.value}'."
        )

    console.log(
        f"generated [cyan]{len(specs_with_ids)}[/] synthesis specs for prompt mode [bold]'{prompt_mode.value}'[/]."
    )
    return specs_with_ids
