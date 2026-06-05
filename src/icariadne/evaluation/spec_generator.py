from retrocast.models.task import Benchmark, RequiredLeavesConstraint, RouteDepthConstraint
from rich.console import Console

from icariadne.data.prompt import PromptMode, SmStrategy, SynthesisSpec

console = Console()

# (spec, benchmark_id, route_depth_hint)
# route_depth_hint is used for batching complexity grouping and never written into
# the prompt (spec.route_depth controls that separately).
type SpecWithMeta = tuple[SynthesisSpec, str, int | None]


def generate_specs_from_benchmark(
    benchmark: Benchmark,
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
        - the route depth hint from benchmark constraints for batching complexity
          grouping, or None if unconstrained. this value is never written into
          the prompt; spec.route_depth controls that separately.
    """
    specs_with_ids: list[SpecWithMeta] = []

    for target_bm in benchmark.targets.values():
        target_id = target_bm.id
        constraints = benchmark.effective_constraints(target_id)

        route_depth = None
        required_leaves = []
        for constraint in constraints:
            if isinstance(constraint, RouteDepthConstraint) and isinstance(constraint.max_depth, int):
                route_depth = constraint.max_depth
            elif isinstance(constraint, RequiredLeavesConstraint):
                required_leaves = [str(smiles) for smiles in constraint.smiles]

        if prompt_mode.requires_length and route_depth is None:
            raise ValueError(f"{target_id}: prompt mode {prompt_mode.value} requires an integer route_depth constraint")

        if prompt_mode.sm_strategy != SmStrategy.NONE and not required_leaves:
            raise ValueError(
                f"{target_id}: prompt mode {prompt_mode.value} requires required_leaves_smiles constraints"
            )

        if prompt_mode.sm_strategy == SmStrategy.NONE:
            required_leaves_options: list[list[str] | None] = [None]
        elif prompt_mode.sm_strategy == SmStrategy.EACH:
            required_leaves_options = [[leaf] for leaf in required_leaves]
        elif prompt_mode.sm_strategy == SmStrategy.DEEPEST:
            if len(required_leaves) != 1:
                raise ValueError(
                    f"{target_id}: prompt mode {prompt_mode.value} requires exactly one required leaf constraint"
                )
            required_leaves_options = [required_leaves]
        else:
            required_leaves_options = [required_leaves]

        for leaves_to_require in required_leaves_options:
            spec = SynthesisSpec.from_str(
                query=target_bm.smiles,
                route_depth=route_depth if prompt_mode.requires_length else None,
                required_leaves=leaves_to_require,
            )
            specs_with_ids.append((spec, target_id, route_depth))

    console.log(
        f"generated [cyan]{len(specs_with_ids)}[/] synthesis specs for prompt mode [bold]'{prompt_mode.value}'[/]."
    )
    return specs_with_ids
