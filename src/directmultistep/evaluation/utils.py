from collections import defaultdict

import torch

from directmultistep.evaluation.spec_generator import SpecWithMeta

torch._dynamo.config.cache_size_limit = 1024


def format_token_count(n: int) -> str:
    """formats a large integer into a human-readable string like '19.9B'."""
    if n < 1_000:
        return str(n)
    if n < 1_000_000:
        # No decimal for K, it's cleaner
        return f"{round(n / 1_000)}K"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n < 1_000_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    return f"{n / 1_000_000_000_000:.1f}T"


def create_balanced_batches(
    specs: list[SpecWithMeta],
    batch_size: int,
) -> list[list[SpecWithMeta]]:
    """
    creates balanced batches of synthesis specifications for efficient inference.

    specs are grouped by the route_length hint (index 2 of SpecWithMeta) to minimize
    padding waste within batches. the hint reflects the depth of the primary reference
    route and is a better complexity proxy than SMILES length, even in prompt modes
    that do not condition on route length (e.g. T mode).

    grouping strategy:
    1. specs WITH a route_length hint: grouped by exact hint value
    2. specs WITHOUT a hint (None): grouped by SMILES length as fallback proxy
    3. the two groups are never mixed in the same batch

    args:
        specs: list of SpecWithMeta tuples (spec, target_id, route_length_hint)
        batch_size: maximum number of specs per batch

    returns:
        list of batches, where each batch is a list of SpecWithMeta with similar complexity

    raises:
        ValueError: if batch_size <= 0
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if not specs:
        return []

    # separate specs by whether they have a route_length hint
    specs_with_hint: dict[int, list[SpecWithMeta]] = defaultdict(list)
    specs_without_hint: dict[int, list[SpecWithMeta]] = defaultdict(list)

    for item in specs:
        spec, _, hint = item
        if hint is not None:
            specs_with_hint[hint].append(item)
        else:
            specs_without_hint[len(spec.target)].append(item)

    batches: list[list[SpecWithMeta]] = []

    # process specs with hint first (better complexity signal), then fallback group
    for group_dict in [specs_with_hint, specs_without_hint]:
        for key in sorted(group_dict.keys()):
            group = group_dict[key]
            for i in range(0, len(group), batch_size):
                batches.append(group[i : i + batch_size])

    return batches
