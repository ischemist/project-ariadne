from collections import defaultdict

import torch

from directmultistep.data.prompt import SynthesisSpec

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
    specs: list[SynthesisSpec],
    batch_size: int,
) -> list[list[SynthesisSpec]]:
    """
    creates balanced batches of synthesis specifications for fair benchmarking.

    specs are grouped by their expected generation complexity to minimize variance
    within batches. this ensures fair comparison when benchmarking batch vs sequential inference.

    grouping strategy:
    1. specs WITH route_length specified: grouped by exact route_length value
    2. specs WITHOUT route_length: grouped by SMILES length (proxy for complexity)
    3. specs with/without route_length are never mixed in the same batch

    args:
        specs: list of synthesis specifications to batch
        batch_size: maximum number of specs per batch

    returns:
        list of batches, where each batch is a list of specs with similar complexity

    raises:
        ValueError: if batch_size <= 0
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if not specs:
        return []

    # separate specs by whether they have route_length specified
    specs_with_length: dict[int, list[SynthesisSpec]] = defaultdict(list)
    specs_without_length: dict[int, list[SynthesisSpec]] = defaultdict(list)

    for spec in specs:
        if spec.route_length is not None:
            # group by exact route_length
            specs_with_length[spec.route_length].append(spec)
        else:
            # group by SMILES length as complexity proxy
            smiles_length = len(spec.target)
            specs_without_length[smiles_length].append(spec)

    # create batches from each group
    batches: list[list[SynthesisSpec]] = []

    # process specs with route_length first, then those without
    for group_dict in [specs_with_length, specs_without_length]:
        for key in sorted(group_dict.keys()):
            group_specs = group_dict[key]
            # split group into batches of size batch_size
            for i in range(0, len(group_specs), batch_size):
                batches.append(group_specs[i : i + batch_size])

    return batches
