import gzip
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors

from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
from directmultistep.data.representation import RouteNode
from directmultistep.model import DirectMultiStepV2, create_model
from directmultistep.model.config import ModelConfig

torch._dynamo.config.cache_size_limit = 1024


def load_benchmark(path: Path) -> list[tuple[SynthesisSpec, RouteNode]]:
    """
    loads benchmark data from a gzipped file of full s-expression sequences.
    each line is parsed into a (spec, ground_truth_route) pair.
    """
    benchmark_pairs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # parse_synthesis_generation conveniently splits the sequence for us
            parsed_result = parse_synthesis_generation(line)
            benchmark_pairs.append((parsed_result.spec, parsed_result.route))
    return benchmark_pairs


def load_model_for_inference(config: ModelConfig, checkpoint_path: Path, device: str = "cuda") -> DirectMultiStepV2:
    """instantiates a model and loads weights from an accelerate checkpoint file."""
    model = create_model(config)

    model_file = checkpoint_path / "model.safetensors"
    if not model_file.exists():
        raise FileNotFoundError(f"model weights not found at {model_file}. ensure checkpoint is valid.")

    state_dict = load_safetensors(model_file, device="cpu")

    unwrapped_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("_module."):
            unwrapped_state_dict[key[len("_module.") :]] = value
        else:
            unwrapped_state_dict[key] = value

    model.load_state_dict(unwrapped_state_dict)
    model.to(torch.bfloat16)  # trained in bf16
    model.to(device)
    model.eval()
    return model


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

    # process specs with route_length first
    for length in sorted(specs_with_length.keys()):
        group_specs = specs_with_length[length]
        # split group into batches of size batch_size
        for i in range(0, len(group_specs), batch_size):
            batches.append(group_specs[i : i + batch_size])

    # then process specs without route_length
    for smiles_len in sorted(specs_without_length.keys()):
        group_specs = specs_without_length[smiles_len]
        # split group into batches of size batch_size
        for i in range(0, len(group_specs), batch_size):
            batches.append(group_specs[i : i + batch_size])

    return batches
