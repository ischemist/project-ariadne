from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors

from icariadne.data.prompt import SynthesisSpec
from icariadne.exceptions import FileIOError
from icariadne.model import IcAriadneV2, create_model
from icariadne.model.config import ModelConfig

torch._dynamo.config.cache_size_limit = 1024


def unwrap_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """strip accelerate's optional `_module.` prefix from checkpoint keys."""
    unwrapped_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("_module."):
            unwrapped_state_dict[key[len("_module.") :]] = value
        else:
            unwrapped_state_dict[key] = value
    return unwrapped_state_dict


def load_compatible_state_dict(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    allow_missing_prefixes: tuple[str, ...] = ("confidence_head.",),
    allow_unexpected_prefixes: tuple[str, ...] = ("confidence_head.",),
) -> tuple[list[str], list[str]]:
    """
    load weights while tolerating optional head additions/removals.

    this keeps old trunk checkpoints usable when an experimental readout head is
    enabled, without silently accepting unrelated architecture drift.
    """
    missing_keys, unexpected_keys = model.load_state_dict(unwrap_state_dict_keys(state_dict), strict=False)
    bad_missing = [key for key in missing_keys if not key.startswith(allow_missing_prefixes)]
    bad_unexpected = [key for key in unexpected_keys if not key.startswith(allow_unexpected_prefixes)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"incompatible checkpoint keys: missing={bad_missing}, unexpected={bad_unexpected}")
    return list(missing_keys), list(unexpected_keys)


def load_model_for_inference(config: ModelConfig, checkpoint_path: Path, device: str = "cuda") -> IcAriadneV2:
    """instantiates a model and loads weights from an accelerate checkpoint file."""
    model = create_model(config)

    model_file = checkpoint_path / "model.safetensors"
    if not model_file.exists():
        raise FileIOError(
            f"model weights not found at {model_file}. ensure checkpoint is valid.",
            code="io.model_weights_not_found",
            context={"path": str(model_file)},
        )

    state_dict = load_safetensors(model_file, device="cpu")

    load_compatible_state_dict(model, state_dict)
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
    1. specs WITH route_depth specified: grouped by exact route_depth value
    2. specs WITHOUT route_depth: grouped by SMILES length (proxy for complexity)
    3. specs with/without route_depth are never mixed in the same batch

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

    # separate specs by whether they have route_depth specified
    specs_with_length: dict[int, list[SynthesisSpec]] = defaultdict(list)
    specs_without_length: dict[int, list[SynthesisSpec]] = defaultdict(list)

    for spec in specs:
        if spec.route_depth is not None:
            # group by exact route_depth
            specs_with_length[spec.route_depth].append(spec)
        else:
            # group by SMILES length as complexity proxy
            smiles_length = len(spec.query)
            specs_without_length[smiles_length].append(spec)

    # create batches from each group
    batches: list[list[SynthesisSpec]] = []

    # process specs with route_depth first, then those without
    for group_dict in [specs_with_length, specs_without_length]:
        for key in sorted(group_dict.keys()):
            group_specs = group_dict[key]
            # split group into batches of size batch_size
            for i in range(0, len(group_specs), batch_size):
                batches.append(group_specs[i : i + batch_size])

    return batches
