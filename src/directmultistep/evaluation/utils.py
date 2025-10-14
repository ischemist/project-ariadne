import gzip
from pathlib import Path

import torch

from directmultistep.data.prompt import SynthesisSpec, parse_synthesis_generation
from directmultistep.data.representation import RouteNode
from directmultistep.logging import logger
from directmultistep.model import DirectMultiStepV2, create_model
from directmultistep.model.config import ModelConfig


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


def load_stock(path: Path, skip_header: bool = False) -> set[str]:
    """
    loads a chemical stock from a file with one smiles per line.
    this function ASSUMES the stock file is already canonicalized for performance.
    """
    logger.warning("loading stock without canonicalization. ensure stock file is pre-canonicalized.")
    with open(path) as f:
        if skip_header:
            next(f)
        return {line.strip() for line in f if line.strip()}


def load_model_for_inference(
    config: ModelConfig, checkpoint_path: Path, device: str | torch.device = "cuda"
) -> DirectMultiStepV2:
    """instantiates a model and loads weights from an accelerate checkpoint file."""
    model = create_model(config)

    model_file = checkpoint_path / "pytorch_model.bin"
    if not model_file.exists():
        raise FileNotFoundError(f"model weights not found at {model_file}. ensure checkpoint is valid.")

    state_dict = torch.load(model_file, map_location="cpu")

    unwrapped_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith("_module."):
            unwrapped_state_dict[key[len("_module.") :]] = value
        else:
            unwrapped_state_dict[key] = value

    model.load_state_dict(unwrapped_state_dict)
    model.to(device)
    model.eval()
    return model
