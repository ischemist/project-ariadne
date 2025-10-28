import gzip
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
    model.to(torch.bfloat16)  # trained in bf16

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
    model.to(device)
    model.eval()
    if device == "cuda":
        model = torch.compile(model, mode="reduce-overhead", fullgraph=True)
    return model
