from pathlib import Path
from typing import cast

import torch
import yaml
from pydantic import ValidationError

from directmultistep.data.io import load_vocab_config
from directmultistep.data.prompt import SynthesisSpec
from directmultistep.data.representation import RouteNode
from directmultistep.data.tokenizer import SExpressionTokenizer
from directmultistep.evaluation.postprocessing import filter_and_deduplicate_beam
from directmultistep.evaluation.utils import load_model_for_inference
from directmultistep.exceptions import ConfigurationError
from directmultistep.generation.generator import Generator
from directmultistep.model.config import ModelConfig


class SynthesisPlanner:
    """
    a high-level API for running retrosynthesis predictions with a trained model.
    this is the primary user-facing class for inference.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        model_config_path: Path,
        vocab_version: str = "v2_sexp_dms",
        device: str | torch.device = "cuda",
    ):
        """
        initializes the planner by loading the model, tokenizer, and generator.

        args:
            checkpoint_path: path to the accelerate checkpoint directory (e.g., '.../step_10000').
            model_config_path: path to the model's architecture config yaml file.
            vocab_version: the vocabulary version to use (e.g., 'v2_sexp_dms').
            device: the device to run inference on ('cuda' or 'cpu').
        """
        # 1. load model config
        try:
            with open(model_config_path) as f:
                config_dict = yaml.safe_load(f)
            model_config = ModelConfig.model_validate(config_dict)
        except (FileNotFoundError, yaml.YAMLError, ValidationError) as e:
            raise ConfigurationError(f"failed to load or validate model config at {model_config_path}") from e

        # 2. load model and tokenizer
        self.model = load_model_for_inference(model_config, checkpoint_path, device=device)
        self.tokenizer = SExpressionTokenizer()
        vocab_config = load_vocab_config(vocab_version)
        self.tokenizer.set_vocab(vocab_config)
        assert self.tokenizer.vocab is not None, "vocab must be set"

        self.pad_token_id = self.tokenizer.vocab[self.tokenizer.pad_token]
        self.eos_token_id = self.tokenizer.vocab[self.tokenizer.eos_token]

        # 3. instantiate generator
        self.generator = Generator(self.model)

    @torch.no_grad()
    def predict(
        self,
        target_smiles: str,
        route_length: int | None = None,
        required_sms: list[str] | None = None,
        stock: set[str] | None = None,
        beam_size: int = 10,
        max_new_tokens: int = 512,
        length_penalty: float = 0.5,
    ) -> list[RouteNode]:
        """
        generates and validates retrosynthesis plans for a target molecule.

        returns a list of valid, unique RouteNode objects, ranked by model score.
        an empty list is returned if no valid routes are found.
        """
        # 1. create the synthesis spec and prompt
        spec = SynthesisSpec(
            target=target_smiles,
            route_length=route_length,
            required_sms=required_sms,
        )
        prompt_str = spec.to_generation_prompt()
        encoded_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        prompt_ids = torch.tensor(
            encoded_ids,
            dtype=torch.long,
            device=cast(torch.device, self.model.device),
        ).unsqueeze(0)  # add batch dimension

        # 2. generate sequences with the model
        raw_sequences_tensors, _ = self.generator.generate(
            input_ids=prompt_ids,
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            length_penalty=length_penalty,
        )

        # the generator returns a list per batch item. we have one item.
        generated_batch_item = raw_sequences_tensors[0]

        # 3. decode and post-process
        # we need to reconstruct the full sequence string for the parser
        decoded_routes: list[str] = []
        for seq_tensor in generated_batch_item:
            # seq_tensor includes the prompt. we decode the whole thing.
            full_sequence_str = self.tokenizer.decode(seq_tensor.tolist(), strip_special_tokens=True)
            decoded_routes.append(full_sequence_str)

        valid_routes = filter_and_deduplicate_beam(
            generations=decoded_routes,
            spec=spec,
            stock=stock,
        )

        return valid_routes
