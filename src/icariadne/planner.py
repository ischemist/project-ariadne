from pathlib import Path

import torch

from icariadne.data.io import load_vocab_config
from icariadne.data.prompt import SynthesisSpec
from icariadne.data.representation import RouteNode
from icariadne.data.tokenizer import SExpressionTokenizer
from icariadne.evaluation.processing import filter_and_deduplicate_beam
from icariadne.generation.generator import Generator
from icariadne.model.config import ModelConfig
from icariadne.model.utils import load_model_for_inference
from icariadne.types import SmilesStr


class SynthesisPlanner:
    """
    a high-level API for running retrosynthesis predictions with a trained model.
    this is the primary user-facing class for inference.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        model_config: ModelConfig,
        vocab_version: str = "v4_sexp_dms",
        device: str = "cuda",
    ):
        """
        initializes the planner by loading the model, tokenizer, and generator.

        args:
            checkpoint_path: path to the accelerate checkpoint directory (e.g., '.../step_10000').
            model_config_path: path to the model's architecture config yaml file.
            vocab_version: the vocabulary version to use (e.g., 'v4_sexp_dms').
            device: the device to run inference on ('cuda' or 'cpu').
        """
        # 1. load model and tokenizer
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
        specification: SynthesisSpec,
        stock: set[SmilesStr] | None = None,
        beam_size: int = 10,
        max_new_tokens: int = 512,
        length_penalty: float = 0.5,
        show_pbar: bool = False,
        cot_step: str | None = None,
        prune_after_tokens: int | None = None,
        continuation_beam_size: int | None = None,
        profile_generation: bool = False,
    ) -> list[RouteNode]:
        """
        generates and validates retrosynthesis plans for a target molecule.

        returns a list of valid, unique RouteNode objects, ranked by model score.
        an empty list is returned if no valid routes are found.
        """
        # 1. create the synthesis spec and prompt
        prompt_str = specification.to_generation_prompt(cot_step=cot_step)
        encoded_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
        prompt_ids = torch.tensor(
            encoded_ids,
            dtype=torch.long,
            device=self.model.device,
        ).unsqueeze(0)  # add batch dimension

        # 2. generate sequences with the model
        raw_sequences_tensors_BsL, _ = self.generator.generate(
            input_ids_BL=prompt_ids,
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            length_penalty=length_penalty,
            use_tqdm=show_pbar,
            prune_after_tokens=prune_after_tokens,
            continuation_beam_size=continuation_beam_size,
            profile=profile_generation,
        )

        # the generator returns a list per batch item. we have one item.
        generated_batch_item_sL = raw_sequences_tensors_BsL[0]

        # 3. decode and post-process
        # we need to reconstruct the full sequence string for the parser
        decoded_routes: list[str] = []
        for seq_tensor_L in generated_batch_item_sL:
            # seq_tensor includes the prompt. we decode the whole thing.
            full_sequence_str = self.tokenizer.decode(seq_tensor_L.tolist(), strip_special_tokens=True)
            decoded_routes.append(full_sequence_str)

        valid_routes = filter_and_deduplicate_beam(
            generations=decoded_routes,
            spec=specification,
            stock=stock,
        )

        return valid_routes

    @torch.no_grad()
    def batch_predict(
        self,
        specifications: list[SynthesisSpec],
        stock: set[SmilesStr] | None = None,
        beam_size: int = 10,
        max_new_tokens: int = 512,
        length_penalty: float = 0.5,
        show_pbar: bool = False,
        cot_step: str | None = None,
        prune_after_tokens: int | None = None,
        continuation_beam_size: int | None = None,
        profile_generation: bool = False,
    ) -> list[list[RouteNode]]:
        """
        generates and validates retrosynthesis plans for multiple target molecules in a single batch.

        this method is functionally equivalent to calling predict() on each specification
        sequentially, but batches the model forward passes for improved throughput.

        args:
            specifications: list of synthesis problems to solve.
            stock: optional set of available starting materials (applied to all specs).
            beam_size: number of beams for beam search.
            max_new_tokens: maximum number of tokens to generate per sequence.
            length_penalty: length penalty for beam search scoring.
            show_pbar: whether to show a progress bar during generation.

        returns:
            list of route lists, one per input specification. each inner list contains
            valid, unique RouteNode objects ranked by model score. empty lists are
            returned for specs where no valid routes are found.
        """
        if not specifications:
            return []

        # 1. encode all prompts and create batched input
        batch_prompt_strs = [spec.to_generation_prompt(cot_step=cot_step) for spec in specifications]
        batch_encoded_ids = [self.tokenizer.encode(prompt, add_special_tokens=False) for prompt in batch_prompt_strs]

        # convert to tensors (each can have different length)
        prompt_tensors = [
            torch.tensor(encoded_ids, dtype=torch.long, device=self.model.device) for encoded_ids in batch_encoded_ids
        ]

        # stack into a batch tensor (generator will handle padding internally)
        prompt_ids_BL = torch.nn.utils.rnn.pad_sequence(
            [t.flip(0) for t in prompt_tensors],  # flip for left-padding
            batch_first=True,
            padding_value=self.pad_token_id,
        ).flip(1)  # flip back

        # 2. generate sequences with the model (batched)
        raw_sequences_tensors_BsL, _ = self.generator.generate(
            input_ids_BL=prompt_ids_BL,
            beam_size=beam_size,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            length_penalty=length_penalty,
            use_tqdm=show_pbar,
            prune_after_tokens=prune_after_tokens,
            continuation_beam_size=continuation_beam_size,
            profile=profile_generation,
        )

        # 3. decode and post-process each batch item separately
        batch_results: list[list[RouteNode]] = []

        for batch_idx, spec in enumerate(specifications):
            generated_beams_sL = raw_sequences_tensors_BsL[batch_idx]

            # decode all beams for this batch item
            decoded_routes: list[str] = []
            for seq_tensor_L in generated_beams_sL:
                full_sequence_str = self.tokenizer.decode(seq_tensor_L.tolist(), strip_special_tokens=True)
                decoded_routes.append(full_sequence_str)

            # validate and filter routes for this specific spec
            valid_routes = filter_and_deduplicate_beam(
                generations=decoded_routes,
                spec=spec,
                stock=stock,
            )

            batch_results.append(valid_routes)

        return batch_results
