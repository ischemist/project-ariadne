import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from directmultistep.generation.beam_search import BeamSearchScorer
from directmultistep.generation.stopping_criteria import MaxLengthCriteria, StoppingCriteriaList

type Tensor = torch.Tensor


class Generator:
    """
    orchestrates the generation process using a model and a search strategy.
    it manages the main generation loop, state tensors (like the kv cache),
    and stopping conditions.
    """

    def __init__(self, model: nn.Module):
        self.model = model

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _prepare_inputs_for_generation(self, input_ids: Tensor, pad_token_id: int) -> tuple[Tensor, Tensor]:
        """left-pads a batch of input_ids and creates an attention mask."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        # left-pad inputs
        sequences = [seq.flip(0) for seq in input_ids]
        padded_flipped = pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)
        padded_inputs = padded_flipped.flip(1)

        attention_mask = (padded_inputs != pad_token_id).long()
        return padded_inputs, attention_mask

    def _reorder_cache(
        self, past_key_values: list[tuple[Tensor, Tensor]], beam_idx: Tensor
    ) -> list[tuple[Tensor, Tensor]]:
        """reorders the kv cache according to the selected beam indices."""
        reordered_past = []
        for layer_past in past_key_values:
            reordered_past.append(
                (
                    layer_past[0].index_select(0, beam_idx),
                    layer_past[1].index_select(0, beam_idx),
                )
            )
        return reordered_past

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        beam_size: int,
        max_new_tokens: int,
        eos_token_id: int,
        pad_token_id: int,
        length_penalty: float = 0.5,
        use_tqdm: bool = False,
    ) -> tuple[list[list[Tensor]], Tensor]:
        B, P = input_ids.shape
        S = beam_size

        # 1. initialize scorer and stopping criteria
        scorer = BeamSearchScorer(B, S, eos_token_id, pad_token_id, self.device, length_penalty)
        stopping_criteria = StoppingCriteriaList(
            [MaxLengthCriteria(max_length=P + max_new_tokens, pad_token_id=pad_token_id)]
        )

        # 2. handle initial prompt
        input_ids, attention_mask = self._prepare_inputs_for_generation(input_ids, pad_token_id)

        model_inputs = {"input_ids": input_ids.to(self.device), "attention_mask": attention_mask.to(self.device)}
        outputs = self.model.forward(**model_inputs, use_cache=True)
        next_logits, past_key_values = outputs

        # 3. handle the first expansion step manually
        next_log_probs = torch.log_softmax(next_logits[:, -1, :], dim=-1)
        next_scores, next_tokens = torch.topk(next_log_probs, S, dim=1)

        # update scorer state
        scorer.beam_scores = next_scores
        scorer.is_done = next_tokens == eos_token_id

        # prepare initial state for the main loop
        sequences = torch.cat([input_ids.unsqueeze(1).expand(B, S, P), next_tokens.unsqueeze(-1)], dim=-1)
        if past_key_values is not None:
            past_key_values = [
                (
                    layer_past[0].repeat_interleave(S, dim=0),
                    layer_past[1].repeat_interleave(S, dim=0),
                )
                for layer_past in past_key_values
            ]

        # track true lengths of generated part
        sequence_lengths = torch.ones(B, S, dtype=torch.long, device=self.device)

        # 4. main generation loop
        iterator = range(max_new_tokens - 1)
        if use_tqdm:
            pbar = tqdm(iterator, total=max_new_tokens - 1, desc="sampling tokens")
            iterator = pbar

        for _ in iterator:
            if scorer.is_completely_done:
                break

            # pack inputs for active beams
            last_tokens = sequences[:, :, -1].reshape(B * S, 1)

            outputs = self.model.forward(input_ids=last_tokens, past_key_values=past_key_values, use_cache=True)
            next_logits, past_key_values = outputs

            # get results from scorer
            process_outputs = scorer.process(
                sequences.reshape(B * S, -1)[:, P:],  # pass only generated part
                next_logits.view(B, S, -1),
                sequence_lengths,
                is_done_override=stopping_criteria.done,
            )

            next_beam_tokens = process_outputs["next_beam_tokens"]
            next_beam_indices = process_outputs["next_beam_indices"]

            # 5. update state with scorer results (the reordering step)
            # a. reorder sequences and lengths
            beam_indices_flat = (torch.arange(B, device=self.device) * S).view(-1, 1) + next_beam_indices
            sequences = sequences.view(B * S, -1)[beam_indices_flat.view(-1)].view(B, S, -1)
            sequence_lengths = sequence_lengths.gather(1, next_beam_indices)

            # b. append new tokens and update lengths
            sequences = torch.cat([sequences, next_beam_tokens.unsqueeze(-1)], dim=-1)
            sequence_lengths += (~scorer.is_done).long()  # increment length only for unfinished beams

            # c. reorder cache
            past_key_values = self._reorder_cache(past_key_values, beam_indices_flat.view(-1))

            if use_tqdm:
                done_batches = scorer.is_done.all(dim=1).sum().item()
                pbar.set_postfix({"done": f"{done_batches}/{B}"})
            if stopping_criteria(sequences, None):
                break

        if use_tqdm:
            pbar.close()

        # 6. finalize and return
        return scorer.finalize(sequences, scorer.beam_scores)
