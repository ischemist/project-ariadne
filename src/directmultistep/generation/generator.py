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

    def _prepare_inputs_for_generation(self, input_ids_BL: Tensor, pad_token_id: int) -> tuple[Tensor, Tensor]:
        """left-pads a batch of input_ids and creates an attention mask."""
        if input_ids_BL.ndim == 1:
            input_ids_BL = input_ids_BL.unsqueeze(0)

        # left-pad inputs
        sequences_L = [seq.flip(0) for seq in input_ids_BL]
        padded_flipped_BL = pad_sequence(sequences_L, batch_first=True, padding_value=pad_token_id)
        padded_inputs_BL = padded_flipped_BL.flip(1)

        attention_mask_BL = padded_inputs_BL != pad_token_id
        return padded_inputs_BL, attention_mask_BL

    def _reorder_cache(
        self, past_key_values: list[tuple[Tensor, Tensor]], beam_idx: Tensor
    ) -> list[tuple[Tensor, Tensor]]:
        """reorders the kv cache according to the selected beam indices."""
        reordered_past = []
        for layer_past in past_key_values:
            reordered_past.append(
                (
                    layer_past[0].index_select(0, beam_idx).contiguous(),
                    layer_past[1].index_select(0, beam_idx).contiguous(),
                )
            )
        return reordered_past

    @torch.inference_mode()
    def generate(
        self,
        input_ids_BL: Tensor,
        beam_size: int,
        max_new_tokens: int,
        eos_token_id: int,
        pad_token_id: int,
        length_penalty: float = 0.5,
        use_tqdm: bool = False,
    ) -> tuple[list[list[Tensor]], Tensor]:
        with torch.autocast(device_type=str(self.device.type), dtype=torch.bfloat16):
            B, L_prompt = input_ids_BL.shape
            S = beam_size

            # 1. initialize scorer and stopping criteria
            scorer = BeamSearchScorer(B, S, eos_token_id, pad_token_id, self.device, length_penalty)
            stopping_criteria = StoppingCriteriaList(
                [MaxLengthCriteria(max_length=L_prompt + max_new_tokens, pad_token_id=pad_token_id)]
            )

            # 2. handle initial prompt
            padded_input_ids_BL, attention_mask_BL = self._prepare_inputs_for_generation(input_ids_BL, pad_token_id)

            # the prompt lengths are the number of non-pad tokens in the original right-padded input
            # this is necessary for the model to apply the bidirectional mask to the prompt correctly.
            prompt_lengths_B = (input_ids_BL != pad_token_id).sum(dim=1)

            prompt_lengths_for_model = prompt_lengths_B.to(self.device) if self.model.use_prefix_lm else None

            outputs = self.model.forward(
                input_ids_BL=padded_input_ids_BL.to(self.device),
                padding_mask_BL=attention_mask_BL.to(self.device),
                prompt_lengths_B=prompt_lengths_for_model,
                use_cache=True,
            )
            next_logits_BLV, past_key_values, _, _ = outputs

            # 3. handle the first expansion step manually
            next_log_probs_BV = torch.log_softmax(next_logits_BLV[:, -1, :], dim=-1)
            next_scores_Bs, next_tokens_Bs = torch.topk(next_log_probs_BV, S, dim=1)

            # update scorer state
            scorer.beam_scores_Bs = next_scores_Bs
            scorer.is_done_Bs = next_tokens_Bs == eos_token_id

            # prepare initial state for the main loop
            sequences_BsL = torch.cat(
                [padded_input_ids_BL.unsqueeze(1).expand(B, S, L_prompt), next_tokens_Bs.unsqueeze(-1)], dim=-1
            )
            if past_key_values is not None:
                past_key_values = [
                    (
                        layer_past[0].repeat_interleave(S, dim=0),
                        layer_past[1].repeat_interleave(S, dim=0),
                    )
                    for layer_past in past_key_values
                ]

            # track true lengths of generated part
            sequence_lengths_Bs = torch.ones(B, S, dtype=torch.long, device=self.device)
            prompt_lengths_N = prompt_lengths_B.repeat_interleave(S, dim=0)

            # 4. main generation loop
            iterator = range(max_new_tokens - 1)
            if use_tqdm:
                pbar = tqdm(iterator, total=max_new_tokens - 1, desc="generating routes", unit="tokens")
                iterator = pbar

            for _ in iterator:
                if scorer.is_completely_done:
                    break

                # pack inputs for active beams, N = B*s
                last_tokens_N1 = sequences_BsL[:, :, -1].reshape(B * S, 1)

                outputs = self.model.forward(
                    input_ids_BL=last_tokens_N1,
                    past_key_values=past_key_values,
                    prompt_lengths_B=prompt_lengths_N,
                    use_cache=True,
                )
                next_logits_N1V, past_key_values, _, _ = outputs

                # get results from scorer
                process_outputs = scorer.process(
                    input_ids_BsL_gen=sequences_BsL.reshape(B * S, -1)[:, L_prompt:],  # pass only generated part
                    next_scores_BsV=next_logits_N1V.view(B, S, -1),
                    sequence_lengths_Bs=sequence_lengths_Bs,
                    is_done_override_Bs=stopping_criteria.done_Bs,
                )

                next_beam_tokens_Bs = process_outputs["next_beam_tokens_Bs"]
                next_beam_indices_Bs = process_outputs["next_beam_indices_Bs"]

                # 5. update state with scorer results (the reordering step)
                # a. reorder sequences and lengths
                beam_indices_flat_Bs = (torch.arange(B, device=self.device) * S).view(-1, 1) + next_beam_indices_Bs
                sequences_BsL = sequences_BsL.view(B * S, -1)[beam_indices_flat_Bs.view(-1)].view(B, S, -1)
                sequence_lengths_Bs = sequence_lengths_Bs.gather(1, next_beam_indices_Bs)

                # b. append new tokens and update lengths
                sequences_BsL = torch.cat([sequences_BsL, next_beam_tokens_Bs.unsqueeze(-1)], dim=-1)
                sequence_lengths_Bs += (~scorer.is_done_Bs).long()  # increment length only for unfinished beams

                # c. reorder cache
                past_key_values = self._reorder_cache(past_key_values, beam_indices_flat_Bs.view(-1))

                if use_tqdm:
                    done_batches = scorer.is_done_Bs.all(dim=1).sum().item()
                    pbar.set_postfix({"done": f"{done_batches}/{B}"})
                if stopping_criteria(sequences_BsL, None):
                    break

            if use_tqdm:
                pbar.close()

            # 6. finalize and return
            return scorer.finalize(sequences_BsL, scorer.beam_scores_Bs)
