import time
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from icariadne.generation.beam_search import BeamSearchScorer
from icariadne.generation.stopping_criteria import MaxLengthCriteria, StoppingCriteriaList

type Tensor = torch.Tensor


@dataclass(frozen=True)
class GenerationProfile:
    batch_size: int
    initial_beam_size: int
    final_beam_size: int
    max_new_tokens: int
    generated_tokens: int
    prompt_tokens: int
    forward_calls: int
    wall_time_s: float
    pruned_at_generated_tokens: int | None
    cuda_peak_allocated_mb: float | None
    cuda_peak_reserved_mb: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


class Generator:
    """
    orchestrates the generation process using a model and a search strategy.
    it manages the main generation loop, state tensors (like the kv cache),
    and stopping conditions.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.last_profile: GenerationProfile | None = None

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

    def _cuda_memory_mb(self) -> tuple[float | None, float | None]:
        device = self.device
        if device.type != "cuda":
            return None, None
        return (
            torch.cuda.max_memory_allocated(device) / 1024**2,
            torch.cuda.max_memory_reserved(device) / 1024**2,
        )

    def _sync_if_cuda(self) -> None:
        device = self.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def _reset_peak_memory_if_cuda(self) -> None:
        device = self.device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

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
        prune_after_tokens: int | None = None,
        continuation_beam_size: int | None = None,
        profile: bool = False,
    ) -> tuple[list[list[Tensor]], Tensor]:
        if continuation_beam_size is not None and continuation_beam_size > beam_size:
            raise ValueError("continuation_beam_size cannot exceed beam_size.")
        if continuation_beam_size is not None and continuation_beam_size < 1:
            raise ValueError("continuation_beam_size must be positive.")
        if prune_after_tokens is not None and prune_after_tokens < 1:
            raise ValueError("prune_after_tokens must be positive.")
        if continuation_beam_size is not None and prune_after_tokens is None:
            raise ValueError("prune_after_tokens is required when continuation_beam_size is set.")

        self.last_profile = None
        if profile:
            self._reset_peak_memory_if_cuda()
            self._sync_if_cuda()
        wall_start = time.perf_counter()
        forward_calls = 0
        generated_tokens = 0
        pruned_at_generated_tokens: int | None = None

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
            forward_calls += 1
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
            generated_tokens = 1

            if (
                continuation_beam_size is not None
                and prune_after_tokens is not None
                and generated_tokens >= prune_after_tokens
                and continuation_beam_size < S
            ):
                (
                    S,
                    sequences_BsL,
                    sequence_lengths_Bs,
                    past_key_values,
                    prompt_lengths_N,
                ) = self._prune_beams(
                    batch_size=B,
                    beam_size=S,
                    keep_beam_size=continuation_beam_size,
                    sequences_BsL=sequences_BsL,
                    sequence_lengths_Bs=sequence_lengths_Bs,
                    past_key_values=past_key_values,
                    prompt_lengths_B=prompt_lengths_B,
                    scorer=scorer,
                    length_penalty=length_penalty,
                )
                pruned_at_generated_tokens = generated_tokens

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
                forward_calls += 1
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
                generated_tokens += 1

                # c. reorder cache
                past_key_values = self._reorder_cache(past_key_values, beam_indices_flat_Bs.view(-1))

                if (
                    pruned_at_generated_tokens is None
                    and continuation_beam_size is not None
                    and prune_after_tokens is not None
                    and generated_tokens >= prune_after_tokens
                    and continuation_beam_size < S
                ):
                    (
                        S,
                        sequences_BsL,
                        sequence_lengths_Bs,
                        past_key_values,
                        prompt_lengths_N,
                    ) = self._prune_beams(
                        batch_size=B,
                        beam_size=S,
                        keep_beam_size=continuation_beam_size,
                        sequences_BsL=sequences_BsL,
                        sequence_lengths_Bs=sequence_lengths_Bs,
                        past_key_values=past_key_values,
                        prompt_lengths_B=prompt_lengths_B,
                        scorer=scorer,
                        length_penalty=length_penalty,
                    )
                    pruned_at_generated_tokens = generated_tokens

                if use_tqdm:
                    done_batches = scorer.is_done_Bs.all(dim=1).sum().item()
                    pbar.set_postfix({"done": f"{done_batches}/{B}"})
                if stopping_criteria(sequences_BsL, None):
                    break

            if use_tqdm:
                pbar.close()

            # 6. finalize and return
            outputs_BsL, scores_Bs = scorer.finalize(sequences_BsL, scorer.beam_scores_Bs)

        if profile:
            self._sync_if_cuda()
            cuda_peak_allocated_mb, cuda_peak_reserved_mb = self._cuda_memory_mb()
            self.last_profile = GenerationProfile(
                batch_size=B,
                initial_beam_size=beam_size,
                final_beam_size=S,
                max_new_tokens=max_new_tokens,
                generated_tokens=generated_tokens,
                prompt_tokens=int((input_ids_BL != pad_token_id).sum().item()),
                forward_calls=forward_calls,
                wall_time_s=time.perf_counter() - wall_start,
                pruned_at_generated_tokens=pruned_at_generated_tokens,
                cuda_peak_allocated_mb=cuda_peak_allocated_mb,
                cuda_peak_reserved_mb=cuda_peak_reserved_mb,
            )

        return outputs_BsL, scores_Bs

    def _prune_beams(
        self,
        *,
        batch_size: int,
        beam_size: int,
        keep_beam_size: int,
        sequences_BsL: Tensor,
        sequence_lengths_Bs: Tensor,
        past_key_values: list[tuple[Tensor, Tensor]] | None,
        prompt_lengths_B: Tensor,
        scorer: BeamSearchScorer,
        length_penalty: float,
    ) -> tuple[int, Tensor, Tensor, list[tuple[Tensor, Tensor]] | None, Tensor]:
        norm_scores_Bs = scorer.beam_scores_Bs / sequence_lengths_Bs.float().clamp_min(1.0) ** length_penalty
        _, keep_indices_Bk = torch.topk(norm_scores_Bs, keep_beam_size, dim=1)
        sequences_BkL = sequences_BsL.gather(1, keep_indices_Bk.unsqueeze(-1).expand(-1, -1, sequences_BsL.size(-1)))
        sequence_lengths_Bk = sequence_lengths_Bs.gather(1, keep_indices_Bk)
        scorer.beam_scores_Bs = scorer.beam_scores_Bs.gather(1, keep_indices_Bk)
        scorer.is_done_Bs = scorer.is_done_Bs.gather(1, keep_indices_Bk)
        scorer.beam_size = keep_beam_size

        if past_key_values is not None:
            beam_indices_flat_Bk = (
                torch.arange(batch_size, device=self.device, dtype=torch.long).view(-1, 1) * beam_size + keep_indices_Bk
            )
            past_key_values = self._reorder_cache(past_key_values, beam_indices_flat_Bk.view(-1))

        prompt_lengths_N = prompt_lengths_B.repeat_interleave(keep_beam_size, dim=0)
        return keep_beam_size, sequences_BkL, sequence_lengths_Bk, past_key_values, prompt_lengths_N
