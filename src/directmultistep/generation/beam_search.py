# <src/directmultistep/generation/beam_search.py>
import torch

type Tensor = torch.Tensor


class BeamSearchScorer:
    """
    manages the state for a batched beam search operation. it tracks the
    sequences, scores, and completion status for multiple hypotheses (beams)
    for each item in a batch.
    """

    def __init__(
        self,
        batch_size: int,
        beam_size: int,
        eos_token_id: int,
        pad_token_id: int,
        device: torch.device | str,
        length_penalty: float = 0.0,
    ):
        self.batch_size = batch_size
        self.beam_size = beam_size
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.device = device
        self.length_penalty = length_penalty

        self.beam_scores = torch.zeros((batch_size, beam_size), dtype=torch.float, device=device)
        self.beam_scores[:, 1:] = -1e9
        self.is_done = torch.zeros((batch_size, beam_size), dtype=torch.bool, device=device)

    @property
    def is_completely_done(self) -> bool:
        """returns true if all beams in all batches are finished."""
        return bool(self.is_done.all().item())

    def process(self, input_ids: Tensor, next_scores: Tensor) -> dict[str, Tensor]:
        B, S, V = next_scores.shape
        # input_ids has shape (B*S, L_prev), we need L_prev
        current_length = input_ids.shape[-1]

        # 1. get log probabilities from raw logits
        next_log_probs = torch.log_softmax(next_scores, dim=-1)

        # 2. handle the first step expansion
        if current_length == 1:
            # only consider candidates from the first beam
            next_log_probs[:, 1:] = -1e9

        # 3. calculate scores for all S*V candidates
        candidate_scores = self.beam_scores.unsqueeze(-1) + next_log_probs

        # mask out scores from beams that are already done
        candidate_scores = candidate_scores.masked_fill(self.is_done.unsqueeze(-1), -1e9)

        # 4. create the candidate pool of S*S best new hypotheses
        # this is the faithful implementation: get top S tokens for EACH beam
        top_cand_scores_BSS, top_cand_tokens_BSS = torch.topk(candidate_scores, S, dim=-1)

        # create indices for the parent beams
        beam_indices_BSS = torch.arange(S, device=self.device).view(1, S, 1).expand(B, S, S)

        # flatten into a list of (score, token, parent_beam_idx)
        scores_flat_BSsq = top_cand_scores_BSS.reshape(B, S * S)
        tokens_flat_BSsq = top_cand_tokens_BSS.reshape(B, S * S)
        indices_flat_BSsq = beam_indices_BSS.reshape(B, S * S)

        # 5. create the pool of finished hypotheses
        finished_scores_BS = self.beam_scores.masked_fill(~self.is_done, -1e9)

        # 6. normalize all candidates for ranking
        # new candidates have length `current_length + 1`
        new_len = current_length + 1
        len_penalty_new = (new_len**self.length_penalty) if self.length_penalty > 0 else 1.0
        norm_scores_new = scores_flat_BSsq / len_penalty_new

        # finished candidates have length `current_length`
        len_penalty_finished = (current_length**self.length_penalty) if self.length_penalty > 0 else 1.0
        norm_scores_finished = finished_scores_BS / len_penalty_finished

        # 7. combine pools and select the top S winners
        all_norm_scores = torch.cat([norm_scores_new, norm_scores_finished], dim=1)
        _, top_indices = torch.topk(all_norm_scores, S, dim=-1)

        # 8. gather winning information
        # create combined tensors to gather from
        all_scores = torch.cat([scores_flat_BSsq, self.beam_scores], dim=1)
        all_tokens = torch.cat(
            [tokens_flat_BSsq, torch.full_like(finished_scores_BS, self.pad_token_id, dtype=torch.long)], dim=1
        )
        all_indices = torch.cat([indices_flat_BSsq, torch.arange(S, device=self.device).expand(B, S)], dim=1)

        next_beam_scores = torch.gather(all_scores, 1, top_indices)
        next_beam_tokens = torch.gather(all_tokens, 1, top_indices)
        next_beam_indices = torch.gather(all_indices, 1, top_indices)

        # 9. update internal state for the next iteration
        self.beam_scores = next_beam_scores
        # a beam is done if its parent was done OR it just generated an EOS token
        self.is_done = self.is_done.gather(1, next_beam_indices) | (next_beam_tokens == self.eos_token_id)

        return {
            "next_beam_scores": self.beam_scores,
            "next_beam_tokens": next_beam_tokens,
            "next_beam_indices": next_beam_indices,
        }

    def finalize(self, sequences: Tensor, scores: Tensor) -> tuple[list[list[Tensor]], Tensor]:
        # sort final beams by their scores
        sorted_scores, sorted_indices = torch.sort(scores, dim=-1, descending=True)
        sorted_sequences = sequences.gather(1, sorted_indices.unsqueeze(-1).expand_as(sequences))

        output_sequences: list[list[Tensor]] = [[] for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            for j in range(self.beam_size):
                seq = sorted_sequences[i, j]
                # find the first occurrence of EOS
                eos_indices = (seq == self.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_indices) > 0:
                    # truncate after the first EOS token
                    eos_pos = eos_indices[0]
                    output_sequences[i].append(seq[: eos_pos + 1])
                else:
                    # no EOS found, so let's just trim padding and return the whole thing
                    pad_indices = (seq == self.pad_token_id).nonzero(as_tuple=True)[0]
                    if len(pad_indices) > 0:
                        pad_pos = pad_indices[0]
                        output_sequences[i].append(seq[:pad_pos])
                    else:  # no pad either
                        output_sequences[i].append(seq)

        return output_sequences, sorted_scores
