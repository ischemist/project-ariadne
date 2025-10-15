import torch

type Tensor = torch.Tensor


class BeamSearchScorer:
    """
    manages the state for a batched beam search operation. it tracks the
    sequences, scores, and completion status for multiple hypotheses (beams)
    for each item in a batch. this class is a stateless calculator; the
    orchestrating generate function is responsible for maintaining and passing
    the full state (like sequence lengths) at each step.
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

        self.beam_scores_Bs = torch.zeros((batch_size, beam_size), dtype=torch.float, device=device)
        self.beam_scores_Bs[:, 1:] = -1e9
        self.is_done_Bs = torch.zeros((batch_size, beam_size), dtype=torch.bool, device=device)

    @property
    def is_completely_done(self) -> bool:
        """returns true if all beams in all batches are finished."""
        return bool(self.is_done_Bs.all().item())

    def process(
        self,
        input_ids_BsL_gen: Tensor,
        next_scores_BsV: Tensor,
        sequence_lengths_Bs: Tensor,
        is_done_override_Bs: Tensor | None = None,
    ) -> dict[str, Tensor]:
        # here beam size is uppercase S to benefit from IDE highlighting ;)
        B, S = self.batch_size, self.beam_size

        # 1. get log probabilities from raw logits
        next_log_probs_BsV = torch.log_softmax(next_scores_BsV, dim=-1)

        # 2. calculate scores for all S*V candidates
        current_is_done_Bs = self.is_done_Bs
        if is_done_override_Bs is not None:
            current_is_done_Bs = current_is_done_Bs | is_done_override_Bs
        candidate_scores_BsV = self.beam_scores_Bs.unsqueeze(-1) + next_log_probs_BsV
        candidate_scores_BsV = candidate_scores_BsV.masked_fill(current_is_done_Bs.unsqueeze(-1), -1e9)

        # 3. create the candidate pool of s*s best new hypotheses
        top_cand_scores_Bss, top_cand_tokens_Bss = torch.topk(candidate_scores_BsV, S, dim=-1)
        beam_indices_Bss = torch.arange(S, device=self.device).view(1, S, 1).expand(B, S, S)

        scores_flat_BC = top_cand_scores_Bss.reshape(B, S * S)  # C := s* s
        tokens_flat_BC = top_cand_tokens_Bss.reshape(B, S * S)
        indices_flat_BC = beam_indices_Bss.reshape(B, S * S)

        # 4. create the pool of finished hypotheses
        finished_scores_Bs = self.beam_scores_Bs.masked_fill(~current_is_done_Bs, -1e9)

        # 5. normalize all candidates for ranking, using the true lengths
        # new candidates have length `parent_length + 1`
        parent_lengths_Bs = sequence_lengths_Bs.gather(1, indices_flat_BC.reshape(B, S, S)[:, :, 0])
        new_lengths_BC = parent_lengths_Bs.unsqueeze(-1).expand(B, S, S).reshape(B, S * S) + 1
        len_penalty_new = new_lengths_BC.float() ** self.length_penalty
        norm_scores_new_BC = scores_flat_BC / len_penalty_new

        # finished candidates use their own frozen length
        len_penalty_finished_Bs = sequence_lengths_Bs.float() ** self.length_penalty
        norm_scores_finished_Bs = finished_scores_Bs / len_penalty_finished_Bs.masked_fill(
            sequence_lengths_Bs == 0, 1.0
        )  # avoid div by zero

        # 6. combine pools and select the top S winners
        # J: joint candidate pool size (J = C + s, or s*s + s)
        all_norm_scores_BJ = torch.cat([norm_scores_new_BC, norm_scores_finished_Bs], dim=1)
        _, top_indices_Bs = torch.topk(all_norm_scores_BJ, S, dim=-1)

        # 7. gather winning information
        all_scores_BJ = torch.cat([scores_flat_BC, self.beam_scores_Bs], dim=1)
        all_tokens_BJ = torch.cat(
            [tokens_flat_BC, torch.full_like(finished_scores_Bs, self.pad_token_id, dtype=torch.long)], dim=1
        )
        all_indices_BJ = torch.cat([indices_flat_BC, torch.arange(S, device=self.device).expand(B, S)], dim=1)

        next_beam_scores_Bs = torch.gather(all_scores_BJ, 1, top_indices_Bs)
        next_beam_tokens_Bs = torch.gather(all_tokens_BJ, 1, top_indices_Bs)
        next_beam_indices_Bs = torch.gather(all_indices_BJ, 1, top_indices_Bs)

        # 8. update internal state for the next iteration
        self.beam_scores_Bs = next_beam_scores_Bs
        self.is_done_Bs = current_is_done_Bs.gather(1, next_beam_indices_Bs) | (
            next_beam_tokens_Bs == self.eos_token_id
        )

        return {
            "next_beam_scores_Bs": self.beam_scores_Bs,
            "next_beam_tokens_Bs": next_beam_tokens_Bs,
            "next_beam_indices_Bs": next_beam_indices_Bs,
        }

    def finalize(self, sequences_BsL: Tensor, scores_Bs: Tensor) -> tuple[list[list[Tensor]], Tensor]:
        sorted_scores_Bs, sorted_indices_Bs = torch.sort(scores_Bs, dim=-1, descending=True)
        sorted_sequences_BsL = sequences_BsL.gather(1, sorted_indices_Bs.unsqueeze(-1).expand_as(sequences_BsL))

        output_sequences_BsL: list[list[Tensor]] = [[] for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            for j in range(self.beam_size):
                seq_L = sorted_sequences_BsL[i, j]
                eos_indices = (seq_L == self.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_indices) > 0:
                    eos_pos = eos_indices[0]
                    output_sequences_BsL[i].append(seq_L[: eos_pos + 1])
                else:
                    pad_indices = (seq_L == self.pad_token_id).nonzero(as_tuple=True)[0]
                    if len(pad_indices) > 0:
                        pad_pos = pad_indices[0]
                        output_sequences_BsL[i].append(seq_L[:pad_pos])
                    else:
                        output_sequences_BsL[i].append(seq_L)

        return output_sequences_BsL, sorted_scores_Bs
