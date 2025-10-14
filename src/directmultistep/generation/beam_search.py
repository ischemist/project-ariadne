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
        current_length = input_ids.shape[-1]

        # 1. get log probabilities from raw logits
        next_log_probs = torch.log_softmax(next_scores, dim=-1)

        # 2. calculate all candidate scores (un-normalized)
        candidate_scores = self.beam_scores.unsqueeze(-1) + next_log_probs

        # 3. apply length penalty for ranking
        # we calculate a normalized score for selection, but store the original.
        penalty = ((current_length + 1) ** self.length_penalty) if self.length_penalty > 0 else 1.0
        norm_candidate_scores = candidate_scores / penalty

        # 4. handle first step and finished beams
        if current_length == 1:
            norm_candidate_scores[:, 1:, :] = -1e9

        # mask out candidates from already finished beams
        norm_candidate_scores = norm_candidate_scores.masked_fill(self.is_done.unsqueeze(-1), -1e9)

        # 5. create a combined pool of candidates
        # pool 1: the top 2*S new candidates (heuristic to have enough options)
        norm_scores_flat = norm_candidate_scores.view(B, S * V)
        cand_norm_scores, cand_indices = torch.topk(norm_scores_flat, 2 * S, dim=-1)

        # pool 2: the scores of already-finished beams
        # they must also be length-normalized for a fair comparison.
        # note: length is `current_length`, not `current_length + 1` for finished beams.
        finished_penalty = (current_length**self.length_penalty) if self.length_penalty > 0 else 1.0
        finished_norm_scores = (self.beam_scores / finished_penalty).masked_fill(~self.is_done, -1e9)

        # combine the pools
        all_norm_scores = torch.cat([cand_norm_scores, finished_norm_scores], dim=1)

        # 6. select the top S winners from the combined pool
        _, top_indices = torch.topk(all_norm_scores, S, dim=1)

        # 7. gather the winning beam information
        # this is the most complex part: we need to figure out if a winner
        # came from the new candidates or the finished pool.

        # reconstruct winner info from cand_indices and finished_indices
        cand_beam_idx = cand_indices // V
        cand_tokens = cand_indices % V

        # for finished beams, the "parent" is itself, and the "token" is pad_token_id (sentinel)
        finished_beam_idx = torch.arange(S, device=self.device).expand(B, S)
        finished_tokens = torch.full((B, S), self.pad_token_id, device=self.device)

        all_beam_idx = torch.cat([cand_beam_idx, finished_beam_idx], dim=1)
        all_tokens = torch.cat([cand_tokens, finished_tokens], dim=1)

        # gather the final selections
        next_beam_indices = torch.gather(all_beam_idx, 1, top_indices)
        next_beam_tokens = torch.gather(all_tokens, 1, top_indices)

        # 8. gather the un-normalized scores for the winners
        # this is crucial for the next step's calculation
        unnorm_scores_flat = candidate_scores.view(B, S * V).gather(1, cand_indices)
        all_unnorm_scores = torch.cat([unnorm_scores_flat, self.beam_scores], dim=1)
        next_beam_scores = torch.gather(all_unnorm_scores, 1, top_indices)

        # 9. update state
        self.beam_scores = next_beam_scores
        self.is_done = self.is_done.gather(1, next_beam_indices) | (next_beam_tokens == self.eos_token_id)

        return {
            "next_beam_scores": self.beam_scores,
            "next_beam_tokens": next_beam_tokens,
            "next_beam_indices": next_beam_indices,
        }

    def finalize(self, sequences: Tensor, scores: Tensor) -> tuple[list[list[Tensor]], Tensor]:
        sorted_scores, sorted_indices = torch.sort(scores, dim=-1, descending=True)
        sorted_sequences = sequences.gather(1, sorted_indices.unsqueeze(-1).expand_as(sequences))

        output_sequences: list[list[Tensor]] = [[] for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            for j in range(self.beam_size):
                seq = sorted_sequences[i, j]
                pad_pos: int
                try:
                    pad_pos = int((seq == self.pad_token_id).nonzero(as_tuple=True)[0][0].item())
                except IndexError:
                    pad_pos = seq.shape[0]
                output_sequences[i].append(seq[:pad_pos])

        return output_sequences, sorted_scores
