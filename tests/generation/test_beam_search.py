import pytest
import torch

from directmultistep.generation.beam_search import BeamSearchScorer

type Tensor = torch.Tensor


@pytest.mark.unit
class TestBeamSearchScorer:
    def test_initialization(self, beam_scorer: BeamSearchScorer):
        """tests that the scorer's state is initialized correctly."""
        # arrange
        B, S = beam_scorer.batch_size, beam_scorer.beam_size
        expected_scores = torch.tensor([[0.0, -1e9], [0.0, -1e9]], dtype=torch.float)

        # assert
        assert beam_scorer.beam_size == S
        assert beam_scorer.batch_size == B
        assert not beam_scorer.is_done.any()
        assert torch.allclose(beam_scorer.beam_scores, expected_scores)

    def test_process_first_step(self, beam_scorer: BeamSearchScorer):
        """
        tests the first generation step, where we expand from a single
        starting point for each batch item.
        """
        # arrange
        # at the first step, input_ids are just the prompt, so current_length=1
        input_ids = torch.ones((beam_scorer.batch_size * beam_scorer.beam_size, 1), dtype=torch.long)

        # raw logits from the model for the next token. shape (B, S, V)
        # the softmax is order-preserving, so we can use simple values.
        next_scores = torch.tensor(
            [
                # batch item 1
                [[0.1, 0.2, 0.3, 0.4, 0.5], [-1.0, -1.0, -1.0, -1.0, -1.0]],
                # batch item 2
                [[0.9, 0.8, 0.7, 0.6, 0.5], [-1.0, -1.0, -1.0, -1.0, -1.0]],
            ],
            dtype=torch.float,
        )

        # act
        result = beam_scorer.process(input_ids, next_scores)

        # assert
        # check the outputs needed by the main generation loop
        assert "next_beam_scores" in result
        assert "next_beam_tokens" in result
        assert "next_beam_indices" in result

        # batch 1: top 2 tokens from beam 0 are 4 and 3
        # batch 2: top 2 tokens from beam 0 are 0 and 1
        # scores should be the log_softmax of the logits from beam 0.
        log_probs_b1 = torch.log_softmax(next_scores[0, 0], dim=-1)
        log_probs_b2 = torch.log_softmax(next_scores[1, 0], dim=-1)

        expected_scores = torch.tensor([[log_probs_b1[4], log_probs_b1[3]], [log_probs_b2[0], log_probs_b2[1]]])
        expected_tokens = torch.tensor([[4, 3], [0, 1]], dtype=torch.long)
        # for the first step, all new beams must come from the original beam 0
        expected_indices = torch.tensor([[0, 0], [0, 0]], dtype=torch.long)

        assert torch.allclose(result["next_beam_scores"], expected_scores)
        assert torch.equal(result["next_beam_tokens"], expected_tokens)
        assert torch.equal(result["next_beam_indices"], expected_indices)

    def test_process_selects_best_candidates_with_penalty(self, scorer_config: dict):
        """
        tests that the core ranking logic correctly selects the top candidates
        from a mix of parent beams, using the length penalty.
        """
        # arrange
        scorer = BeamSearchScorer(**scorer_config, length_penalty=0.5)
        # sequence length is 3. the next sequence will be length 4.
        # penalty divisor will be sqrt(4) = 2.0
        input_ids = torch.ones((4, 3), dtype=torch.long)

        # B=2, S=2
        scorer.beam_scores = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])

        # provide raw logits. using large values makes softmax predictable.
        # e.g., softmax([10, 1, 1]) -> approx [1, 0, 0]
        # so log_softmax([10, 1, 1]) -> approx [0, -9, -9]
        # this makes log_probs approx -(max_logit - logit)
        next_scores = torch.tensor(
            [
                # Batch 0
                [[10.0, 1.0, 1.0], [1.0, 10.5, 1.0]],  # log_probs ~ [-1,-9,-9], [-9,-0.5,-9]
                # Batch 1
                [[1.0, 1.0, 10.1], [10.2, 1.0, 1.0]],  # log_probs ~ [-9,-9,-0.1], [-0.2,-9,-9]
            ]
        )

        # act
        result = scorer.process(input_ids, next_scores)

        # assert
        # Manually calculate expected un-normalized scores.
        # Batch 0:
        # Cand 1 (beam 0, token 0): score=-1.0 + log_softmax(10)=~-1.0 + 0 = -1.0. norm = -1.0/2 = -0.5
        # Cand 2 (beam 1, token 1): score=-2.0 + log_softmax(10.5)=~-2.0 + 0 = -2.0. norm = -2.0/2 = -1.0
        # The test is slightly flawed because softmax makes the log_prob ~0 for the max logit.
        # Let's use the actual log_probs for calculation.
        log_probs = torch.log_softmax(next_scores, dim=-1)

        # Batch 0 Winners:
        # Cand (0,0): score = -1.0 + log_probs[0,0,0]. norm = score/2
        # Cand (1,1): score = -2.0 + log_probs[0,1,1]. norm = score/2
        # All other candidates will have much lower scores.
        expected_scores_b0 = torch.tensor([-1.0 + log_probs[0, 0, 0], -2.0 + log_probs[0, 1, 1]])
        expected_tokens_b0 = torch.tensor([0, 1])
        expected_indices_b0 = torch.tensor([0, 1])

        # Batch 1 Winners:
        # Cand (0,2): score = -3.0 + log_probs[1,0,2]. norm = score/2
        # Cand (1,0): score = -4.0 + log_probs[1,1,0]. norm = score/2
        expected_scores_b1 = torch.tensor([-3.0 + log_probs[1, 0, 2], -4.0 + log_probs[1, 1, 0]])
        expected_tokens_b1 = torch.tensor([2, 0])
        expected_indices_b1 = torch.tensor([0, 1])

        # We must sort expected values to match the output order
        sorted_b0 = torch.sort(expected_scores_b0, descending=True)
        sorted_b1 = torch.sort(expected_scores_b1, descending=True)

        assert torch.allclose(result["next_beam_scores"][0], sorted_b0.values)
        assert torch.equal(expected_tokens_b0[sorted_b0.indices], result["next_beam_tokens"][0])
        assert torch.equal(expected_indices_b0[sorted_b0.indices], result["next_beam_indices"][0])

        assert torch.allclose(result["next_beam_scores"][1], sorted_b1.values)
        assert torch.equal(expected_tokens_b1[sorted_b1.indices], result["next_beam_tokens"][1])
        assert torch.equal(expected_indices_b1[sorted_b1.indices], result["next_beam_indices"][1])

    def test_process_handles_finished_beams_correctly(self, beam_scorer: BeamSearchScorer):
        """
        tests that finished beams are correctly carried forward if their
        score is high enough, and that they don't generate new candidates.
        """
        # arrange
        B, S = beam_scorer.batch_size, beam_scorer.beam_size
        current_length = 5
        input_ids = torch.ones((B * S, current_length), dtype=torch.long)

        # batch 0: beam 1 is finished and has a high score. it should be kept.
        # batch 1: beam 0 is finished but has a low score. it should be replaced.
        beam_scorer.is_done = torch.tensor([[False, True], [True, False]])
        beam_scorer.beam_scores = torch.tensor([[-2.0, -1.0], [-10.0, -2.0]])

        # logits for new candidates.
        next_scores = torch.tensor(
            [
                # Batch 0: new candidates from beam 0 will have scores around -2.0 + 0 = -2.0
                # this is worse than the finished beam's score of -1.0
                [[10.0, 1.0, 1.0], [0.0, 0.0, 0.0]],  # second beam logits are ignored
                # Batch 1: new candidates from beam 1 will have scores around -2.0 + 0 = -2.0
                # this is better than the finished beam's score of -10.0
                [[0.0, 0.0, 0.0], [10.0, 1.0, 1.0]],  # first beam logits are ignored
            ],
            dtype=torch.float,
        )

        # act
        result = beam_scorer.process(input_ids, next_scores)
        log_probs = torch.log_softmax(next_scores, dim=-1)

        # assert
        # Batch 0:
        # The best new candidate has score -2.0 + log_probs[0,0,0] ~= -2.0
        # The finished beam has score -1.0.
        # The winners should be the finished beam and the best new candidate.
        expected_scores_b0 = torch.tensor([-1.0, -2.0 + log_probs[0, 0, 0]])
        expected_tokens_b0 = torch.tensor([beam_scorer.pad_token_id, 0])  # pad for finished
        expected_indices_b0 = torch.tensor([1, 0])  # parent indices

        # Batch 1:
        # The best two new candidates from beam 1 have score -2.0 + log_probs[1,1,0] ~= -2.0
        # and -2.0 + log_probs[1,1,1] ~= -2.0 - 9.0 = -11.0.
        # The finished beam has score -10.0.
        # The winners should be the best new candidate and the finished beam.
        expected_scores_b1 = torch.tensor([-2.0 + log_probs[1, 1, 0], -10.0])
        expected_tokens_b1 = torch.tensor([0, beam_scorer.pad_token_id])
        expected_indices_b1 = torch.tensor([1, 0])

        # sort expected to match output order
        sorted_b0 = torch.sort(expected_scores_b0, descending=True)
        sorted_b1 = torch.sort(expected_scores_b1, descending=True)

        assert torch.allclose(result["next_beam_scores"][0], sorted_b0.values)
        assert torch.equal(expected_tokens_b0[sorted_b0.indices], result["next_beam_tokens"][0])
        assert torch.equal(expected_indices_b0[sorted_b0.indices], result["next_beam_indices"][0])

        assert torch.allclose(result["next_beam_scores"][1], sorted_b1.values)
        assert torch.equal(expected_tokens_b1[sorted_b1.indices], result["next_beam_tokens"][1])
        assert torch.equal(expected_indices_b1[sorted_b1.indices], result["next_beam_indices"][1])

    def test_finalize(self, beam_scorer: BeamSearchScorer):
        """
        tests that finalize sorts beams by score and only trims padding.
        """
        _, S = beam_scorer.batch_size, beam_scorer.beam_size
        eos, pad = beam_scorer.eos_token_id, beam_scorer.pad_token_id
        sos = 99

        final_scores = torch.tensor([[-0.5, -0.2], [-0.3, -0.6]])
        final_sequences = torch.tensor(
            [
                [[sos, 3, 4, eos, pad, pad], [sos, 5, eos, pad, pad, pad]],
                [[sos, 6, 7, 8, 9, eos], [sos, 2, 3, eos, pad, pad]],
            ],
            dtype=torch.long,
        )

        output_seqs, output_scores = beam_scorer.finalize(final_sequences, final_scores)

        expected_scores_b0 = torch.tensor([-0.2, -0.5])
        expected_scores_b1 = torch.tensor([-0.3, -0.6])
        assert torch.allclose(output_scores[0], expected_scores_b0)
        assert torch.allclose(output_scores[1], expected_scores_b1)

        # The best sequence for b0 is [99, 5, 2, 0, 0, 0]. Truncates to [99, 5, 2]
        # The second best for b0 is [99, 3, 4, 2, 0, 0]. Truncates to [99, 3, 4, 2]
        expected_seqs_b0 = [[99, 5, 2], [99, 3, 4, 2]]
        # The best for b1 is [99, 6, 7, 8, 9, 2]. Truncates to [99, 6, 7, 8, 9, 2] (no pads)
        # The second best is [99, 2, 3, 2, 0, 0]. Truncates to [99, 2].
        expected_seqs_b1 = [[99, 6, 7, 8, 9, 2], [99, 2]]

        # check content and length
        assert len(output_seqs[0]) == S and len(output_seqs[1]) == S
        assert output_seqs[0][0].tolist() == expected_seqs_b0[0]
        assert output_seqs[0][1].tolist() == expected_seqs_b0[1]
        assert output_seqs[1][0].tolist() == expected_seqs_b1[0]
        assert output_seqs[1][1].tolist() == expected_seqs_b1[1]
