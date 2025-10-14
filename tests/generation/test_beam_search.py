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

    def test_process_selects_best_candidates_with_penalty(self, scorer_config: dict):
        """
        tests that the core ranking logic correctly selects the top candidates
        from a mix of parent beams, using the true sequence lengths for penalty.
        """
        # arrange
        scorer_config["length_penalty"] = 0.5
        scorer = BeamSearchScorer(**scorer_config)

        # input_ids shape doesn't matter for the logic, just for scorer to know it's not the first step
        input_ids = torch.ones((4, 3), dtype=torch.long)

        # True lengths of the sequences in the beam BEFORE this step
        sequence_lengths = torch.tensor([[3, 3], [3, 3]], dtype=torch.long)
        # New candidates will have length 4, so penalty divisor is sqrt(4) = 2.0

        scorer.beam_scores = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]])
        next_scores = torch.tensor(
            [
                [[10.0, 1.0, 1.0], [1.0, 10.5, 1.0]],
                [[1.0, 1.0, 10.1], [10.2, 1.0, 1.0]],
            ]
        )

        # act
        result = scorer.process(input_ids, next_scores, sequence_lengths)
        log_probs = torch.log_softmax(next_scores, dim=-1)

        # assert
        expected_scores_b0 = torch.tensor([-1.0 + log_probs[0, 0, 0], -2.0 + log_probs[0, 1, 1]])
        expected_tokens_b0 = torch.tensor([0, 1], dtype=torch.long)
        expected_indices_b0 = torch.tensor([0, 1], dtype=torch.long)

        expected_scores_b1 = torch.tensor([-3.0 + log_probs[1, 0, 2], -4.0 + log_probs[1, 1, 0]])
        expected_tokens_b1 = torch.tensor([2, 0], dtype=torch.long)
        expected_indices_b1 = torch.tensor([0, 1], dtype=torch.long)

        sorted_b0 = torch.sort(expected_scores_b0 / (4**0.5), descending=True)
        sorted_b1 = torch.sort(expected_scores_b1 / (4**0.5), descending=True)

        assert torch.allclose(result["next_beam_scores"][0], expected_scores_b0[sorted_b0.indices])
        assert torch.equal(result["next_beam_tokens"][0], expected_tokens_b0[sorted_b0.indices])
        assert torch.equal(result["next_beam_indices"][0], expected_indices_b0[sorted_b0.indices])

        assert torch.allclose(result["next_beam_scores"][1], expected_scores_b1[sorted_b1.indices])
        assert torch.equal(result["next_beam_tokens"][1], expected_tokens_b1[sorted_b1.indices])
        assert torch.equal(result["next_beam_indices"][1], expected_indices_b1[sorted_b1.indices])

    def test_process_handles_finished_beams_with_correct_lengths(self, beam_scorer: BeamSearchScorer):
        """
        tests that finished beams are carried forward using their frozen length for
        the penalty calculation, while new candidates use the incremented length.
        """
        # arrange
        B, S = beam_scorer.batch_size, beam_scorer.beam_size
        input_ids = torch.ones((B * S, 5), dtype=torch.long)
        beam_scorer.length_penalty = 0.5

        # batch 0, beam 1 finished at length 4. batch 1, beam 0 finished at length 3.
        sequence_lengths = torch.tensor([[5, 4], [3, 5]], dtype=torch.long)

        beam_scorer.is_done = torch.tensor([[False, True], [True, False]])
        beam_scorer.beam_scores = torch.tensor([[-2.0, -1.0], [-10.0, -2.0]])

        next_scores = torch.tensor(
            [
                [[10.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [10.0, 1.0, 1.0]],
            ],
            dtype=torch.float,
        )

        # act
        result = beam_scorer.process(input_ids, next_scores, sequence_lengths)
        log_probs = torch.log_softmax(next_scores, dim=-1)

        # assert
        # Batch 0:
        # Finished beam (len 4): norm_score = -1.0 / sqrt(4) = -0.5
        # New cand (len 6): score ~ -2.0. norm_score = -2.0 / sqrt(6) ~ -0.81
        # Winner: The finished beam. Second winner: best new candidate.
        expected_scores_b0 = torch.tensor([-1.0, -2.0 + log_probs[0, 0, 0]])
        expected_tokens_b0 = torch.tensor([beam_scorer.pad_token_id, 0], dtype=torch.long)
        expected_indices_b0 = torch.tensor([1, 0], dtype=torch.long)
        norm_scores_b0 = torch.tensor([-1.0 / (4**0.5), (-2.0 + log_probs[0, 0, 0]) / (6**0.5)])
        sorted_b0 = torch.sort(norm_scores_b0, descending=True)

        assert torch.allclose(result["next_beam_scores"][0], expected_scores_b0[sorted_b0.indices])
        assert torch.equal(result["next_beam_tokens"][0], expected_tokens_b0[sorted_b0.indices])
        assert torch.equal(result["next_beam_indices"][0], expected_indices_b0[sorted_b0.indices])

    def test_finalize(self, beam_scorer: BeamSearchScorer):
        """
        tests that finalize sorts beams by score and correctly truncates at EOS.
        """
        _, S = beam_scorer.batch_size, beam_scorer.beam_size
        eos, pad = beam_scorer.eos_token_id, beam_scorer.pad_token_id
        sos = 99

        final_scores = torch.tensor([[-0.5, -0.2], [-0.3, -0.6]])
        final_sequences = torch.tensor(
            [
                [[sos, 3, 4, eos, pad, pad], [sos, 5, eos, pad, pad, pad]],
                [[sos, 6, 7, 8, 9, eos], [sos, 8, eos, pad, pad, pad]],
            ],
            dtype=torch.long,
        )

        output_seqs, output_scores = beam_scorer.finalize(final_sequences, final_scores)

        expected_scores_b0 = torch.tensor([-0.2, -0.5])
        expected_scores_b1 = torch.tensor([-0.3, -0.6])
        assert torch.allclose(output_scores[0], expected_scores_b0)
        assert torch.allclose(output_scores[1], expected_scores_b1)

        expected_seqs_b0 = [[sos, 5, eos], [sos, 3, 4, eos]]
        expected_seqs_b1 = [[sos, 6, 7, 8, 9, eos], [sos, 8, eos]]

        assert len(output_seqs[0]) == S and len(output_seqs[1]) == S
        assert output_seqs[0][0].tolist() == expected_seqs_b0[0]
        assert output_seqs[0][1].tolist() == expected_seqs_b0[1]
        assert output_seqs[1][0].tolist() == expected_seqs_b1[0]
        assert output_seqs[1][1].tolist() == expected_seqs_b1[1]
