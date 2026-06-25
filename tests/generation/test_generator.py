import pytest
import torch

from icariadne.generation.generator import Generator

type Tensor = torch.Tensor


@pytest.mark.contract
class TestGenerator:
    def test_greedy_search_generation(self, generator: Generator):
        """
        tests the simplest case (beam_size=1) to verify the main loop,
        cache handling, and stopping criteria are working correctly.
        """
        # arrange
        prompt_ids_BL = torch.tensor([[10, 11]], dtype=torch.long)  # B=1, L=2
        max_new_tokens = 3

        # act
        outputs_BsL, scores_Bs = generator.generate(
            input_ids_BL=prompt_ids_BL,
            beam_size=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=99,
            pad_token_id=0,
            length_penalty=0.0,
        )

        # assert
        # dummy model generates tokens 5, 7, 8 because cache_len is 0, then 2, then 3
        expected_sequence_BL = torch.tensor([[10, 11, 5, 7, 8]], dtype=torch.long)

        assert len(outputs_BsL) == 1
        assert len(outputs_BsL[0]) == 1
        assert torch.equal(outputs_BsL[0][0], expected_sequence_BL[0])
        assert scores_Bs.shape == (1, 1)

    def test_beam_search_causes_beam_swap(self, generator: Generator):
        """
        tests that the generator correctly reorders state (especially the
        kv cache) when a lower-ranked beam produces a higher-scoring sequence.
        """

        # arrange
        # we create a scenario where the initial top beam has a slight advantage,
        # but its child is less probable than the child of the initial second beam,
        # causing a "beam swap".
        def biased_forward(input_ids_BL, past_key_values=None, **kwargs):
            B, L = input_ids_BL.shape
            device = input_ids_BL.device
            cache_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0

            logits = torch.full((B, L, 20), 0.0, device=device)  # Use 0.0 as base
            prompt_len = 2

            # State 1: After the prompt. Create a small score difference.
            if L > 1 and cache_len == 0:
                # log_softmax([1.1, 1.0]) -> [-0.64, -0.74] approx.
                # This gives beam 0 (token 5) a tiny advantage.
                logits[:, -1, 5] = 1.1
                logits[:, -1, 8] = 1.0

            # State 2: Generating the second token. Overcome the deficit.
            elif L == 1 and cache_len == prompt_len:
                is_from_5 = (input_ids_BL[:, -1] == 5).view(-1)
                is_from_8 = (input_ids_BL[:, -1] == 8).view(-1)

                # Child of the initial winner gets a lower logit.
                # log_softmax([1.0, ...]) -> increment of -0.5 approx
                # Total score for path 5->6: -0.64 + (-0.5) = -1.14
                logits[is_from_5, -1, 6] = 1.0

                # Child of the initial loser gets a higher logit.
                # log_softmax([2.0, ...]) -> increment of -0.1 approx
                # Total score for path 8->9: -0.74 + (-0.1) = -0.84. THIS WINS.
                logits[is_from_8, -1, 9] = 2.0

            new_cache_len = cache_len + L
            dummy_cache = torch.ones((B, 2, new_cache_len, 4), device=device)
            return logits, [(dummy_cache, dummy_cache), (dummy_cache, dummy_cache)], [], None

        generator.model.forward = biased_forward
        prompt_ids_BL = torch.tensor([[10, 11]], dtype=torch.long)

        # act
        outputs_BsL, scores_Bs = generator.generate(
            input_ids_BL=prompt_ids_BL,
            beam_size=2,
            max_new_tokens=2,
            eos_token_id=99,
            pad_token_id=0,
            length_penalty=0.0,  # Disable penalty to isolate the score logic
        )

        # assert
        # The winning sequence should be [10, 11, 8, 9]
        # The other sequence should be   [10, 11, 5, 6]
        expected_top_sequence_1L = torch.tensor([10, 11, 8, 9], dtype=torch.long)
        expected_second_sequence_1L = torch.tensor([10, 11, 5, 6], dtype=torch.long)

        assert torch.equal(outputs_BsL[0][0], expected_top_sequence_1L)
        assert torch.equal(outputs_BsL[0][1], expected_second_sequence_1L)

    def test_generator_handles_asynchronous_batch_completion(self, generator: Generator):
        """
        tests that the generator correctly handles a batch where one item
        finishes generating long before another, ensuring no extra computation
        is done on the finished item.
        """
        # arrange
        B = 2
        eos_token_id = 2
        pad_token_id = 0
        max_new_tokens = 4

        # customize the dummy model to finish batch item 0 immediately
        def async_forward(input_ids_BL, past_key_values=None, **kwargs):
            batch_size, seq_len = input_ids_BL.shape
            device = input_ids_BL.device
            cache_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0

            logits = torch.full((batch_size, seq_len, 20), -1e9, device=device)

            # for each item in the batch, determine its next token
            for i in range(batch_size):
                if i == 0:
                    # batch item 0 always gets the EOS token
                    next_token = eos_token_id
                else:
                    # batch item 1 gets the predictable sequence
                    next_token = cache_len + 5

                logits[i, -1, next_token] = 10.0

            new_cache_len = cache_len + seq_len
            dummy_cache = torch.ones((batch_size, 2, new_cache_len, 4), device=device)
            return logits, [(dummy_cache, dummy_cache)], [], None

        generator.model.forward = async_forward
        prompt_ids_BL = torch.tensor([[10], [20]], dtype=torch.long)  # B=2, L=1

        # act
        outputs_BsL, scores_Bs = generator.generate(
            input_ids_BL=prompt_ids_BL,
            beam_size=1,  # greedy search simplifies the assertion
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            length_penalty=0.0,
        )

        # assert
        # batch item 0 should stop immediately after emitting EOS
        expected_seq_0 = torch.tensor([10, eos_token_id], dtype=torch.long)

        # batch item 1 should generate until max_new_tokens
        # prompt_len=1. cache_len starts at 0.
        # token 1: cache_len=0 -> next=5
        # token 2: cache_len=1 -> next=6
        # token 3: cache_len=2 -> next=7
        # token 4: cache_len=3 -> next=8
        expected_seq_1 = torch.tensor([20, 5, 6, 7, 8], dtype=torch.long)

        assert len(outputs_BsL) == B
        assert len(outputs_BsL[0]) == 1 and len(outputs_BsL[1]) == 1

        assert torch.equal(outputs_BsL[0][0], expected_seq_0)
        assert torch.equal(outputs_BsL[1][0], expected_seq_1)

    def test_dynamic_beam_pruning_reduces_final_beam_count(self, generator: Generator):
        prompt_ids_BL = torch.tensor([[10, 11]], dtype=torch.long)

        outputs_BsL, scores_Bs = generator.generate(
            input_ids_BL=prompt_ids_BL,
            beam_size=4,
            max_new_tokens=3,
            eos_token_id=99,
            pad_token_id=0,
            length_penalty=0.0,
            prune_after_tokens=1,
            continuation_beam_size=2,
            profile=True,
        )

        assert len(outputs_BsL) == 1
        assert len(outputs_BsL[0]) == 2
        assert scores_Bs.shape == (1, 2)
        assert generator.last_profile is not None
        assert generator.last_profile.initial_beam_size == 4
        assert generator.last_profile.final_beam_size == 2
        assert generator.last_profile.pruned_at_generated_tokens == 1

    def test_dynamic_beam_requires_cutoff_when_continuation_beam_is_set(self, generator: Generator):
        prompt_ids_BL = torch.tensor([[10, 11]], dtype=torch.long)

        with pytest.raises(ValueError, match="prune_after_tokens is required"):
            generator.generate(
                input_ids_BL=prompt_ids_BL,
                beam_size=4,
                max_new_tokens=3,
                eos_token_id=99,
                pad_token_id=0,
                continuation_beam_size=2,
            )
