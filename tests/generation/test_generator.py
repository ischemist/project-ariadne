import pytest
import torch

from directmultistep.generation.generator import Generator

type Tensor = torch.Tensor


@pytest.mark.contract
class TestGenerator:
    def test_greedy_search_generation(self, generator: Generator):
        """
        tests the simplest case (beam_size=1) to verify the main loop,
        cache handling, and stopping criteria are working correctly.
        """
        # arrange
        prompt_ids = torch.tensor([[10, 11]], dtype=torch.long)  # B=1, P=2
        max_new_tokens = 3

        # act
        outputs, scores = generator.generate(
            input_ids=prompt_ids,
            beam_size=1,
            max_new_tokens=max_new_tokens,
            eos_token_id=99,
            pad_token_id=0,
            length_penalty=0.0,
        )

        # assert
        # dummy model generates tokens 5, 7, 8 because cache_len is 0, then 2, then 3
        expected_sequence = torch.tensor([[10, 11, 5, 7, 8]], dtype=torch.long)

        assert len(outputs) == 1
        assert len(outputs[0]) == 1
        assert torch.equal(outputs[0][0], expected_sequence[0])
        assert scores.shape == (1, 1)

    def test_beam_search_causes_beam_swap(self, generator: Generator):
        """
        tests that the generator correctly reorders state (especially the
        kv cache) when a lower-ranked beam produces a higher-scoring sequence.
        """

        # arrange
        # we create a scenario where the initial top beam has a slight advantage,
        # but its child is less probable than the child of the initial second beam,
        # causing a "beam swap".
        def biased_forward(input_ids, past_key_values=None, **kwargs):
            B, L = input_ids.shape
            device = input_ids.device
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
                is_from_5 = (input_ids[:, -1] == 5).view(-1)
                is_from_8 = (input_ids[:, -1] == 8).view(-1)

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
            return logits, [(dummy_cache, dummy_cache), (dummy_cache, dummy_cache)]

        generator.model.forward = biased_forward
        prompt_ids = torch.tensor([[10, 11]], dtype=torch.long)

        # act
        outputs, scores = generator.generate(
            input_ids=prompt_ids,
            beam_size=2,
            max_new_tokens=2,
            eos_token_id=99,
            pad_token_id=0,
            length_penalty=0.0,  # Disable penalty to isolate the score logic
        )

        # assert
        # The winning sequence should be [10, 11, 8, 9]
        # The other sequence should be   [10, 11, 5, 6]
        expected_top_sequence = torch.tensor([10, 11, 8, 9], dtype=torch.long)
        expected_second_sequence = torch.tensor([10, 11, 5, 6], dtype=torch.long)

        assert torch.equal(outputs[0][0], expected_top_sequence)
        assert torch.equal(outputs[0][1], expected_second_sequence)
