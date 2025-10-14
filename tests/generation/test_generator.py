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
        prompt_len = prompt_ids.shape[1]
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
        # dummy model generates tokens 5, 6, 7 in sequence
        expected_sequence = torch.tensor([[10, 11, 5, 6, 7]], dtype=torch.long)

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
        # make the model's logits cause a beam swap
        # step 1: token 5 (for beam 0) > token 8 (for beam 1)
        # step 2: token 6 (child of beam 0) < token 9 (child of beam 1)
        # this will force the generator to reorder the cache from beam 1 into the beam 0 slot
        def biased_forward(input_ids, past_key_values=None, **kwargs):
            B, L = input_ids.shape
            cache_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0

            logits = torch.full((B, L, 20), -1e9, device=generator.device)
            if cache_len == 2: # after prompt
                logits[:, -1, 5] = 20.0 # beam 0 gets token 5
                logits[:, -1, 8] = 10.0 # beam 1 gets token 8
            elif cache_len == 3: # next step
                # find which input corresponds to which original token
                is_from_5 = (input_ids[:, -1] == 5).view(-1)
                is_from_8 = (input_ids[:, -1] == 8).view(-1)
                logits[is_from_5, -1, 6] = 10.0 # child of 5 gets token 6, score 20+10=30
                logits[is_from_8, -1, 9] = 21.0 # child of 8 gets token 9, score 10+21=31 (wins)

            dummy_cache = torch.ones((B, 2, cache_len + L, 4), device=generator.device)
            return logits, [(dummy_cache, dummy_cache)]

        generator.model.forward = biased_forward
        prompt_ids = torch.tensor([[10, 11]], dtype=torch.long)

        # act
        outputs, scores = generator.generate(
            input_ids=prompt_ids,
            beam_size=2,
            max_new_tokens=2,
            eos_token_id=99, pad_token_id=0
        )

        # assert
        # The winning sequence should be [10, 11, 8, 9]
        # The other sequence should be   [10, 11, 5, 6]
        expected_top_sequence = torch.tensor([10, 11, 8, 9], dtype=torch.long)
        expected_second_sequence = torch.tensor([10, 11, 5, 6], dtype=torch.long)

        assert torch.equal(outputs[0][0], expected_top_sequence)
        assert torch.equal(outputs[0][1], expected_second_sequence)
