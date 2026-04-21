import pytest
import torch
import torch.nn as nn

from directmultistep.generation.beam_search import BeamSearchScorer
from directmultistep.generation.generator import Generator

type Tensor = torch.Tensor


@pytest.fixture
def scorer_config() -> dict:
    """provides a standard configuration for a BeamSearchScorer."""
    return {
        "batch_size": 2,
        "beam_size": 2,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "device": "cpu",
    }


@pytest.fixture
def beam_scorer(scorer_config: dict) -> BeamSearchScorer:
    """provides a BeamSearchScorer instance initialized for a batch size of 2 and beam size of 2."""
    return BeamSearchScorer(**scorer_config)


class DummyModel(nn.Module):
    """
    a dummy model that predictably returns increasing token ids and mimics
    kv cache behavior for testing the generator's orchestration logic.
    """

    def __init__(self, vocab_size: int = 20):
        super().__init__()
        self.vocab_size = vocab_size
        self.use_prefix_lm = True
        # a dummy parameter to make .to(device) work
        self.parameter = nn.Parameter(torch.empty(0))

    @property
    def device(self) -> torch.device:
        return self.parameter.device

    def forward(
        self,
        input_ids_BL: Tensor,
        past_key_values: list[tuple[Tensor, Tensor]] | None = None,
        use_cache: bool = True,
        # attention_mask is needed for the first call
        padding_mask_BL: Tensor | None = None,  # unused but part of signature
        prompt_lengths_B: Tensor | None = None,  # unused but part of signature
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]] | None, list[Tensor], None]:
        B, L = input_ids_BL.shape
        # get the number of tokens already in the cache
        cache_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0

        # create predictable logits
        # the next token id will be `cache_len + 5`
        next_token_id = cache_len + 5
        logits = torch.full((B, L, self.vocab_size), -1e9, device=self.device)
        # make the predictable token have a high logit
        logits[:, -1, next_token_id] = 10.0

        # create a dummy cache that only cares about shape
        new_cache_len = cache_len + L
        # shape: (B, num_heads, seq_len, head_dim) - dummy values are fine
        dummy_cache_tensor = torch.ones((B, 2, new_cache_len, 4), device=self.device)
        # 2 layers of cache
        updated_cache = [(dummy_cache_tensor, dummy_cache_tensor), (dummy_cache_tensor, dummy_cache_tensor)]
        return logits, updated_cache, [], None


@pytest.fixture
def dummy_model() -> DummyModel:
    return DummyModel()


@pytest.fixture
def generator(dummy_model: DummyModel) -> Generator:
    return Generator(dummy_model)
