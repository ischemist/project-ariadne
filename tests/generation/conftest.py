import pytest

from directmultistep.generation.beam_search import BeamSearchScorer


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
