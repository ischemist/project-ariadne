"""
tests for directmultistep.evaluation.utils module.

tests utility functions for evaluation: format_token_count and create_balanced_batches.
"""

import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.evaluation.utils import create_balanced_batches, format_token_count

# --- format_token_count tests ---


@pytest.mark.unit
def test_format_token_count_small_numbers():
    # 1. arrange & 2. act & 3. assert
    assert format_token_count(0) == "0"
    assert format_token_count(1) == "1"
    assert format_token_count(100) == "100"
    assert format_token_count(999) == "999"


@pytest.mark.unit
def test_format_token_count_thousands():
    # 1. arrange & 2. act & 3. assert
    assert format_token_count(1_000) == "1K"
    assert format_token_count(1_500) == "2K"  # rounds
    assert format_token_count(10_000) == "10K"
    assert format_token_count(999_999) == "1000K"


@pytest.mark.unit
def test_format_token_count_millions():
    # 1. arrange & 2. act & 3. assert
    assert format_token_count(1_000_000) == "1.0M"
    assert format_token_count(1_500_000) == "1.5M"
    assert format_token_count(10_000_000) == "10.0M"
    assert format_token_count(999_999_999) == "1000.0M"


@pytest.mark.unit
def test_format_token_count_billions():
    # 1. arrange & 2. act & 3. assert
    assert format_token_count(1_000_000_000) == "1.0B"
    assert format_token_count(1_500_000_000) == "1.5B"
    assert format_token_count(19_900_000_000) == "19.9B"
    assert format_token_count(999_999_999_999) == "1000.0B"


@pytest.mark.unit
def test_format_token_count_trillions():
    # 1. arrange & 2. act & 3. assert
    assert format_token_count(1_000_000_000_000) == "1.0T"
    assert format_token_count(2_500_000_000_000) == "2.5T"


# --- create_balanced_batches tests ---


@pytest.mark.unit
def test_create_balanced_batches_groups_by_length():
    """specs with same route_length should be grouped together."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CCO", route_length=1),
        SynthesisSpec.from_str("CCCO", route_length=1),
        SynthesisSpec.from_str("CCCCO", route_length=2),
        SynthesisSpec.from_str("CCCCCO", route_length=2),
        SynthesisSpec.from_str("CCCCCCO", route_length=3),
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # we should get 3 batches: 2 specs with length=1, 2 with length=2, 1 with length=3
    assert len(batches) == 3

    # first batch: both specs should have route_length=1
    assert len(batches[0]) == 2
    assert all(s.route_length == 1 for s in batches[0])

    # second batch: both specs should have route_length=2
    assert len(batches[1]) == 2
    assert all(s.route_length == 2 for s in batches[1])

    # third batch: single spec with route_length=3
    assert len(batches[2]) == 1
    assert all(s.route_length == 3 for s in batches[2])


@pytest.mark.unit
def test_create_balanced_batches_groups_by_smiles_complexity_when_no_length():
    """specs without route_length should be grouped by SMILES length as proxy for complexity."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CC"),  # length 2
        SynthesisSpec.from_str("CO"),  # length 2
        SynthesisSpec.from_str("CCCCCC"),  # length 6
        SynthesisSpec.from_str("CCCCCO"),  # length 6
        SynthesisSpec.from_str("CCCCCCCCCC"),  # length 10
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # we should get 3 batches grouped by similar SMILES length
    assert len(batches) == 3

    # check that each batch has specs with similar complexity
    for batch in batches:
        lengths = [len(s.target) for s in batch]
        # all specs in a batch should have same length (or very close)
        assert len(set(lengths)) == 1  # all specs in a batch should have the same length


@pytest.mark.unit
def test_create_balanced_batches_handles_mixed_length_specified_and_none():
    """specs with and without route_length should be separated into different groups."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CC", route_length=1),
        SynthesisSpec.from_str("CCO"),  # no length
        SynthesisSpec.from_str("CCCO", route_length=1),
        SynthesisSpec.from_str("CCCCO"),  # no length
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # specs with route_length should never be batched with specs without route_length
    for batch in batches:
        has_length = [s.route_length is not None for s in batch]
        # all specs in a batch should either all have length or all not have length
        assert all(has_length) or not any(has_length)


@pytest.mark.unit
def test_create_balanced_batches_respects_batch_size():
    """no batch should exceed the specified batch_size."""
    # 1. arrange
    specs = [SynthesisSpec.from_str("C" * i, route_length=1) for i in range(1, 20)]
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    for batch in batches:
        assert len(batch) <= batch_size


@pytest.mark.unit
def test_create_balanced_batches_empty_list():
    """empty input should return empty list."""
    # 1. arrange
    specs: list[SynthesisSpec] = []
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    assert batches == []


@pytest.mark.unit
def test_create_balanced_batches_single_spec():
    """single spec should return single batch with one element."""
    # 1. arrange
    specs = [SynthesisSpec.from_str("CCO", route_length=1)]
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    assert len(batches) == 1
    assert len(batches[0]) == 1
    assert batches[0][0] == specs[0]


@pytest.mark.unit
def test_create_balanced_batches_batch_size_one():
    """batch_size=1 should create individual batches for each spec."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CCO", route_length=1),
        SynthesisSpec.from_str("CCCO", route_length=1),
        SynthesisSpec.from_str("CCCCO", route_length=1),
    ]
    batch_size = 1

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    assert len(batches) == 3
    assert all(len(batch) == 1 for batch in batches)


@pytest.mark.unit
def test_create_balanced_batches_preserves_all_specs():
    """all input specs should appear exactly once in output batches."""
    # 1. arrange
    specs = [
        SynthesisSpec.from_str("CCO", route_length=1),
        SynthesisSpec.from_str("CCCO", route_length=2),
        SynthesisSpec.from_str("CCCCO"),
        SynthesisSpec.from_str("CCCCCO", route_length=1),
        SynthesisSpec.from_str("CCCCCCO"),
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(specs, batch_size)

    # 3. assert
    # flatten all batches and check we have same specs
    flattened = [spec for batch in batches for spec in batch]
    assert len(flattened) == len(specs)
    assert set(flattened) == set(specs)


@pytest.mark.unit
def test_create_balanced_batches_invalid_batch_size():
    """batch_size <= 0 should raise ValueError."""
    # 1. arrange
    specs = [SynthesisSpec.from_str("CCO")]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="batch_size must be positive"):
        create_balanced_batches(specs, batch_size=0)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        create_balanced_batches(specs, batch_size=-1)
