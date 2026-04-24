"""
tests for directmultistep.evaluation.utils module.

tests utility functions for evaluation: format_token_count and create_balanced_batches.
"""

import pytest

from directmultistep.data.prompt import SynthesisSpec
from directmultistep.evaluation.spec_generator import SpecWithMeta
from directmultistep.evaluation.utils import create_balanced_batches, format_token_count


def _meta(smiles: str, route_depth: int | None = None, tid: str = "t") -> SpecWithMeta:
    """helper: build a SpecWithMeta with the given route_depth hint."""
    return (SynthesisSpec.from_str(query=smiles), tid, route_depth)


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
def test_create_balanced_batches_groups_by_hint():
    """items with the same route_depth hint should be grouped together."""
    # 1. arrange
    items = [
        _meta("CCO", route_depth=1),
        _meta("CCCO", route_depth=1),
        _meta("CCCCO", route_depth=2),
        _meta("CCCCCO", route_depth=2),
        _meta("CCCCCCO", route_depth=3),
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    # 3 batches: 2 items with hint=1, 2 with hint=2, 1 with hint=3
    assert len(batches) == 3
    assert len(batches[0]) == 2
    assert all(item[2] == 1 for item in batches[0])
    assert len(batches[1]) == 2
    assert all(item[2] == 2 for item in batches[1])
    assert len(batches[2]) == 1
    assert all(item[2] == 3 for item in batches[2])


@pytest.mark.unit
def test_create_balanced_batches_groups_by_smiles_complexity_when_no_hint():
    """items without a hint should be grouped by SMILES length as proxy for complexity."""
    # 1. arrange
    items = [
        _meta("CC"),  # length 2
        _meta("CO"),  # length 2
        _meta("CCCCCC"),  # length 6
        _meta("CCCCCO"),  # length 6
        _meta("CCCCCCCCCC"),  # length 10
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    assert len(batches) == 3
    for batch in batches:
        smiles_lengths = [len(item[0].query) for item in batch]
        assert len(set(smiles_lengths)) == 1  # all specs in a batch share the same SMILES length


@pytest.mark.unit
def test_create_balanced_batches_hint_takes_priority_over_spec_route_depth():
    """the hint (index 2) drives grouping, not spec.route_depth — even if they differ."""
    # 1. arrange
    # spec has route_depth=None (T mode), but hint knows the actual depth
    spec_a = SynthesisSpec.from_str(query="CCO")
    spec_b = SynthesisSpec.from_str(query="CCCO")
    spec_c = SynthesisSpec.from_str(query="CCCCO")
    items: list[SpecWithMeta] = [
        (spec_a, "a", 2),
        (spec_b, "b", 2),
        (spec_c, "c", 5),
    ]
    batch_size = 3

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    assert len(batches) == 2
    assert len(batches[0]) == 2  # hint=2 group
    assert len(batches[1]) == 1  # hint=5 group
    assert all(item[2] == 2 for item in batches[0])


@pytest.mark.unit
def test_create_balanced_batches_handles_mixed_hint_and_none():
    """items with and without a hint should be separated into different groups."""
    # 1. arrange
    items = [
        _meta("CC", route_depth=1),
        _meta("CCO"),  # no hint
        _meta("CCCO", route_depth=1),
        _meta("CCCCO"),  # no hint
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    for batch in batches:
        hints = [item[2] for item in batch]
        assert all(h is not None for h in hints) or all(h is None for h in hints)


@pytest.mark.unit
def test_create_balanced_batches_respects_batch_size():
    """no batch should exceed the specified batch_size."""
    # 1. arrange
    items = [_meta("C" * i, route_depth=1) for i in range(1, 20)]
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    for batch in batches:
        assert len(batch) <= batch_size


@pytest.mark.unit
def test_create_balanced_batches_empty_list():
    """empty input should return empty list."""
    # 1. arrange
    items: list[SpecWithMeta] = []
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    assert batches == []


@pytest.mark.unit
def test_create_balanced_batches_single_spec():
    """single item should return single batch with one element."""
    # 1. arrange
    items = [_meta("CCO", route_depth=1)]
    batch_size = 4

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    assert len(batches) == 1
    assert len(batches[0]) == 1
    assert batches[0][0] == items[0]


@pytest.mark.unit
def test_create_balanced_batches_batch_size_one():
    """batch_size=1 should create individual batches for each item."""
    # 1. arrange
    items = [
        _meta("CCO", route_depth=1),
        _meta("CCCO", route_depth=1),
        _meta("CCCCO", route_depth=1),
    ]
    batch_size = 1

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    assert len(batches) == 3
    assert all(len(batch) == 1 for batch in batches)


@pytest.mark.unit
def test_create_balanced_batches_preserves_all_items():
    """all input items should appear exactly once in output batches."""
    # 1. arrange
    items = [
        _meta("CCO", route_depth=1, tid="a"),
        _meta("CCCO", route_depth=2, tid="b"),
        _meta("CCCCO", tid="c"),
        _meta("CCCCCO", route_depth=1, tid="d"),
        _meta("CCCCCCO", tid="e"),
    ]
    batch_size = 2

    # 2. act
    batches = create_balanced_batches(items, batch_size)

    # 3. assert
    flattened = [item for batch in batches for item in batch]
    assert len(flattened) == len(items)
    assert set(item[1] for item in flattened) == {"a", "b", "c", "d", "e"}


@pytest.mark.unit
def test_create_balanced_batches_invalid_batch_size():
    """batch_size <= 0 should raise ValueError."""
    # 1. arrange
    items = [_meta("CCO")]

    # 2 & 3. act & assert
    with pytest.raises(ValueError, match="batch_size must be positive"):
        create_balanced_batches(items, batch_size=0)

    with pytest.raises(ValueError, match="batch_size must be positive"):
        create_balanced_batches(items, batch_size=-1)
