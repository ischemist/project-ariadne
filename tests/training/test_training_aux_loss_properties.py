import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from icariadne.training.engine import build_direct_spec_field_labels, build_route_prefix_ce_labels
from icariadne.training.preference import grouped_minimum_risk_loss, masked_sequence_log_probs


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(
    values=st.lists(
        st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False, width=32),
        min_size=1,
        max_size=32,
    ),
    mask=st.lists(st.booleans(), min_size=1, max_size=32),
)
def test_masked_sequence_log_probs_matches_python_sum(values: list[float], mask: list[bool]) -> None:
    n = min(len(values), len(mask))
    values = values[:n]
    mask = mask[:n]

    result = masked_sequence_log_probs(
        torch.tensor([values], dtype=torch.float),
        torch.tensor([mask], dtype=torch.bool),
    )

    expected = sum(value for value, keep in zip(values, mask, strict=True) if keep)
    assert result.item() == pytest.approx(expected)


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(
    log_probs=st.lists(
        st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False, width=32),
        min_size=1,
        max_size=32,
    ),
    group_ids=st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=32),
)
def test_grouped_minimum_risk_loss_is_zero_when_rewards_are_constant(
    log_probs: list[float], group_ids: list[int]
) -> None:
    n = min(len(log_probs), len(group_ids))
    log_probs = log_probs[:n]
    group_ids = group_ids[:n]

    loss, stats = grouped_minimum_risk_loss(
        candidate_log_probs_N=torch.tensor(log_probs, dtype=torch.float),
        rewards_N=torch.ones(n, dtype=torch.float),
        group_ids_N=torch.tensor(group_ids, dtype=torch.long),
    )

    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert stats["risk/expected_reward"].item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(
    sequence_length=st.integers(min_value=3, max_value=40),
    prompt_length=st.integers(min_value=0, max_value=45),
    n_tokens=st.integers(min_value=0, max_value=16),
)
def test_route_prefix_labels_target_only_configured_route_window(
    sequence_length: int, prompt_length: int, n_tokens: int
) -> None:
    input_ids = torch.arange(10, 10 + sequence_length, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    prompt_lengths = torch.tensor([prompt_length], dtype=torch.long)

    labels = build_route_prefix_ce_labels(
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        pad_token_id=0,
        n_tokens=n_tokens,
    )

    expected = torch.full_like(input_ids[:, 1:], -100)
    start = max(prompt_length, 0)
    stop = min(prompt_length + n_tokens, sequence_length - 1)
    if prompt_length < sequence_length and stop > start:
        expected[0, start:stop] = input_ids[0, start + 1 : stop + 1]
    assert labels.tolist() == expected.tolist()


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(
    prefix=st.lists(
        st.one_of(st.integers(min_value=10, max_value=16), st.integers(min_value=18, max_value=30)),
        min_size=0,
        max_size=6,
    ),
    value_tokens=st.lists(st.integers(min_value=31, max_value=60), min_size=1, max_size=4),
    suffix=st.lists(st.integers(min_value=61, max_value=90), min_size=0, max_size=6),
)
def test_direct_spec_field_labels_target_only_field_values(
    prefix: list[int], value_tokens: list[int], suffix: list[int]
) -> None:
    left_paren_token_id = 3
    right_paren_token_id = 4
    field_token_id = 17
    input_tokens = [0, *prefix, left_paren_token_id, field_token_id, *value_tokens, right_paren_token_id, *suffix, 1]
    input_ids = torch.tensor([input_tokens], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    prompt_lengths = torch.tensor([len(input_tokens)], dtype=torch.long)

    labels = build_direct_spec_field_labels(
        input_ids_BL=input_ids,
        attention_mask_BL=attention_mask,
        prompt_lengths_B=prompt_lengths,
        field_token_ids={field_token_id},
        right_paren_token_id=right_paren_token_id,
        direct_prompts_only=True,
    )

    expected = torch.full_like(input_ids[:, 1:], -100)
    value_start = len(prefix) + 3
    value_stop = value_start + len(value_tokens)
    expected[0, value_start - 1 : value_stop - 1] = input_ids[0, value_start:value_stop]
    assert labels.tolist() == expected.tolist()
