import pytest
import torch

# these imports will fail until we create the file and classes
from directmultistep.generation.stopping_criteria import MaxLengthCriteria, StoppingCriteriaList

type Tensor = torch.Tensor


@pytest.mark.unit
class TestMaxLengthCriteria:
    """tests for the MaxLengthCriteria."""

    def test_initialization_valid(self):
        """tests that the criterion initializes correctly with valid parameters."""
        # arrange & act
        criteria = MaxLengthCriteria(max_length=10)
        # assert
        assert criteria.max_length == 10

    def test_initialization_invalid(self):
        """tests that a non-positive max_length raises a ValueError."""
        # arrange, act, assert
        with pytest.raises(ValueError, match="max_length must be a positive integer"):
            MaxLengthCriteria(max_length=0)
        with pytest.raises(ValueError, match="max_length must be a positive integer"):
            MaxLengthCriteria(max_length=-5)

    @pytest.mark.parametrize(
        "current_length, max_length, expected",
        [
            (5, 10, False),  # not yet at max length
            (10, 10, True),  # exactly at max length
            (11, 10, True),  # exceeded max length
        ],
    )
    def test_call_method(self, current_length: int, max_length: int, expected: bool):
        """tests the core logic of the stopping criterion."""
        # arrange
        criteria = MaxLengthCriteria(max_length=max_length)
        # input_ids shape doesn't matter, only its length
        input_ids = torch.zeros((1, current_length), dtype=torch.long)
        # scores tensor is not used by this criterion, can be empty
        scores = torch.empty((1, 1))

        # act
        result = criteria(input_ids, scores)

        # assert
        assert result == expected


@pytest.mark.unit
class TestStoppingCriteriaList:
    """tests for the StoppingCriteriaList container."""

    def test_list_stops_if_any_criterion_is_met(self):
        """
        tests that the list returns True if at least one of its
        children criteria returns True.
        """
        # arrange
        # this one will be met
        criteria1 = MaxLengthCriteria(max_length=5)

        # this one will not
        # (we'll just mock a second criterion for simplicity)
        class MockFalseCriteria:
            def __call__(self, input_ids: Tensor, scores: Tensor) -> bool:
                return False

        criteria_list = StoppingCriteriaList([criteria1, MockFalseCriteria()])
        input_ids = torch.zeros((1, 5))  # length is 5, so criteria1 is met
        scores = torch.empty((1, 1))

        # act
        result = criteria_list(input_ids, scores)

        # assert
        assert result is True

    def test_list_does_not_stop_if_no_criterion_is_met(self):
        """tests that the list returns False if none of its children are met."""
        # arrange
        criteria1 = MaxLengthCriteria(max_length=10)

        class MockFalseCriteria:
            def __call__(self, input_ids: Tensor, scores: Tensor) -> bool:
                return False

        criteria_list = StoppingCriteriaList([criteria1, MockFalseCriteria()])
        input_ids = torch.zeros((1, 5))  # length is 5, criteria1 is not met
        scores = torch.empty((1, 1))

        # act
        result = criteria_list(input_ids, scores)

        # assert
        assert result is False

    def test_batch_behavior(self):
        """
        tests that the list correctly handles a batch where some items
        should stop and others should continue.
        """
        # arrange
        pad_token_id = -1  # Use an explicit pad token id
        criteria_list = StoppingCriteriaList([MaxLengthCriteria(max_length=10, pad_token_id=pad_token_id)])

        # create a batch of 3 sequences with different lengths
        # 1. length 5 (continue)
        # 2. length 10 (stop)
        # 3. length 12 (stop)
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.zeros(5), torch.zeros(10), torch.zeros(12)],
            batch_first=True,
            padding_value=pad_token_id,  # Use the explicit pad token id
        ).long()

        scores = torch.empty((3, 1, 1))  # batch size of 3
        expected_done_tensor = torch.tensor([False, True, True])

        # act
        # calling the list updates its internal state for the batch
        _ = criteria_list(input_ids, scores)
        # the `done` property gives the result for the whole batch
        is_done = criteria_list.done

        # assert
        assert torch.equal(is_done, expected_done_tensor)
