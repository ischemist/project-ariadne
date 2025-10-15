import pytest
import torch

from directmultistep.generation.stopping_criteria import MaxLengthCriteria, StoppingCriteriaList

type Tensor = torch.Tensor


@pytest.mark.unit
class TestMaxLengthCriteria:
    def test_call_method_with_beams(self):
        """tests the core logic with a (B, S, L) tensor."""
        # arrange
        pad_token_id = 0
        criteria = MaxLengthCriteria(max_length=10, pad_token_id=pad_token_id)
        # B=2, s=2, L=12
        # lengths: [[5, 10], [12, 9]]
        seq1 = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5])
        seq2 = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        seq3 = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        seq4 = torch.tensor([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        input_ids_BsL = torch.stack([seq1, seq2, seq3, seq4]).view(2, 2, -1)

        # act
        result_Bs = criteria(input_ids_BsL, None)

        # assert
        expected_Bs = torch.tensor([[False, True], [True, False]])
        assert torch.equal(result_Bs, expected_Bs)


@pytest.mark.unit
class TestStoppingCriteriaList:
    def test_batch_with_beams(self):
        """
        tests that the list correctly handles a batch of beams where some
        should stop and others should continue.
        """
        # arrange
        pad_token_id = 0
        criteria_list = StoppingCriteriaList([MaxLengthCriteria(max_length=10, pad_token_id=pad_token_id)])
        # B=2, s=2, L=12
        # lengths: [[5, 10], [12, 9]]
        seq1 = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5])
        seq2 = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        seq3 = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        seq4 = torch.tensor([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        input_ids_BsL = torch.stack([seq1, seq2, seq3, seq4]).view(2, 2, -1)
        expected_done = torch.tensor([[False, True], [True, False]])

        # act
        is_fully_done_Bs = criteria_list(input_ids_BsL, None)

        # assert
        assert not is_fully_done_Bs
        assert criteria_list.done_Bs is not None
        assert torch.equal(criteria_list.done_Bs, expected_done)

    def test_state_is_updated_incrementally(self):
        """
        tests that the `done` state is cumulative across multiple calls.
        """
        # arrange
        pad_token_id = 0
        criteria_list = StoppingCriteriaList([MaxLengthCriteria(max_length=5, pad_token_id=pad_token_id)])

        # act 1: one beam is length 5 (done), the other is length 4 (not done)
        input_ids_BsL = torch.tensor(
            [[[1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 0, 0]]], dtype=torch.long
        )  # true lengths: [5, 4]
        _ = criteria_list(input_ids_BsL, None)
        assert criteria_list.done_Bs is not None
        done_after_call_1 = criteria_list.done_Bs.clone()

        # act 2: the previously not-done beam is now length 6 (done)
        input_ids_2 = torch.tensor([[[1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 5, 6]]], dtype=torch.long)  # true lengths: [5, 6]
        _ = criteria_list(input_ids_2, None)
        assert criteria_list.done_Bs is not None
        done_after_call_2 = criteria_list.done_Bs.clone()

        # assert
        assert torch.equal(done_after_call_1, torch.tensor([[True, False]]))
        assert torch.equal(done_after_call_2, torch.tensor([[True, True]]))
