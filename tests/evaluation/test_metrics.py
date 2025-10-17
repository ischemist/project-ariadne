import pytest

from directmultistep.data.representation import RouteNode
from directmultistep.evaluation.metrics import calculate_rank, compute_top_k_accuracies


@pytest.fixture
def predictions() -> list[RouteNode]:
    # a ranked list of predictions from a beam search
    return [
        RouteNode(smiles="A"),
        RouteNode(smiles="B"),
        RouteNode(smiles="C"),
    ]


def test_calculate_rank_found(predictions):
    # 1. arrange
    ground_truth = RouteNode(smiles="B")

    # 2. act
    rank = calculate_rank(ground_truth=ground_truth, predictions=predictions)

    # 3. assert
    assert rank == 2  # 1-based index


def test_calculate_rank_not_found(predictions):
    # 1. arrange
    ground_truth = RouteNode(smiles="D")

    # 2. act
    rank = calculate_rank(ground_truth=ground_truth, predictions=predictions)

    # 3. assert
    assert rank is None


def test_calculate_rank_empty_predictions():
    # 1. arrange
    ground_truth = RouteNode(smiles="A")

    # 2. act
    rank = calculate_rank(ground_truth=ground_truth, predictions=[])

    # 3. assert
    assert rank is None


def test_compute_top_k_accuracies():
    # 1. arrange
    ranks = [1, 3, 5, 11, 2, 1, 8]  # 7 total predictions
    k_values = [1, 3, 5, 10, 20]

    # 2. act
    accuracies = compute_top_k_accuracies(ranks=ranks, k_values=k_values, total_samples=len(ranks))

    # 3. assert
    # Top-1: [1, 1] -> 2 found -> 2/7
    # Top-3: [1, 3, 2, 1] -> 4 found -> 4/7
    # Top-5: [1, 3, 5, 2, 1] -> 5 found -> 5/7
    # Top-10: [1, 3, 5, 2, 1, 8] -> 6 found -> 6/7
    # Top-20: all 7 found -> 7/7
    assert accuracies["top_1"] == pytest.approx(2 / 7)
    assert accuracies["top_3"] == pytest.approx(4 / 7)
    assert accuracies["top_5"] == pytest.approx(5 / 7)
    assert accuracies["top_10"] == pytest.approx(6 / 7)
    assert accuracies["top_20"] == 1.0
