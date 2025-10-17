import numpy as np

from directmultistep.data.representation import RouteNode


def calculate_rank(*, ground_truth: RouteNode, predictions: list[RouteNode]) -> int | None:
    """
    finds the 1-based rank of the ground_truth route in the predictions list.
    assumes predictions are already ranked by the model (e.g., beam order).
    """
    try:
        # list.index is 0-based, so we add 1 for the rank
        return predictions.index(ground_truth) + 1
    except ValueError:
        # the ground truth route was not found in the predictions
        return None


def compute_top_k_accuracies(*, ranks: list[int], k_values: list[int], total_samples: int) -> dict[str, float]:
    """given a list of ranks, computes top-k accuracy for each k."""
    if not ranks:
        return {f"top_{k}": 0.0 for k in k_values}

    accuracies = {}
    ranks_arr = np.array(ranks)

    for k in sorted(k_values):
        # count how many ranks are less than or equal to k
        num_found = np.sum(ranks_arr <= k)
        accuracies[f"top_{k}"] = float(num_found / total_samples)

    return accuracies
