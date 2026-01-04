import torch

from directmultistep.data.prompt import parse_synthesis_generation
from directmultistep.data.representation import RouteNode
from directmultistep.exceptions import DMSException
from directmultistep.types import SmilesStr

type Tensor = torch.Tensor


def _parse_generation_to_route(gen_str: str) -> RouteNode | None:
    """
    parses a generation string and returns a canonicalized RouteNode, or None on failure.
    """
    try:
        result = parse_synthesis_generation(gen_str)
        return result.route.canonicalize()
    except DMSException:
        return None


def _is_route_in_stock(route: RouteNode, stock: set[SmilesStr]) -> bool:
    """
    returns True if all starting materials of the route are in stock.
    """
    return set(route.starting_materials).issubset(stock)


class StockCheckReward:
    """
    calculates rewards for generated synthesis routes based on stock availability.
    """

    def __init__(
        self,
        stock: set[SmilesStr],
        use_reward_shaping: bool,
        device: str | torch.device,
    ) -> None:
        self.stock = stock
        self.use_reward_shaping = use_reward_shaping
        self.device = device

    def _calculate_binary_reward(self, route: RouteNode | None) -> float:
        """returns 1.0 if all leaves are in stock, 0.0 otherwise."""
        if route is None:
            return 0.0
        return 1.0 if _is_route_in_stock(route, self.stock) else 0.0

    def _calculate_shaped_reward(self, route: RouteNode | None) -> float:
        """returns the fraction of leaf nodes that are in stock."""
        if route is None:
            return 0.0
        leaves = route.starting_materials
        if not leaves:
            return 0.0
        in_stock_count = sum(1 for leaf in leaves if leaf in self.stock)
        return in_stock_count / len(leaves)

    @torch.no_grad()
    def __call__(self, generations: list[str]) -> Tensor:
        """
        processes a batch of generated route strings and returns a tensor of rewards.

        args:
            generations: a list of raw, model-generated strings.

        returns:
            a 1d tensor of float rewards, one for each generation.
        """
        rewards: list[float] = []
        for gen_str in generations:
            route = _parse_generation_to_route(gen_str)

            if self.use_reward_shaping:
                reward = self._calculate_shaped_reward(route)
            else:
                reward = self._calculate_binary_reward(route)
            rewards.append(reward)

        result = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        assert result.shape[0] == len(generations), (
            f"Reward count mismatch: expected {len(generations)}, got {result.shape[0]}"
        )
        return result
