from collections.abc import Callable
from typing import Any, cast, overload

import torch

type Tensor = torch.Tensor


# this is the original newton-schulz implementation from the muon repo.
def zeropower_via_newtonschulz5(g: Tensor, steps: int) -> Tensor:
    """newton-schulz iteration to compute the zeroth power / orthogonalization of g."""
    assert g.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16()
    if g.size(-2) > g.size(-1):
        x = x.mT

    # ensure spectral norm is at most 1
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)

    # perform the ns iterations
    for _ in range(steps):
        a_x = x @ x.mt
        b_term = b * a_x + c * a_x @ a_x
        x = a * x + b_term @ x

    if g.size(-2) > g.size(-1):
        x = x.mt
    return cast(Tensor, x)


def muon_update(
    grad: Tensor, momentum: Tensor, beta: float = 0.95, ns_steps: int = 5, nesterov: bool = True
) -> torch.Tensor:
    """muon update with moonshot's consistent update rms scaling."""
    momentum.lerp_(grad, 1 - beta)
    update_mom = grad.lerp_(momentum, beta) if nesterov else momentum

    # handle conv filters by flattening
    if update_mom.ndim == 4:
        update_mom = update_mom.view(len(update_mom), -1)

    # orthogonalize
    update_ortho = zeropower_via_newtonschulz5(update_mom, steps=ns_steps)

    # THIS IS THE MOONSHOT SCALING.
    # the key insight. scale update to have rms ~0.2, independent of shape.
    shape = grad.shape
    scale = 0.2 * max(shape[-2], shape[-1]) ** 0.5
    update_ortho.mul_(scale)

    return update_ortho


def adam_update(grad: Tensor, buf1: Tensor, buf2: Tensor, step: int, betas: tuple[float, float], eps: float) -> Tensor:
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0] ** step)
    buf2c = buf2 / (1 - betas[1] ** step)
    return buf1c / (buf2c.sqrt() + eps)


# using the single-device version because accelerate will handle distribution.
class Muon(torch.optim.Optimizer):
    """
    non-distributed variant of MuonWithAuxAdam (https://github.com/KellerJordan/Muon),

    updated with moonshot scaling (https://arxiv.org/abs/2502.16982)
    """

    def __init__(self, param_groups: list[dict[str, Any]]):
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                group["lr"] = group.get("lr", 0.05)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0.1)
            else:
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", (0.9, 0.95))
                group["eps"] = group.get("eps", 1e-8)
                group["weight_decay"] = group.get("weight_decay", 0.1)
        super().__init__(param_groups, {})

    @overload
    def step(self, closure: None = None) -> None: ...
    @overload
    def step(self, closure: Callable[[], float]) -> float: ...
    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            with torch.enable_grad():  # type: ignore
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]

                # state initialization
                if len(state) == 0:
                    state["step"] = 0
                    if group["use_muon"]:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    else:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                # decoupled weight decay
                if group["weight_decay"] > 0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])

                # parameter update
                if group["use_muon"]:
                    update = muon_update(
                        p.grad,
                        state["momentum_buffer"],
                        beta=group["momentum"],
                    )
                    p.add_(update.reshape(p.shape), alpha=-group["lr"])
                else:
                    state["step"] += 1
                    update = adam_update(
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        state["step"],
                        group["betas"],
                        group["eps"],
                    )
                    p.add_(update, alpha=-group["lr"])
        return loss
