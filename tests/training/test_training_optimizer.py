import pytest
import torch
import torch.nn as nn

from directmultistep.training.optimizer import (
    Muon,
    muon_update,
    zeropower_via_newtonschulz5,
)
from directmultistep.training.runner import partition_parameters

pytestmark = pytest.mark.unit


class SimpleModel(nn.Module):
    """a model for testing parameter partitioning."""

    def __init__(self):
        super().__init__()
        self.tok_embedding = nn.Embedding(10, 8)
        self.attention = nn.ModuleDict(
            {
                "query": nn.Linear(8, 8, bias=False),
                "projection": nn.Linear(8, 8, bias=True),
            }
        )
        self.mlp = nn.ModuleDict({"w1": nn.Linear(8, 8)})
        self.ln1 = nn.LayerNorm(8)
        self.lm_head = nn.Linear(8, 10)


def test_partition_parameters():
    """verifies parameters are correctly assigned to muon and adam groups."""
    # 1. arrange
    model = SimpleModel()

    # 2. act
    param_groups = partition_parameters(model)  # type:ignore

    # 3. assert
    muon_group = next(g for g in param_groups if g["use_muon"])
    adam_groups = [g for g in param_groups if not g["use_muon"]]

    muon_params = {p for p in muon_group["params"]}
    adam_params = {p for g in adam_groups for p in g["params"]}

    # check muon params
    assert model.attention.query.weight in muon_params  # type: ignore
    assert model.attention.projection.weight in muon_params  # type: ignore
    assert model.mlp.w1.weight in muon_params  # type: ignore
    assert len(muon_params) == 3

    # check adam params
    assert model.tok_embedding.weight in adam_params
    assert model.lm_head.weight in adam_params
    assert model.lm_head.bias in adam_params
    assert model.attention.projection.bias in adam_params  # type: ignore
    assert model.ln1.weight in adam_params
    assert model.ln1.bias in adam_params
    assert len(adam_params) == 7


def test_zeropower_produces_semi_orthogonal_matrix():
    """verifies the output of newton-schulz is close to orthogonal."""
    # 1. arrange
    g = torch.randn(32, 32)

    # 2. act
    x = zeropower_via_newtonschulz5(g, steps=5)
    identity = torch.eye(32)

    # 3. assert
    # the matrix should be semi-orthogonal, meaning x @ x.t is close to i
    # due to the tuned coefficients, it won't be perfect. we check that the
    # dot product is much closer to identity than a random matrix's would be.
    xxt = x @ x.T
    assert torch.allclose(xxt.float(), identity, atol=0.5)  # a loose tolerance is expected
    assert not torch.allclose(g @ g.T, identity, atol=1.0)  # ensure the original wasn't orthogonal


def test_muon_update_consistent_rms_scaling():
    """verifies the moonshot scaling keeps update rms consistent across shapes."""
    # 1. arrange
    grad_wide = torch.randn(16, 64)
    grad_tall = torch.randn(64, 16)
    mom_wide = torch.zeros_like(grad_wide)
    mom_tall = torch.zeros_like(grad_tall)

    # 2. act
    update_wide = muon_update(grad_wide, mom_wide)
    update_tall = muon_update(grad_tall, mom_tall)

    # 3. assert
    rms_wide = torch.sqrt(torch.mean(update_wide**2))
    rms_tall = torch.sqrt(torch.mean(update_tall**2))

    # the core claim: their rms should be nearly identical and around 0.2
    assert rms_wide.item() == pytest.approx(0.2, rel=0.5)
    assert rms_tall.item() == pytest.approx(0.2, rel=0.5)
    assert rms_wide.item() == pytest.approx(rms_tall.item(), rel=0.2)


def test_muon_hybrid_optimizer_updates_all_groups():
    """ensures a .step() call updates both muon and adam parameters."""
    # 1. arrange
    model = SimpleModel()
    param_groups = partition_parameters(model)
    optimizer = Muon(param_groups)

    # clone initial params
    initial_params = {name: p.clone().detach() for name, p in model.named_parameters()}

    # create dummy gradients
    for p in model.parameters():
        p.grad = torch.randn_like(p)

    # 2. act
    optimizer.step()

    # 3. assert
    for name, p in model.named_parameters():
        assert not torch.equal(p, initial_params[name]), f"parameter {name} was not updated."
