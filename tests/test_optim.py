import math

import pytest
import torch

from amh import AMH
from amh.methods import METHODS, build_optimizer


def reference_step(p, g, v, m, lr, beta, rho, eps, wd):
    """Plain-tensor implementation of paper Eqs. (1)-(4) with coupled L2."""
    g = g + wd * p
    v = rho * v + (1 - rho) * g * g
    m = beta * m + g / (v.sqrt() + eps)
    return p - lr * m, v, m


def test_matches_paper_update_rule():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(5, 3))
    opt = AMH([p], lr=1e-2, momentum=0.9, rho=0.995, eps=1e-8, weight_decay=1e-4)
    ref_p, v, m = p.detach().clone(), torch.zeros(5, 3), torch.zeros(5, 3)
    for _ in range(10):
        g = torch.randn(5, 3)
        p.grad = g.clone()
        opt.step()
        ref_p, v, m = reference_step(ref_p, g, v, m, 1e-2, 0.9, 0.995, 1e-8, 1e-4)
    torch.testing.assert_close(p.detach(), ref_p)


def test_first_step_is_scaled_sign_like():
    # With v_0 = 0 the first normalised gradient is g / (sqrt(1-rho)|g|) = sign(g)/sqrt(1-rho).
    p = torch.nn.Parameter(torch.zeros(4))
    opt = AMH([p], lr=1.0, momentum=0.0, rho=0.99, eps=1e-12, weight_decay=0.0)
    p.grad = torch.tensor([2.0, -3.0, 0.5, -0.1])
    opt.step()
    expected = -torch.sign(p.grad) / math.sqrt(1 - 0.99)
    torch.testing.assert_close(p.detach(), expected)


def test_sum_accumulator_is_adagrad():
    p = torch.nn.Parameter(torch.zeros(3))
    opt = AMH([p], lr=0.1, momentum=0.0, accumulator="sum", eps=1e-10, weight_decay=0.0)
    acc, ref = torch.zeros(3), torch.zeros(3)
    for g in [torch.tensor([1.0, 2.0, -1.0]), torch.tensor([0.5, -1.0, 3.0])]:
        p.grad = g.clone()
        opt.step()
        acc += g * g
        ref -= 0.1 * g / (acc.sqrt() + 1e-10)
    torch.testing.assert_close(p.detach(), ref)


def test_non_adaptive_is_heavy_ball_sgd():
    p = torch.nn.Parameter(torch.ones(2))
    opt = AMH([p], lr=0.1, momentum=0.9, adaptive=False, weight_decay=0.0)
    p.grad = torch.tensor([1.0, -1.0])
    opt.step()
    p.grad = torch.tensor([1.0, -1.0])
    opt.step()
    # m1 = g, m2 = 0.9 g + g = 1.9 g ; total step = 0.1 * (1 + 1.9) * g
    torch.testing.assert_close(p.detach(), torch.tensor([1 - 0.29, 1 + 0.29]))


def test_rho_one_with_leaky_accumulator_rejected():
    with pytest.raises(ValueError):
        AMH([torch.nn.Parameter(torch.zeros(1))], rho=1.0)


def test_converges_on_quadratic():
    torch.manual_seed(0)
    target = torch.randn(10)
    p = torch.nn.Parameter(torch.zeros(10))
    opt = AMH([p], lr=1e-2, weight_decay=0.0)
    for _ in range(2000):
        opt.zero_grad()
        loss = ((p - target) ** 2).sum()
        loss.backward()
        opt.step()
    assert loss.item() < 1e-2


def test_state_dict_roundtrip():
    p = torch.nn.Parameter(torch.randn(3))
    opt = AMH([p])
    p.grad = torch.randn(3)
    opt.step()
    opt2 = AMH([p])
    opt2.load_state_dict(opt.state_dict())
    torch.testing.assert_close(opt2.state[p]["v"], opt.state[p]["v"])


@pytest.mark.parametrize("method", list(METHODS))
def test_every_registered_method_builds_and_steps(method):
    model = torch.nn.Linear(4, 2)
    opt = build_optimizer(method, model.parameters(), METHODS[method].lr_grid[0])
    model(torch.randn(8, 4)).sum().backward()
    opt.step()
