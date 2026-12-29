"""AMH: AdaGrad-Momentum Hybrid optimizer.

Update rule (paper, Eqs. 1-4)::

    v_t       = rho * v_{t-1} + (1 - rho) * g_t^2        # leaky squared-gradient accumulator
    g_tilde_t = g_t / (sqrt(v_t) + eps)                  # adaptive per-parameter scaling
    m_t       = beta * m_{t-1} + g_tilde_t               # momentum on the *normalised* gradient
    theta_t+1 = theta_t - lr * m_t

The key difference from RMSProp-with-momentum / Adam is the order of operations:
AMH normalises first and then applies momentum to the preconditioned direction.

Weight decay is applied as classical (coupled) L2 regularisation, i.e. ``g_t <- g_t + wd * theta_t``
before the accumulator update, exactly as in the original experiments.

Ablation switches
-----------------
The paper's ablation (Table 1) removes one component at a time. Those variants are exposed here:

* ``momentum=0.0``                   -> "w/o Momentum"
* ``adaptive=False``                 -> "w/o Adaptive Scaling" (no division by sqrt(v_t))
* ``accumulator="sum"``              -> "w/o Leak" (classical AdaGrad: v_t = v_{t-1} + g_t^2)

Note that setting ``rho=1`` with the leaky accumulator would freeze ``v_t`` at zero (because
``1 - rho = 0``) and is therefore rejected; use ``accumulator="sum"`` for the non-leaky variant.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Callable, Literal

import torch
from torch.optim import Optimizer

__all__ = ["AMH"]

Accumulator = Literal["leaky", "sum"]


class AMH(Optimizer):
    """AdaGrad-Momentum Hybrid.

    Args:
        params: iterable of parameters or parameter groups.
        lr: global learning rate ``alpha`` (default ``1e-3``).
        momentum: momentum coefficient ``beta`` (default ``0.9``). ``0`` disables momentum.
        rho: decay of the leaky squared-gradient accumulator (default ``0.995``).
        eps: numerical-stability term added to ``sqrt(v_t)`` (default ``1e-8``).
        weight_decay: coupled L2 penalty added to the gradient (default ``1e-4``).
        adaptive: if ``False``, skip the ``1/sqrt(v_t)`` scaling (ablation only).
        accumulator: ``"leaky"`` (AMH, default) or ``"sum"`` (classical AdaGrad, ablation only).
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        momentum: float = 0.9,
        rho: float = 0.995,
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        adaptive: bool = True,
        accumulator: Accumulator = "leaky",
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if accumulator not in ("leaky", "sum"):
            raise ValueError(f"accumulator must be 'leaky' or 'sum', got {accumulator!r}")
        if accumulator == "leaky" and not 0.0 <= rho < 1.0:
            raise ValueError(
                f"Invalid rho for leaky accumulator: {rho} (must be in [0, 1); "
                "use accumulator='sum' for the non-leaky AdaGrad variant)"
            )
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            rho=rho,
            eps=eps,
            weight_decay=weight_decay,
            adaptive=adaptive,
            accumulator=accumulator,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            rho = group["rho"]
            eps = group["eps"]
            wd = group["weight_decay"]
            adaptive = group["adaptive"]
            leaky = group["accumulator"] == "leaky"

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("AMH does not support sparse gradients")

                g = p.grad
                if wd != 0:
                    g = g.add(p, alpha=wd)

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                v, m = state["v"], state["m"]
                state["step"] += 1

                # (1) squared-gradient accumulator
                if leaky:
                    v.mul_(rho).addcmul_(g, g, value=1.0 - rho)
                else:
                    v.addcmul_(g, g, value=1.0)

                # (2) adaptive per-parameter scaling
                g_tilde = g / v.sqrt().add_(eps) if adaptive else g

                # (3) momentum on the normalised direction
                if beta != 0:
                    m.mul_(beta).add_(g_tilde)
                    update = m
                else:
                    update = g_tilde

                # (4) parameter update
                p.add_(update, alpha=-lr)

        return loss
