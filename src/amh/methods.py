"""Registry of the optimizers compared in the paper, with their default batch sizes and LR grids."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Callable

import torch

from .optim import AMH

__all__ = ["METHODS", "Method", "build_optimizer", "method_names"]

STANDARD_GRID = (1e-3, 1e-2, 1e-1)
WEIGHT_DECAY = 1e-4


@dataclass(frozen=True)
class Method:
    name: str
    factory: Callable[..., torch.optim.Optimizer]
    batch_size: int | None  # None = full batch (vanilla GD)
    lr_grid: tuple[float, ...]
    full_coreset_only: bool = False
    kwargs: dict = field(default_factory=dict)


def _sgd(params: Iterable, lr: float, momentum: float = 0.0) -> torch.optim.Optimizer:
    return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=WEIGHT_DECAY)


def _adamw(params: Iterable, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)


def _amh(params: Iterable, lr: float, **kw) -> torch.optim.Optimizer:
    opts = dict(momentum=0.9, rho=0.995, eps=1e-8, weight_decay=WEIGHT_DECAY)
    opts.update(kw)
    return AMH(params, lr=lr, **opts)


def _build_registry() -> dict[str, Method]:
    reg = {
        "amh": Method("AMH", _amh, 32, (1e-4, 5e-4, 1e-3)),
        "adamw": Method("AdamW", _adamw, 32, STANDARD_GRID),
        "sgd_momentum": Method("SGD+Momentum", lambda p, lr: _sgd(p, lr, momentum=0.9), 32, STANDARD_GRID),
        "vanilla_gd": Method("VanillaGD", _sgd, None, (1e-2, 1e-1, 1.0), full_coreset_only=True),
    }
    for bs in (8, 16, 32, 64, 128):
        reg[f"minibatch_bs{bs}"] = Method(f"MiniBatch-bs{bs}", _sgd, bs, STANDARD_GRID)
    # Ablation variants (Table 1)
    amh_grid = (1e-4, 5e-4, 1e-3)
    reg["amh_no_momentum"] = Method("AMH w/o Momentum", _amh, 32, amh_grid, kwargs={"momentum": 0.0})
    reg["amh_no_adaptive"] = Method("AMH w/o Adaptive Scaling", _amh, 32, amh_grid, kwargs={"adaptive": False})
    reg["amh_no_leak"] = Method("AMH w/o Leak", _amh, 32, amh_grid, kwargs={"accumulator": "sum"})
    return reg


METHODS: dict[str, Method] = _build_registry()
MAIN_METHODS = [k for k in METHODS if not k.startswith("amh_")]
ABLATION_METHODS = ["amh", "amh_no_momentum", "amh_no_adaptive", "amh_no_leak"]


def method_names() -> list[str]:
    return list(METHODS)


def build_optimizer(method: str, params: Iterable, lr: float) -> torch.optim.Optimizer:
    m = METHODS[method]
    return m.factory(params, lr, **m.kwargs)
