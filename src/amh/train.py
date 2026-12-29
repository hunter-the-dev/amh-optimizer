"""Training / evaluation engine shared by every experiment."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .data import DataSplits, make_coreset
from .methods import METHODS, build_optimizer
from .models import build_model

__all__ = ["RunConfig", "RunResult", "set_seed", "run_experiment", "tune_lr"]


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class RunConfig:
    dataset: str
    arch: str
    method: str
    coreset: float
    lr: float
    seed: int = 42
    coreset_seed: int = 42
    epochs: int = 30
    batch_size: int | None = None  # None -> method default
    vgd_chunk_size: int = 256
    eval_batch_size: int = 256
    num_workers: int = 2

    def resolved_batch_size(self) -> int | None:
        return self.batch_size if self.batch_size is not None else METHODS[self.method].batch_size


@dataclass
class RunResult:
    config: dict
    history: list[dict] = field(default_factory=list)
    test_acc_final: float = float("nan")
    test_acc_best_val: float = float("nan")
    best_val_acc: float = float("nan")
    best_epoch: int = -1
    seconds: float = 0.0

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def _loader(ds: Dataset, bs: int, shuffle: bool, workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=min(bs, len(ds)),
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return ``(mean cross-entropy, top-1 accuracy %)``."""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    loss = correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss += crit(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss / total, 100.0 * correct / total


def _train_epoch(model, loader, opt, device) -> float:
    model.train()
    crit = nn.CrossEntropyLoss()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


def _train_epoch_full_batch(model, loader, opt, device) -> float:
    """One full-batch GD step, computed by gradient accumulation over chunks (OOM-safe).

    Each chunk's loss is weighted by ``chunk_size / N`` so the accumulated gradient equals the
    full-dataset mean gradient; a single ``opt.step()`` is taken per epoch.
    """
    model.train()
    crit = nn.CrossEntropyLoss(reduction="sum")
    n = len(loader.dataset)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = crit(model(x), y) / n
        loss.backward()
        total += loss.item() * n
    opt.step()
    return total / n


def run_experiment(
    cfg: RunConfig,
    splits: DataSplits,
    device: torch.device | None = None,
    evaluate_test: bool = True,
    verbose: bool = True,
) -> RunResult:
    """Train one (dataset, arch, method, coreset, lr, seed) configuration and evaluate it.

    Reports test accuracy both at the final epoch and at the best-validation epoch.
    """
    device = device or default_device()
    method = METHODS[cfg.method]
    if method.full_coreset_only and cfg.coreset < 1.0:
        raise ValueError(f"{method.name} is only evaluated on the 100% coreset")

    train_ds = make_coreset(splits.train, cfg.coreset, seed=cfg.coreset_seed)
    set_seed(cfg.seed)
    model = build_model(cfg.arch, splits.num_classes).to(device)
    opt = build_optimizer(cfg.method, model.parameters(), cfg.lr)

    bs = cfg.resolved_batch_size()
    full_batch = bs is None
    train_loader = _loader(
        train_ds, cfg.vgd_chunk_size if full_batch else bs, not full_batch, cfg.num_workers, device
    )
    val_loader = _loader(splits.val, cfg.eval_batch_size, False, cfg.num_workers, device)
    epoch_fn = _train_epoch_full_batch if full_batch else _train_epoch

    result = RunResult(config={**asdict(cfg), "batch_size": bs, "coreset_size": len(train_ds)})
    best_state, t0 = None, time.time()
    for epoch in range(1, cfg.epochs + 1):
        train_loss = epoch_fn(model, train_loader, opt, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        result.history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_acc=val_acc))
        if not np.isfinite(train_loss):
            if verbose:
                print(f"  epoch {epoch}: non-finite loss, stopping early")
            break
        if val_acc > (result.best_val_acc if np.isfinite(result.best_val_acc) else -1):
            result.best_val_acc, result.best_epoch = val_acc, epoch
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(
                f"  [{cfg.method} lr={cfg.lr:g} {cfg.coreset:.0%} seed={cfg.seed}] "
                f"epoch {epoch:2d}/{cfg.epochs}  loss {train_loss:.4f}  val {val_acc:.2f}%"
            )

    if evaluate_test:
        test_loader = _loader(splits.test, cfg.eval_batch_size, False, cfg.num_workers, device)
        _, result.test_acc_final = evaluate(model, test_loader, device)
        if best_state is not None:
            model.load_state_dict(best_state)
            _, result.test_acc_best_val = evaluate(model, test_loader, device)
    result.seconds = time.time() - t0
    return result


def tune_lr(
    base: RunConfig,
    splits: DataSplits,
    tune_epochs: int = 5,
    grid: tuple[float, ...] | None = None,
    device: torch.device | None = None,
    verbose: bool = True,
) -> tuple[float, dict[float, float]]:
    """Pick the LR with the best validation accuracy after ``tune_epochs`` (paper, Sec. 3.4).

    The test set is never touched during tuning.
    """
    grid = grid or METHODS[base.method].lr_grid
    scores: dict[float, float] = {}
    for lr in grid:
        cfg = RunConfig(**{**asdict(base), "lr": lr, "epochs": tune_epochs})
        res = run_experiment(cfg, splits, device=device, evaluate_test=False, verbose=False)
        scores[lr] = res.history[-1]["val_acc"] if res.history else float("nan")
        if verbose:
            print(f"  tune {base.method} lr={lr:g}: val {scores[lr]:.2f}%")
    best = max(scores, key=lambda k: -1 if not np.isfinite(scores[k]) else scores[k])
    return best, scores
