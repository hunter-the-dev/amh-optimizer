"""End-to-end smoke test of the training engine on a tiny synthetic dataset (no downloads)."""

import torch
from torch.utils.data import TensorDataset

from amh.data import DataSplits, make_coreset
from amh.train import RunConfig, run_experiment, tune_lr


def _splits(n=64, classes=3):
    g = torch.Generator().manual_seed(0)
    def ds(k):
        return TensorDataset(torch.randn(k, 3, 32, 32, generator=g), torch.randint(0, classes, (k,), generator=g))
    return DataSplits(ds(n), ds(16), ds(16), num_classes=classes)


def test_coreset_is_deterministic_and_sized():
    ds = _splits().train
    a, b = make_coreset(ds, 0.25, seed=42), make_coreset(ds, 0.25, seed=42)
    assert len(a) == 16 and a.indices == b.indices
    assert make_coreset(ds, 1.0) is ds


def test_run_and_tune_smoke():
    splits = _splits()
    cfg = RunConfig(dataset="synthetic", arch="resnet18", method="amh", coreset=0.5, lr=1e-3,
                    epochs=2, num_workers=0, eval_batch_size=16)
    res = run_experiment(cfg, splits, device=torch.device("cpu"), verbose=False)
    assert len(res.history) == 2
    assert 0 <= res.test_acc_final <= 100 and 0 <= res.test_acc_best_val <= 100
    best, scores = tune_lr(cfg, splits, tune_epochs=1, device=torch.device("cpu"), verbose=False)
    assert best in scores and len(scores) == 3


def test_full_batch_vanilla_gd_takes_one_step_per_epoch():
    splits = _splits()
    cfg = RunConfig(dataset="synthetic", arch="resnet18", method="vanilla_gd", coreset=1.0, lr=1e-2,
                    epochs=1, num_workers=0, vgd_chunk_size=16, eval_batch_size=16)
    res = run_experiment(cfg, splits, device=torch.device("cpu"), verbose=False)
    assert res.config["batch_size"] is None and len(res.history) == 1
