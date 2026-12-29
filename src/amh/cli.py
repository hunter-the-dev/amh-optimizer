"""Command-line interface.

    amh run     --dataset eurosat --arch resnet18 --method amh --coreset 0.05 --lr 1e-3
    amh grid    --dataset eurosat --methods main --seeds 42            # Table 2 protocol
    amh grid    --dataset eurosat --methods ablation --archs resnet18 --coresets 0.05   # Table 1
    amh tables  --runs results/runs --out results/tables
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .data import DATASETS, load_dataset
from .methods import ABLATION_METHODS, MAIN_METHODS, METHODS
from .models import ARCHITECTURES
from .train import RunConfig, default_device, run_experiment, tune_lr

METHOD_PRESETS = {"main": MAIN_METHODS, "ablation": ABLATION_METHODS, "all": list(METHODS)}


def _fmt_coreset(c: float) -> str:
    return f"{round(c * 100)}pct"


def run_path(root: Path, cfg: RunConfig) -> Path:
    return root / cfg.dataset / cfg.arch / cfg.method / _fmt_coreset(cfg.coreset) / f"seed{cfg.seed}.json"


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--data-root", default="data")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--tune-epochs", type=int, default=5, help="epochs per LR-tuning trial (validation only)")
    p.add_argument("--coreset-seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--vgd-chunk-size", type=int, default=256)
    p.add_argument("--out", default="results/runs", help="directory for per-run JSON files")
    p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    p.add_argument("--quiet", action="store_true")


def cmd_run(a: argparse.Namespace) -> None:
    import torch

    device = torch.device(a.device) if a.device else default_device()
    splits = load_dataset(a.dataset, a.data_root)
    cfg = RunConfig(
        dataset=a.dataset, arch=a.arch, method=a.method, coreset=a.coreset, lr=a.lr or 0.0, seed=a.seed,
        coreset_seed=a.coreset_seed, epochs=a.epochs, batch_size=a.batch_size,
        vgd_chunk_size=a.vgd_chunk_size, num_workers=a.num_workers,
    )
    if a.lr is None:
        cfg.lr, scores = tune_lr(cfg, splits, a.tune_epochs, device=device, verbose=not a.quiet)
        print(f"selected lr={cfg.lr:g} from {scores}")
    res = run_experiment(cfg, splits, device=device, verbose=not a.quiet)
    path = run_path(Path(a.out), cfg)
    res.to_json(path)
    print(f"test acc (final epoch) {res.test_acc_final:.2f}% | (best-val epoch {res.best_epoch}) "
          f"{res.test_acc_best_val:.2f}%  ->  {path}")


def cmd_grid(a: argparse.Namespace) -> None:
    import torch

    device = torch.device(a.device) if a.device else default_device()
    splits = load_dataset(a.dataset, a.data_root)
    methods = METHOD_PRESETS.get(a.methods, a.methods.split(","))
    out = Path(a.out)
    lr_cache_path = out / a.dataset / "selected_lrs.json"
    lr_cache: dict = json.loads(lr_cache_path.read_text()) if lr_cache_path.exists() else {}

    for arch in a.archs:
        for coreset in a.coresets:
            for method in methods:
                if METHODS[method].full_coreset_only and coreset < 1.0:
                    continue
                key = f"{arch}/{method}/{_fmt_coreset(coreset)}"
                base = RunConfig(
                    dataset=a.dataset, arch=arch, method=method, coreset=coreset, lr=0.0,
                    seed=a.seeds[0], coreset_seed=a.coreset_seed, epochs=a.epochs,
                    vgd_chunk_size=a.vgd_chunk_size, num_workers=a.num_workers,
                )
                if key not in lr_cache:
                    print(f"== tuning {a.dataset}/{key}")
                    lr, scores = tune_lr(base, splits, a.tune_epochs, device=device, verbose=not a.quiet)
                    lr_cache[key] = {"lr": lr, "val_acc_by_lr": {str(k): v for k, v in scores.items()}}
                    lr_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    lr_cache_path.write_text(json.dumps(lr_cache, indent=2))
                for seed in a.seeds:
                    cfg = RunConfig(**{**asdict(base), "lr": lr_cache[key]["lr"], "seed": seed})
                    path = run_path(out, cfg)
                    if path.exists() and not a.overwrite:
                        print(f"   skip (exists) {path}")
                        continue
                    print(f"== {a.dataset}/{key} seed={seed} lr={cfg.lr:g}")
                    res = run_experiment(cfg, splits, device=device, verbose=not a.quiet)
                    res.to_json(path)
                    print(f"   test {res.test_acc_final:.2f}% (final) / {res.test_acc_best_val:.2f}% (best-val)")


def _markdown_table(df) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def cmd_tables(a: argparse.Namespace) -> None:
    import pandas as pd

    rows = []
    for f in Path(a.runs).rglob("seed*.json"):
        r = json.loads(f.read_text())
        c = r["config"]
        rows.append(dict(dataset=c["dataset"], arch=c["arch"], method=METHODS[c["method"]].name,
                         coreset=f"{round(c['coreset'] * 100)}%", seed=c["seed"], lr=c["lr"],
                         test_acc_final=r["test_acc_final"], test_acc_best_val=r["test_acc_best_val"]))
    if not rows:
        sys.exit(f"no run files found under {a.runs}")
    df = pd.DataFrame(rows)
    metric = "test_acc_best_val" if a.checkpoint == "best_val" else "test_acc_final"
    summary = (
        df.groupby(["dataset", "arch", "coreset", "method"])[metric]
        .agg(mean="mean", std=lambda s: s.std(ddof=0), n_seeds="count")
        .reset_index()
    )
    summary["mean_std"] = summary.apply(
        lambda r: f"{r['mean']:.2f}" + (f" ± {r['std']:.2f}" if r["n_seeds"] > 1 else ""), axis=1
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_runs.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    md_cols = ["dataset", "arch", "coreset", "method", "mean_std", "n_seeds"]
    (out / "summary.md").write_text(_markdown_table(summary[md_cols]))
    print(summary.to_string(index=False))
    print(f"\nwrote {out / 'summary.csv'} and {out / 'summary.md'}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="amh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="train a single configuration")
    _common(r)
    r.add_argument("--arch", required=True, choices=ARCHITECTURES)
    r.add_argument("--method", required=True, choices=list(METHODS))
    r.add_argument("--coreset", type=float, default=1.0)
    r.add_argument("--lr", type=float, default=None, help="omit to tune over the method's grid")
    r.add_argument("--batch-size", type=int, default=None)
    r.add_argument("--seed", type=int, default=42)
    r.set_defaults(func=cmd_run)

    g = sub.add_parser("grid", help="tune + run a full (arch x coreset x method x seed) grid; resumable")
    _common(g)
    g.add_argument("--archs", nargs="+", default=list(ARCHITECTURES), choices=ARCHITECTURES)
    g.add_argument("--coresets", nargs="+", type=float, default=[1.0, 0.25, 0.05])
    g.add_argument("--methods", default="main", help="preset (main|ablation|all) or comma-separated method keys")
    g.add_argument("--seeds", nargs="+", type=int, default=[42])
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(func=cmd_grid)

    t = sub.add_parser("tables", help="aggregate run JSONs into mean ± std tables")
    t.add_argument("--runs", default="results/runs")
    t.add_argument("--out", default="results/tables")
    t.add_argument("--checkpoint", choices=["final", "best_val"], default="final")
    t.set_defaults(func=cmd_tables)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
