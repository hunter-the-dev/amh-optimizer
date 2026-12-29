"""Render the data-efficiency figure from the published results (results/paper/table2_main_results.csv).

    python scripts/plot_paper_results.py --out assets/data_efficiency.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SERIES = {"AMH": "#257de0", "Adam": "#f47230", "SGD+Momentum": "#00b894"}  # validated categorical slots 1-3
LABELS = {"Adam": "Adam / AdamW"}
MARKERS = {"AMH": "o", "Adam": "s", "SGD+Momentum": "^"}
DATASETS = {"eurosat": "EuroSAT", "bloodmnist": "BloodMNIST", "cifar10": "CIFAR-10"}
ARCHS = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}
CORESETS = ["5%", "25%", "100%"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=ROOT / "results/paper/table2_main_results.csv")
    p.add_argument("--out", default=ROOT / "assets/data_efficiency.png")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True, sharey=True)
    x = range(len(CORESETS))
    for i, (arch, arch_label) in enumerate(ARCHS.items()):
        for j, (ds, ds_label) in enumerate(DATASETS.items()):
            ax = axes[i, j]
            for method, color in SERIES.items():
                sub = df[(df.arch == arch) & (df.method == method)].set_index("coreset").reindex(CORESETS)
                ax.plot(x, sub[ds], color=color, lw=2, marker=MARKERS[method], ms=6,
                        markeredgecolor="white", markeredgewidth=1.5, label=LABELS.get(method, method), zorder=3)
            ax.set_title(f"{ds_label} · {arch_label}", fontsize=10, color=TEXT, loc="left")
            ax.set_xticks(list(x), CORESETS)
            ax.set_ylim(0, 100)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=0)
            if j == 0:
                ax.set_ylabel("Top-1 test accuracy (%)")
            if i == 1:
                ax.set_xlabel("Coreset size (fraction of training split)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Data efficiency: accuracy vs. coreset size (single seed 42)", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160, facecolor="white")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
