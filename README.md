# AMH: AdaGrad-Momentum Hybrid for Robust Training on Small Coresets

**Saleh Abdillahi Saleh · Sri Advaita Varakavi · Umniya Bakari Maulid**

[Paper (PDF)](paper/AMH_AdaGrad_Momentum_Hybrid.pdf) · [Reproducibility notes](docs/REPRODUCIBILITY.md) · [Original notebooks](notebooks/)

AMH is a drop-in PyTorch optimizer for training deep networks when only a small fraction of
the data is available. It combines three components:

1. **Adaptive per-parameter scaling** (AdaGrad-style) to normalise high-variance gradient coordinates.
2. **A leaky squared-gradient accumulator** that forgets old gradients, so the effective learning
   rate does not collapse as it does in classical AdaGrad.
3. **Momentum applied *after* normalisation**, which smooths the preconditioned direction across
   noisy mini-batches.

```
v_t       = ρ · v_{t-1} + (1 − ρ) · g_t²
g̃_t      = g_t / (√v_t + ε)
m_t       = β · m_{t-1} + g̃_t
θ_{t+1}   = θ_t − α · m_t
```

AMH differs from RMSProp-with-momentum and Adam in the **order of operations**: those methods
take momentum on the raw gradient and then rescale, while AMH rescales first and then applies
momentum to the normalised direction.

## Installation

```bash
git clone <this-repo-url> amh-optimizer && cd amh-optimizer
pip install -e .                    # optimizer only (torch, torchvision, numpy)
pip install -e ".[experiments]"     # + pandas, matplotlib, medmnist for the experiments
```

## Using the optimizer

```python
from amh import AMH

optimizer = AMH(model.parameters(), lr=1e-3, momentum=0.9, rho=0.995, eps=1e-8, weight_decay=1e-4)

for x, y in loader:
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()
```

| Argument | Default | Meaning |
|---|---|---|
| `lr` | `1e-3` | global step size α (paper grid: {1e-4, 5e-4, 1e-3}) |
| `momentum` | `0.9` | β; `0` disables momentum |
| `rho` | `0.995` | decay of the leaky accumulator, in [0, 1) |
| `eps` | `1e-8` | added to √v_t |
| `weight_decay` | `1e-4` | coupled L2, added to the gradient before scaling |
| `adaptive` | `True` | ablation: `False` drops the 1/√v_t scaling |
| `accumulator` | `"leaky"` | ablation: `"sum"` gives classical (non-leaky) AdaGrad |

## Results

We evaluated EuroSAT, BloodMNIST and CIFAR-10 at 32×32 with ResNet-18 and EfficientNet-B0, both
trained from scratch for 30 epochs on random coresets of 100 %, 25 % and 5 % of the training split.

![Data efficiency](assets/data_efficiency.png)

Top-1 test accuracy (%). Single seed (42), except where noted.

| Dataset | Model | Coreset | **AMH** | Adam(W) | SGD+Momentum | Best mini-batch GD |
|---|---|---|---|---|---|---|
| EuroSAT | ResNet-18 | 100 % | **88.00** | 87.59 | 83.93 | 84.74 |
| EuroSAT | ResNet-18 | 5 % | 65.07 | **65.19** | 61.59 | 64.44 |
| EuroSAT | EfficientNet-B0 | 25 % | **76.37** | 74.00 | 71.74 | 73.26 |
| EuroSAT | EfficientNet-B0 | 5 % | 57.30 | 54.11 | 56.74 | **60.74** |
| BloodMNIST¹ | ResNet-18 | 5 % | 70.60 ± 6.07 | 48.67 ± 4.32 | 75.27 ± 0.65 | **78.91 ± 3.70** |
| BloodMNIST¹ | EfficientNet-B0 | 5 % | 59.06 ± 9.62 | 51.08 ± 11.56 | 74.47 ± 1.08 | **75.13 ± 0.85** |
| CIFAR-10 | ResNet-18 | 100 % | 66.10 | **82.95** | 80.75 | 80.83 |
| CIFAR-10 | EfficientNet-B0 | 5 % | 10.09 | **42.18** | 40.49 | 39.75 |

¹ Mean ± std over seeds 42, 123 and 7.

What the results show:

* AMH is **competitive on structured, low-variance data**. On EuroSAT it lands within 1 point
  of Adam, or ahead of it, in every setting. On BloodMNIST at 5 % it far outperforms Adam.
* AMH is **not universally better**. On BloodMNIST, tuned SGD+Momentum and mini-batch SGD have
  higher mean accuracy. On high-variance CIFAR-10, AMH trails every baseline and fails outright
  with EfficientNet-B0 at 5 % (near chance).
* **Ablation** (EuroSAT, ResNet-18, 5 %): removing any one component lowers accuracy. Without
  momentum: 61.2 %. Without adaptive scaling: 58.7 %. Without the leak: 60.3 %. Full AMH: 65.07 %.

The complete tables are in [`results/paper/`](results/paper/): Table 2 (all baselines), Table 3
(BloodMNIST mean ± std), per-seed values, the ablation, and the selected learning rates.

> **Read before comparing numbers.** The three original notebooks did not use one identical
> protocol. ρ, batch size, the Adam variant and the LR-selection criterion differ between
> datasets, and the CIFAR-10 and BloodMNIST LRs were picked on the test set. Every difference is
> listed in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Reproducing the experiments

The `amh` CLI runs the protocol **as the paper describes it**, identically for every dataset.
Learning rates are tuned on validation accuracy after 5 epochs, a fixed seed-42 coreset is used,
runs last 30 epochs, and each run saves its own JSON file. Grids can be resumed.

```bash
# One configuration (omit --lr to tune it on the validation split first)
amh run --dataset eurosat --arch resnet18 --method amh --coreset 0.05 --lr 1e-3

# Table 2: every optimizer × architecture × coreset for one dataset
amh grid --dataset eurosat --methods main --seeds 42

# Table 3-style multi-seed evaluation
amh grid --dataset bloodmnist --methods main --seeds 42 123 7

# Table 1: ablation
amh grid --dataset eurosat --methods ablation --archs resnet18 --coresets 0.05

# Aggregate into mean ± std tables (final-epoch or best-validation checkpoint)
amh tables --runs results/runs --out results/tables --checkpoint final

# Regenerate the figure above from the published numbers
python scripts/plot_paper_results.py
```

Available methods: `amh`, `adamw`, `sgd_momentum`, `minibatch_bs{8,16,32,64,128}`, `vanilla_gd`,
and the ablations `amh_no_momentum`, `amh_no_adaptive`, `amh_no_leak`. Datasets download
automatically into `./data`.

## Repository layout

```
├── src/amh/
│   ├── optim.py        # the AMH optimizer (with ablation switches)
│   ├── methods.py      # registry of all compared optimizers, batch sizes and LR grids
│   ├── data.py         # EuroSAT / CIFAR-10 / BloodMNIST loaders, splits, coreset sampling
│   ├── models.py       # ResNet-18 / EfficientNet-B0 (from scratch)
│   ├── train.py        # training loop, full-batch GD via gradient accumulation, LR tuning
│   └── cli.py          # `amh run | grid | tables`
├── results/paper/      # published numbers, recovered and checked against the original logs
├── notebooks/original/ # the original experiment notebooks, archived unchanged
├── docs/REPRODUCIBILITY.md
├── paper/              # the paper (PDF)
├── scripts/            # figure generation
└── tests/              # unit tests (update rule, ablations, end-to-end smoke test)
```

## Development

```bash
pip install -e ".[experiments,dev]"
pytest -q
ruff check src tests scripts
```

## Limitations

These limitations are taken from the paper. EuroSAT and CIFAR-10 were evaluated with a single
seed. The study does not compare against RMSProp, AdaBelief, Lion, LARS or LAMB, and it has no
sensitivity analysis for ρ and no convergence guarantees. Treat small differences on single-seed
results with caution.

## Citation

```bibtex
@article{saleh2026amh,
  title  = {{AMH}: AdaGrad-Momentum Hybrid for Robust Training on Small Coresets},
  author = {Saleh, Saleh Abdillahi and Varakavi, Sri Advaita and Maulid, Umniya Bakari},
  year   = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
