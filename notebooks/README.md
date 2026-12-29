# Original experiment notebooks

The notebooks in `original/` are the experiment code that produced the published results.
They are archived **unchanged**, with their outputs, as the provenance record for the paper.
Only the filenames were changed:

| File | Original name | Contents |
|---|---|---|
| `bloodmnist_amh_and_baselines.ipynb` | `AMH_BloodMNIST.ipynb` | All optimizers, both architectures, 3 seeds (Table 2 BloodMNIST column, Table 3) |
| `cifar10_amh_and_baselines.ipynb` | `AMH_CIFAR-!0.ipynb` | All optimizers, both architectures, seed 42 (Table 2 CIFAR-10 column) |
| `eurosat_baselines.ipynb` | `nlp-assignment-eurograd.ipynb` | AdamW / SGD+M / mini-batch / vanilla GD LR grids on EuroSAT (Kaggle) |
| `eurosat_amh.ipynb` | `novel-grad-eurosat.ipynb` | AMH LR grid on EuroSAT (Kaggle), plus an unused "EchoGD" prototype |

These notebooks are self-contained scripts that were run on different machines, and they use
slightly different protocols. [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) lists every
difference. For new experiments use the `amh` package and CLI instead. It implements one consistent
protocol for all three datasets.
