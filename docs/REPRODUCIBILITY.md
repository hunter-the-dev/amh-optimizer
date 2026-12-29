# Reproducibility notes

This document records **exactly how the published numbers were produced**, where the original
experiment code differs from the description in the paper, and how the clean re-implementation in
`src/amh/` relates to both. It was written by auditing the archived notebooks in
[`notebooks/original/`](../notebooks/original/) line by line.

## 1. Where each published number comes from

| Paper artefact | Source notebook | Recovered data in this repo | Verified |
|---|---|---|---|
| Table 2, BloodMNIST column | `bloodmnist_amh_and_baselines.ipynb` | `results/paper/bloodmnist_per_seed.csv` (seed 42 rows) | ✅ all 49 values match |
| Table 2, CIFAR-10 column | `cifar10_amh_and_baselines.ipynb` | `results/paper/cifar10_seed42.csv` | ✅ all 49 values match |
| Table 2, EuroSAT column | `eurosat_amh.ipynb`, `eurosat_baselines.ipynb` | transcribed from the paper only | ⚠️ the notebooks were run on Kaggle and their result CSVs / outputs were not archived |
| Table 3 (BloodMNIST mean ± std) | `bloodmnist_amh_and_baselines.ipynb` | `results/paper/table3_bloodmnist_mean_std.csv` (recomputed from per-seed values) | ✅ all 52 values match |
| Table 1 (ablation) | — | `results/paper/table1_ablation.csv` (transcribed) | ⚠️ no ablation code is present in the archived notebooks |

The per-seed values were extracted from the logged notebook outputs, then checked
automatically against the paper's tables. Two extra runs appear in the logs but not in the paper:
CIFAR-10 / EfficientNet-B0 / Vanilla GD (10.63 %) and BloodMNIST / EfficientNet-B0 / Vanilla GD at
100 % seed 42 (91.52 %, included in Table 3's mean but not in Table 2).

## 2. Protocol actually used, per dataset

| Setting | Paper (Sec. 2.4, 3) | EuroSAT notebooks | CIFAR-10 notebook | BloodMNIST notebook |
|---|---|---|---|---|
| AMH ρ | 0.995 | 0.995 | **0.99** | **0.99** |
| AMH batch size | 32 | 32 | **64** | **64** |
| SGD+Momentum / Adam batch size | not stated | 32 | 64 | 64 |
| Adaptive baseline | AdamW (wd 1e-4) | AdamW (wd 1e-4) | **Adam, no weight decay** | **Adam, no weight decay** |
| AMH LR grid | {1e-4, 5e-4, 1e-3} | {1e-4, 5e-4, 1e-3} | **{1e-3, 1e-2, 1e-1}** | **{1e-3, 1e-2, 1e-1}** |
| LR selection criterion | validation acc. after 5 epochs | best validation acc. (30 epochs), per config | **test acc. after 30 epochs** | **test acc. after 30 epochs** |
| LR selection scope | per optimizer | per (model, coreset, optimizer, batch size) | once on ResNet-18 / 100 %, reused everywhere | once on ResNet-18 / 100 %, reused everywhere |
| Mini-batch GD LR | tuned | tuned per batch size | **reuses SGD+Momentum LR (0.01)** | **reuses SGD+Momentum LR (0.01)** |
| Reported checkpoint | not stated | **best-validation epoch** | final epoch | final epoch |
| Split | 80 / 10 / 10 | 80 / 10 / 10 random | 45k / 5k stratified + official 10k test | **official MedMNIST split** (11,959 / 1,712 / 3,421) |
| Augmentation | not stated | none | random crop (pad 4) + h-flip | h-flip |
| Normalisation | not stated | ImageNet mean/std | CIFAR-10 mean/std | 0.5 / 0.5 |
| Vanilla GD | full batch, 100 % only | true full batch, ResNet-18 only | full batch via gradient accumulation (chunks of 256) | ResNet-18: true full batch. **EfficientNet-B0: batch capped at 512, all three coresets** (so it is not full-batch GD) |
| Seeds | 42 (EuroSAT, CIFAR-10); "multiple" (BloodMNIST) | 42 | 42 | 42, 123, 7 (std = population std, ddof = 0) |

Other factual corrections to the paper text:

* BloodMNIST images are **natively RGB**; no grayscale-to-3-channel replication was needed or performed.
  They were loaded at the 28×28 MedMNIST size and bilinearly upsampled to 32×32.
* "w/o Leak (ρ = 1)" cannot literally be ρ = 1 in Eq. (1): with `1 − ρ = 0` the accumulator stays at
  zero and the update divides by ε. The non-leaky variant has to be classical AdaGrad
  (`v_t = v_{t−1} + g_t²`), which is how `AMH(accumulator="sum")` implements it.
* Weight decay in AMH is **coupled L2** (added to the gradient *before* the accumulator and
  normalisation), not decoupled as in AdamW.
* The CIFAR-10 and BloodMNIST LR searches selected on the **test** set. Their Table 2 / 3 numbers
  are therefore slightly optimistic for every optimizer, AMH included, and are best treated as
  upper bounds.
* `eurosat_amh.ipynb` also contains an abandoned prototype ("EchoGD", an entropy-weighted replay
  loss on AdamW). It is not part of the paper.

## 3. The clean re-implementation (`src/amh/`)

`amh grid` follows the protocol **as the paper describes it**, the same way for every dataset:

* AMH: ρ = 0.995, β = 0.9, ε = 1e-8, coupled wd = 1e-4, batch size 32, LR grid {1e-4, 5e-4, 1e-3}.
* AdamW (wd 1e-4) and SGD+Momentum (β = 0.9, wd 1e-4) at batch 32, and plain mini-batch SGD at
  batch {8, 16, 32, 64, 128}, all with the LR grid {1e-3, 1e-2, 1e-1}.
* Vanilla GD: one exact full-batch step per epoch via gradient accumulation, LR grid {1e-2, 1e-1, 1},
  100 % coreset only.
* LR tuning: a separate 5-epoch run per (architecture, coreset, method). The pick is by
  **validation** accuracy, and the test set is never seen. Selected LRs are cached in
  `results/runs/<dataset>/selected_lrs.json`.
* Every run records test accuracy at **both** the final epoch and the best-validation epoch.
  `amh tables --checkpoint {final,best_val}` picks which one to tabulate.
* Dataset splits, normalisation and augmentation follow what each original notebook did (table above).
  Changing them would make the data, not the optimizer, the source of any difference.

Because of the differences in Section 2, a fresh `amh grid` run will **not** reproduce the
CIFAR-10 and BloodMNIST numbers digit-for-digit. It reproduces the experiment as specified in
the paper. To match the original CIFAR-10 / BloodMNIST setup more closely, override the relevant
settings, e.g. `amh run --method amh --batch-size 64 ...`. (ρ and the Adam variant are fixed in
`src/amh/methods.py`.)

## 4. Compute

The original runs used a single consumer GPU (BloodMNIST, local) and Kaggle GPUs (EuroSAT,
CIFAR-10). A 30-epoch ResNet-18 run on the full CIFAR-10 split takes roughly 15 minutes on a T4-class
GPU, and the full Table 2 grid for one dataset is on the order of a GPU-day.
