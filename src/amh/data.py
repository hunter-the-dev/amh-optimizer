"""Datasets, splits and coreset sampling.

Every dataset is resized to 32x32. Splits follow what the original experiments actually used
(see ``docs/REPRODUCIBILITY.md``):

* **EuroSAT**: random 80/10/10 split of the full 27,000 images (``torch.Generator`` seeded with 42).
* **CIFAR-10**: official 10k test set; a class-stratified 10% of the 50k training images is held
  out for validation (45,000 / 5,000 / 10,000).
* **BloodMNIST**: the official MedMNIST v2 train/val/test splits (11,959 / 1,712 / 3,421),
  loaded at 28x28 and bilinearly resized to 32x32. Images are natively RGB.

Coresets are uniform random subsets of the training split drawn with
``numpy.random.default_rng(42)``, so every optimizer sees exactly the same samples at each fraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset, Subset, random_split

__all__ = ["DATASETS", "DataSplits", "load_dataset", "make_coreset"]

IMAGE_SIZE = 32
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CIFAR10_MEAN, CIFAR10_STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
HALF = (0.5, 0.5, 0.5)

DATASETS = ("eurosat", "cifar10", "bloodmnist")


@dataclass
class DataSplits:
    train: Dataset
    val: Dataset
    test: Dataset
    num_classes: int


class _SqueezeLabels(Dataset):
    """MedMNIST returns labels with shape (1,); flatten them to plain ints."""

    def __init__(self, ds: Dataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, int(np.asarray(y).reshape(-1)[0])


def _eurosat(root: Path, split_seed: int) -> DataSplits:
    from torchvision.datasets import EuroSAT

    tf = T.Compose([T.Resize((IMAGE_SIZE, IMAGE_SIZE)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    full = EuroSAT(root=str(root), download=True, transform=tf)
    n = len(full)
    n_train, n_val = int(0.8 * n), int(0.1 * n)
    train, val, test = random_split(
        full, [n_train, n_val, n - n_train - n_val], generator=torch.Generator().manual_seed(split_seed)
    )
    return DataSplits(train, val, test, num_classes=10)


def _cifar10(root: Path, split_seed: int) -> DataSplits:
    from torchvision.datasets import CIFAR10

    tf_train = T.Compose(
        [T.RandomHorizontalFlip(), T.RandomCrop(32, padding=4), T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    tf_eval = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    train_aug = CIFAR10(root=str(root), train=True, download=True, transform=tf_train)
    train_eval = CIFAR10(root=str(root), train=True, download=True, transform=tf_eval)
    test = CIFAR10(root=str(root), train=False, download=True, transform=tf_eval)

    rng = np.random.default_rng(split_seed)
    labels = np.asarray(train_aug.targets)
    val_idx, train_idx = [], []
    for c in range(10):
        cls_idx = np.where(labels == c)[0]
        chosen = rng.choice(cls_idx, size=max(1, int(len(cls_idx) * 0.10)), replace=False)
        val_idx.extend(chosen.tolist())
        train_idx.extend(np.setdiff1d(cls_idx, chosen).tolist())
    return DataSplits(Subset(train_aug, sorted(train_idx)), Subset(train_eval, sorted(val_idx)), test, num_classes=10)


def _bloodmnist(root: Path, split_seed: int) -> DataSplits:  # noqa: ARG001 - official splits
    from medmnist import BloodMNIST

    resize = T.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=T.InterpolationMode.BILINEAR)
    tf_train = T.Compose([resize, T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(HALF, HALF)])
    tf_eval = T.Compose([resize, T.ToTensor(), T.Normalize(HALF, HALF)])
    root.mkdir(parents=True, exist_ok=True)
    kw = dict(download=True, size=28, root=str(root))
    return DataSplits(
        _SqueezeLabels(BloodMNIST(split="train", transform=tf_train, **kw)),
        _SqueezeLabels(BloodMNIST(split="val", transform=tf_eval, **kw)),
        _SqueezeLabels(BloodMNIST(split="test", transform=tf_eval, **kw)),
        num_classes=8,
    )


_LOADERS = {"eurosat": _eurosat, "cifar10": _cifar10, "bloodmnist": _bloodmnist}


def load_dataset(name: str, root: str | Path = "data", split_seed: int = 42) -> DataSplits:
    """Load ``name`` (one of :data:`DATASETS`) and return its train/val/test splits."""
    name = name.lower()
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")
    return _LOADERS[name](Path(root) / name, split_seed)


def make_coreset(dataset: Dataset, fraction: float, seed: int = 42) -> Dataset:
    """Uniform random coreset of ``fraction`` of ``dataset`` (without replacement, fixed seed)."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1.0:
        return dataset
    n = len(dataset)
    k = max(1, int(n * fraction))
    idx = np.random.default_rng(seed).choice(n, size=k, replace=False)
    return Subset(dataset, idx.tolist())
