"""Model factory. All models are trained from scratch (``weights=None``) to isolate optimizer effects."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import efficientnet_b0, resnet18

__all__ = ["ARCHITECTURES", "build_model"]

ARCHITECTURES = ("resnet18", "efficientnet_b0")


def build_model(arch: str, num_classes: int) -> nn.Module:
    """Return a randomly initialised torchvision model with a ``num_classes``-way head."""
    if arch == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture {arch!r}; choose from {ARCHITECTURES}")
    return model
