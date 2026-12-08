"""Model factory: the two AI models of the project.

Both are pre-trained on ImageNet (transfer learning) and get a new head with **one output**
(a logit). ``sigmoid(logit)`` is the probability that the image shows signs of cancer ("Po").
"""

from __future__ import annotations

from typing import Literal, get_args

from torch import nn

ModelName = Literal["resnet101", "vit_b16"]
MODEL_NAMES: tuple[str, ...] = get_args(ModelName)


def build_model(name: ModelName, pretrained: bool = True) -> nn.Module:
    """Build ResNet-101 or ViT-B/16 with a 1-logit binary head.

    Args:
        name: ``"resnet101"`` or ``"vit_b16"``.
        pretrained: load ImageNet weights (downloads them once). ``False`` gives random
            weights without any download (used by tests and smoke runs).
    """
    from torchvision import models

    if name == "resnet101":
        weights = models.ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet101(weights=weights)
        # Replace the 1000-class ImageNet layer by a single output.
        net.fc = nn.Linear(net.fc.in_features, 1)
    elif name == "vit_b16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.vit_b_16(weights=weights)
        net.heads.head = nn.Linear(net.heads.head.in_features, 1)
    else:
        raise ValueError(f"unknown model {name!r}; choose one of {MODEL_NAMES}")
    model: nn.Module = net
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of (trainable) parameters, e.g. about 42.5 M for ResNet-101."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
