"""Image transforms for the models (deterministic software, not AI).

Both models are pre-trained on ImageNet, so images are normalised with the ImageNet mean and
standard deviation. Greyscale ultrasound images are converted to 3-channel RGB by the dataset.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

Transform = Callable[[Image.Image], torch.Tensor]


def build_transforms(img_size: int = 224, train: bool = False) -> Transform:
    """Train: resize, random flip, small random rotation, tensor, normalise.
    Eval: resize, tensor, normalise (no randomness)."""
    from torchvision import transforms as T  # noqa: N812 (conventional alias)

    steps: list[object] = [T.Resize((img_size, img_size))]
    if train:
        # Light augmentation: a lesion is still a lesion when mirrored or slightly rotated.
        steps += [T.RandomHorizontalFlip(), T.RandomRotation(10)]
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    transform: Transform = T.Compose(steps)
    return transform
