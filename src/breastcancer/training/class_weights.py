"""Class weights against class imbalance (there are fewer "Po" than "Jo" images)."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def class_weights(labels: Sequence[int]) -> torch.Tensor:
    """Weight per class ``w_c = n / (2 * n_c)`` computed on the **train** split.

    A balanced split gives ``[1.0, 1.0]``; the rarer class gets a weight above 1.
    Returns ``tensor([w0, w1])``.
    """
    n = len(labels)
    counts = [sum(1 for y in labels if y == c) for c in (0, 1)]
    if n == 0 or 0 in counts:
        raise ValueError(f"both classes must be present to compute weights, got counts {counts}")
    return torch.tensor([n / (2 * count) for count in counts], dtype=torch.float32)


def positive_weight(weights: torch.Tensor) -> torch.Tensor:
    """``pos_weight = w1 / w0`` for ``BCEWithLogitsLoss`` (as a 1-element tensor)."""
    return (weights[1] / weights[0]).reshape(1)
