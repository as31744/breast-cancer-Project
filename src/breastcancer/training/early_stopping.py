"""Early stopping on the validation loss."""

from __future__ import annotations

import math


class EarlyStopping:
    """Stop when the validation loss has not improved for ``patience`` epochs in a row.

    Usage::

        stopper = EarlyStopping(patience=3)
        for epoch in ...:
            if stopper.step(val_loss, epoch):
                save the weights (this epoch is the best so far)
            if stopper.should_stop:
                break
    """

    def __init__(self, patience: int = 3, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.best_epoch = -1
        self.epochs_without_improvement = 0

    def step(self, val_loss: float, epoch: int) -> bool:
        """Record one epoch. Returns ``True`` if this epoch is a new best."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience
