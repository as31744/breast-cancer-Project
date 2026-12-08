"""Classification metrics as small pure functions.

Conventions (positive class = 1 = "Po"):

* recall    = TP / (TP + FN)  -> share of cancers that were found (primary KPI)
* precision = TP / (TP + FP)  -> share of "Po" answers that were right
* accuracy  = (TP + TN) / N
* F1        = 2 TP / (2 TP + FP + FN)
* A metric whose denominator is 0 is ``None`` ("not measurable"), never a made-up number.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfusionCounts:
    """2x2 confusion matrix as named counts."""

    tn: int
    fp: int
    fn: int
    tp: int

    def as_matrix(self) -> list[list[int]]:
        """``[[TN, FP], [FN, TP]]`` (rows = truth 0/1, columns = prediction 0/1)."""
        return [[self.tn, self.fp], [self.fn, self.tp]]


@dataclass(frozen=True)
class BinaryMetrics:
    """All metrics of one evaluation."""

    n: int
    confusion: ConfusionCounts
    recall: float | None
    precision: float | None
    accuracy: float | None
    f1: float | None
    auc: float | None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def confusion_counts(y_true: Sequence[int], y_pred: Sequence[int]) -> ConfusionCounts:
    """Count TN, FP, FN, TP. Both sequences must contain only 0 and 1."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    truth = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if not set(np.unique(np.concatenate([truth, pred]))) <= {0, 1}:
        raise ValueError("labels must be 0 or 1")
    return ConfusionCounts(
        tn=int(np.sum((truth == 0) & (pred == 0))),
        fp=int(np.sum((truth == 0) & (pred == 1))),
        fn=int(np.sum((truth == 1) & (pred == 0))),
        tp=int(np.sum((truth == 1) & (pred == 1))),
    )


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float | None:
    """ROC-AUC of a score (higher = more likely "Po"); ``None`` if only one class is present."""
    truth = np.asarray(y_true, dtype=int)
    if len(np.unique(truth)) < 2:
        return None
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(truth, np.asarray(scores, dtype=float)))


def binary_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], scores: Sequence[float] | None = None
) -> BinaryMetrics:
    """Metrics from hard predictions (and optionally a score for AUC)."""
    counts = confusion_counts(y_true, y_pred)
    n = len(y_true)
    return BinaryMetrics(
        n=n,
        confusion=counts,
        recall=_ratio(counts.tp, counts.tp + counts.fn),
        precision=_ratio(counts.tp, counts.tp + counts.fp),
        accuracy=_ratio(counts.tp + counts.tn, n),
        f1=_ratio(2 * counts.tp, 2 * counts.tp + counts.fp + counts.fn),
        auc=roc_auc(y_true, scores) if scores is not None else None,
    )


def metrics_from_probabilities(
    y_true: Sequence[int], probabilities: Sequence[float], threshold: float = 0.5
) -> BinaryMetrics:
    """Metrics for a model: predict "Po" when probability >= threshold; AUC from probabilities."""
    y_pred = [1 if p >= threshold else 0 for p in probabilities]
    return binary_metrics(y_true, y_pred, scores=probabilities)


def uncertain_rate(probabilities: Sequence[float], t_low: float, t_high: float) -> float | None:
    """Share of images with t_low < p < t_high (triaged "uncertain")."""
    if len(probabilities) == 0:
        return None
    probs = np.asarray(probabilities, dtype=float)
    return float(np.mean((probs > t_low) & (probs < t_high)))
