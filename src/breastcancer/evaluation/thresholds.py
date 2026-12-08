"""Tune the triage thresholds (T_LOW, T_HIGH) on the **validation** split only.

1. ``T_LOW``: the largest threshold (searched in steps of 0.01) such that at least 85 % of the
   cancer images have ``p > T_LOW``. So at most 15 % of cancers can be sent to "Jo".
2. ``T_HIGH``: a threshold above ``T_LOW`` such that the share of *all* images with
   ``T_LOW < p < T_HIGH`` ("I paqartë") is at most 20 %.

   The task text says "the smallest such value". The uncertain share only grows as T_HIGH
   grows, so the smallest value is always ``T_LOW + 0.01``: the uncertain band would be
   almost empty and the "I paqartë" answer would hardly ever appear. We therefore take the
   **largest** value that keeps the uncertain share within the 20 % budget (the widest band
   allowed), so borderline cases go to the doctor. ``band="narrowest"`` gives the literal
   reading. This deviation is recorded in docs/PROGRESS.md.
3. If no pair satisfies both rules, return the defaults (0.35, 0.65) and say why.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from breastcancer.logging_utils import get_logger

log = get_logger(__name__)

DEFAULT_THRESHOLDS = (0.35, 0.65)


@dataclass(frozen=True)
class ThresholdChoice:
    """Chosen thresholds plus what they achieve on the validation split."""

    t_low: float
    t_high: float
    tuned: bool  # False when the defaults were used
    recall_not_sent_to_no: float | None  # share of cancers with p > T_LOW
    uncertain_rate: float | None
    message: str


def _grid(step: float) -> np.ndarray:
    return np.round(np.arange(0.0, 1.0, step), 6)


def tune_thresholds(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    recall_target: float = 0.85,
    max_uncertain: float = 0.20,
    default: tuple[float, float] = DEFAULT_THRESHOLDS,
    step: float = 0.01,
    band: Literal["widest", "narrowest"] = "widest",
) -> ThresholdChoice:
    """Choose (T_LOW, T_HIGH) from validation labels and probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(p) == 0:
        raise ValueError("y_true and probabilities must be non-empty and of equal length")

    def fallback(reason: str) -> ThresholdChoice:
        log.warning("Threshold tuning failed (%s); using defaults %s", reason, default)
        t_low, t_high = default
        positives = p[y == 1]
        recall = float(np.mean(positives > t_low)) if len(positives) else None
        uncertain = float(np.mean((p > t_low) & (p < t_high)))
        return ThresholdChoice(t_low, t_high, False, recall, uncertain, reason)

    positives = p[y == 1]
    if len(positives) == 0:
        return fallback("no cancer images in the validation split, recall cannot be checked")

    grid = _grid(step)
    low_ok = [float(t) for t in grid if np.mean(positives > t) >= recall_target]
    if not low_ok:
        return fallback(f"no T_LOW keeps {recall_target:.0%} of cancers above it")
    t_low = max(low_ok)

    high_ok = [
        float(t) for t in grid if t > t_low and np.mean((p > t_low) & (p < t)) <= max_uncertain
    ]
    if not high_ok:
        return fallback(
            f"with T_LOW = {t_low:.2f} every T_HIGH leaves more than {max_uncertain:.0%} "
            "of the images uncertain"
        )
    t_high = max(high_ok) if band == "widest" else min(high_ok)

    recall = float(np.mean(positives > t_low))
    uncertain = float(np.mean((p > t_low) & (p < t_high)))
    return ThresholdChoice(
        t_low=t_low,
        t_high=t_high,
        tuned=True,
        recall_not_sent_to_no=recall,
        uncertain_rate=uncertain,
        message=(
            f"T_LOW = {t_low:.2f} keeps {recall:.1%} of cancers out of 'Jo'; "
            f"T_HIGH = {t_high:.2f} gives {uncertain:.1%} uncertain"
        ),
    )
