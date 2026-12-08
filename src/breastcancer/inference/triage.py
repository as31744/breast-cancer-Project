"""Triage rule: turns a probability into Po / Jo / I paqartë.

This is ordinary deterministic software, **not AI**: two thresholds and a comparison.
The AI part (the model that produces ``p``) lives in ``inference/predictor.py``.

Rule (the same as in the slides)::

    p >= T_HIGH  -> "yes"        (Po - ka shenja kanceri)
    p <= T_LOW   -> "no"         (Jo - nuk ka shenja kanceri)
    otherwise    -> "uncertain"  (I paqartë - rishikim nga mjeku)
"""

from __future__ import annotations

from typing import Literal

TriageLabel = Literal["yes", "no", "uncertain"]


def triage(p: float, t_low: float, t_high: float) -> TriageLabel:
    """Apply the triage rule to one probability."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {p}")
    if not t_low < t_high:
        raise ValueError(f"t_low ({t_low}) must be smaller than t_high ({t_high})")
    if p >= t_high:
        return "yes"
    if p <= t_low:
        return "no"
    return "uncertain"
