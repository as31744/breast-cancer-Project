"""The two non-AI baselines. Nothing here is learned; every rule is written by hand.

* :class:`MajorityBaseline` always answers "Jo" (the most common class). It shows what
  accuracy you get *without looking at the image at all*.
* :class:`ShapeRuleBaseline` looks at the lesion shape: irregular (spiky) shapes -> "Po".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from breastcancer.baseline.features import LesionFeatures

BaselineTriage = Literal["yes", "no", "no_lesion"]


@dataclass(frozen=True)
class Decision:
    """A baseline decision with a human-readable reason."""

    predicted_label: int  # 1 = Po (signs of cancer), 0 = Jo
    triage: BaselineTriage
    reason: str
    score: float | None  # rule baseline: the irregularity value (None = no lesion)


class MajorityBaseline:
    """Always predicts 0 ("Jo")."""

    method: Literal["baseline_majority"] = "baseline_majority"

    def predict(self, features: LesionFeatures | None = None) -> Decision:
        """Ignore the image and answer "Jo"."""
        return Decision(
            predicted_label=0,
            triage="no",
            reason="majority baseline: always 'Jo' (the most common class), image not used",
            score=None,
        )


class ShapeRuleBaseline:
    """Irregularity rule.

    * lesion area < ``min_area`` -> "Jo", triage ``no_lesion``
    * irregularity >= ``irregularity_t`` -> "Po"
    * otherwise -> "Jo"
    """

    method: Literal["baseline_rule"] = "baseline_rule"

    def __init__(self, min_area: int = 20, irregularity_t: float = 1.60) -> None:
        self.min_area = min_area
        self.irregularity_t = irregularity_t

    def predict(self, features: LesionFeatures) -> Decision:
        """Apply the rule to the features of one image."""
        area = features.lesion_area_px
        value = features.irregularity
        if area < self.min_area or value is None:
            return Decision(
                predicted_label=0,
                triage="no_lesion",
                reason=f"lesion area {area} px < MIN_AREA {self.min_area} px -> no lesion -> Jo",
                score=value,
            )
        if value >= self.irregularity_t:
            return Decision(
                predicted_label=1,
                triage="yes",
                reason=f"irregularity {value:.3f} >= {self.irregularity_t:.2f} -> Po",
                score=value,
            )
        return Decision(
            predicted_label=0,
            triage="no",
            reason=f"irregularity {value:.3f} < {self.irregularity_t:.2f} -> Jo",
            score=value,
        )
