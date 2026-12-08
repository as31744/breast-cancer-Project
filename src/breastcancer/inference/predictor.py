"""The AI part at inference time.

``Predictor`` loads a trained model (ResNet-101 or ViT-B/16) from a checkpoint once and turns
an image into a probability of "Po". That probability is the only thing the AI produces; the
decision Po / Jo / I paqartë is made by the deterministic rule in ``inference/triage.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from breastcancer.data.transforms import build_transforms
from breastcancer.device import get_device
from breastcancer.inference.triage import TriageLabel, triage
from breastcancer.training.checkpoint import load_model


@dataclass(frozen=True)
class Prediction:
    """Result of one image."""

    probability: float  # P("Po"), from the model (AI)
    triage: TriageLabel  # from the threshold rule (software)
    latency_ms: int
    t_low: float
    t_high: float
    model_name: str


class Predictor:
    """Wraps a trained model plus the thresholds tuned for it on the validation split."""

    def __init__(self, model: nn.Module, metadata: dict[str, Any], device: torch.device) -> None:
        self.model = model.to(device).eval()
        self.metadata = metadata
        self.device = device
        thresholds = metadata.get("thresholds") or {}
        self.t_low = float(thresholds.get("t_low", 0.35))
        self.t_high = float(thresholds.get("t_high", 0.65))
        self.img_size = int(metadata.get("img_size", 224))
        self.transform = build_transforms(self.img_size, train=False)

    @classmethod
    def from_checkpoint(cls, path: Path, device_name: str | None = "cpu") -> Predictor:
        """Load model + metadata (model name, thresholds, image size) from a checkpoint."""
        device = get_device(device_name)
        model, metadata = load_model(path, device)
        return cls(model, metadata, device)

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "unknown"))

    @property
    def run_id(self) -> str | None:
        value = self.metadata.get("run_id")
        return None if value is None else str(value)

    @property
    def is_smoke(self) -> bool:
        return bool(self.metadata.get("smoke", False))

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        tensor: torch.Tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        return tensor.to(self.device)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Prediction:
        """Probability of "Po" for one image, its triage and the time it took."""
        start = time.perf_counter()
        logit = self.model(self._tensor(image))[0, 0]
        probability = float(torch.sigmoid(logit).item())
        latency_ms = int(round((time.perf_counter() - start) * 1000))
        return Prediction(
            probability=probability,
            triage=triage(probability, self.t_low, self.t_high),
            latency_ms=latency_ms,
            t_low=self.t_low,
            t_high=self.t_high,
            model_name=self.model_name,
        )

    def gradcam(self, image: Image.Image) -> np.ndarray | None:
        """Grad-CAM heat map (ResNet-101 only; ``None`` for other models)."""
        if self.model_name != "resnet101":
            return None
        from breastcancer.evaluation.gradcam import resnet_gradcam

        return resnet_gradcam(self.model)(self._tensor(image))
