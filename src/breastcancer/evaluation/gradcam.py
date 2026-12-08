"""Grad-CAM for ResNet-101: *where* in the image did the model look?

Idea (Selvaraju et al., 2017), in four steps:

1. run the image forward and keep the feature maps of the last convolutional block
   (``layer4``: 2048 maps of 7x7 for a 224x224 input);
2. backpropagate the "Po" logit to those maps to get one gradient per map position;
3. weight each map by its average gradient (how much it pushes towards "Po") and add them up;
4. keep only positive evidence (ReLU), upscale to the image size and scale to [0, 1].

Explanations are a *help* for the radiologist, not proof: a hot region shows what influenced
the score, not that it is the lesion. ``mask_overlap`` measures that against the BUSI mask.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 (conventional alias)
from PIL import Image
from torch import nn

OVERLAY_COLOR = np.array([244, 114, 48], dtype=np.float32)  # orange, one hue (no rainbow)


class GradCAM:
    """Grad-CAM on one target layer (for ResNet: ``model.layer4``)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer

    def __call__(self, image: torch.Tensor) -> np.ndarray:
        """Heat map for one image tensor of shape ``(1, 3, H, W)``: ``(H, W)`` in [0, 1]."""
        if image.dim() != 4 or image.shape[0] != 1:
            raise ValueError("expected one image of shape (1, 3, H, W)")
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def keep(_module: nn.Module, _inputs: object, output: torch.Tensor) -> None:
            activations.append(output)
            output.register_hook(lambda grad: gradients.append(grad))  # type: ignore[no-untyped-call]

        handle = self.target_layer.register_forward_hook(keep)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                logit = self.model(image)[0, 0]  # step 1: forward ("Po" logit)
                logit.backward()  # step 2: gradients of the logit
        finally:
            handle.remove()
            self.model.train(was_training)

        maps, grads = activations[0].detach(), gradients[0].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)  # step 3: one weight per map
        cam = F.relu((weights * maps).sum(dim=1, keepdim=True))  # step 4: positive evidence
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        heat: np.ndarray = cam[0, 0].cpu().numpy().astype(np.float32)
        span = float(heat.max() - heat.min())
        if span <= 1e-12:  # no positive evidence anywhere
            return np.zeros(heat.shape, dtype=np.float32)
        scaled: np.ndarray = (heat - heat.min()) / span
        return scaled


def resnet_gradcam(model: nn.Module) -> GradCAM:
    """Grad-CAM on ``layer4`` of a torchvision ResNet."""
    layer = getattr(model, "layer4", None)
    if not isinstance(layer, nn.Module):
        raise ValueError("Grad-CAM is implemented for ResNet models (they have `layer4`)")
    return GradCAM(model, layer)


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.6) -> Image.Image:
    """Blend the heat map over the image in orange: hotter = more orange."""
    base = np.asarray(image.convert("RGB").resize(heatmap.shape[::-1]), dtype=np.float32)
    weight = (alpha * np.clip(heatmap, 0, 1))[..., None]
    blended = base * (1 - weight) + OVERLAY_COLOR * weight
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def mask_overlap(heatmap: np.ndarray, mask: np.ndarray, top_fraction: float = 0.2) -> float | None:
    """IoU between the hottest ``top_fraction`` of pixels and the tumour mask.

    ``mask`` is resized to the heat map if needed. Returns ``None`` for an empty mask.
    """
    if mask.shape != heatmap.shape:
        resized = Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(
            heatmap.shape[::-1], Image.Resampling.NEAREST
        )
        mask = np.asarray(resized)
    lesion = mask > 0
    if not lesion.any():
        return None
    cutoff = np.quantile(heatmap, 1 - top_fraction)
    hot = heatmap >= cutoff
    union = np.logical_or(hot, lesion).sum()
    return float(np.logical_and(hot, lesion).sum() / union) if union else None
