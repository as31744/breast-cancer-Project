"""Hand-crafted lesion features for the non-AI baseline.

Steps (all deterministic, checkable by hand):

1. load the image, convert to grey, resize to 128x128 with NEAREST (no new grey values);
2. lesion candidates = pixels darker than ``DARK_THRESHOLD`` (60);
3. keep only the largest 4-connected group of such pixels (the lesion);
4. A = number of lesion pixels;
5. P = lesion pixels that touch (up/down/left/right) a pixel outside the lesion;
6. irregularity = P^2 / (4 * pi * A); a perfect circle scores low, spiky shapes score high.
   It is ``None`` when A = 0 (no division by zero).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LesionFeatures:
    """Features of one image (also stored in table ``features``)."""

    lesion_area_px: int
    perimeter_px: int
    irregularity: float | None
    mean_intensity: float


def load_grey(source: Path | Image.Image, size: int = 128) -> np.ndarray:
    """Load an image as a ``size x size`` uint8 grey array (NEAREST resampling)."""
    if isinstance(source, Image.Image):
        image = source.convert("L")
    else:
        with Image.open(source) as opened:
            image = opened.convert("L")
    resized = image.resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8)


def dark_mask(grey: np.ndarray, dark_threshold: int) -> np.ndarray:
    """Boolean mask of lesion candidates: grey value strictly below the threshold."""
    return grey < dark_threshold


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a mask with only the largest 4-connected component of ``mask``.

    Plain breadth-first search (no scipy). Ties are broken by the component found first
    in row-major order, so the result is deterministic.
    """
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    for start_y in range(height):
        for start_x in range(width):
            if not mask[start_y, start_x] or visited[start_y, start_x]:
                continue
            component: list[tuple[int, int]] = []
            queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
            visited[start_y, start_x] = True
            while queue:
                y, x = queue.popleft()
                component.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    inside_image = 0 <= ny < height and 0 <= nx < width
                    if inside_image and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            if len(component) > len(best):
                best = component
    result = np.zeros_like(mask, dtype=bool)
    for y, x in best:
        result[y, x] = True
    return result


def perimeter(component: np.ndarray) -> int:
    """Count lesion pixels with at least one 4-neighbour outside the lesion.

    Pixels on the image border count as touching the outside.
    """
    padded = np.pad(component, 1, mode="constant", constant_values=False)
    centre = padded[1:-1, 1:-1]
    interior = (
        centre
        & padded[:-2, 1:-1]  # up
        & padded[2:, 1:-1]  # down
        & padded[1:-1, :-2]  # left
        & padded[1:-1, 2:]  # right
    )
    return int(np.count_nonzero(centre & ~interior))


def irregularity(area: int, perimeter_px: int) -> float | None:
    """P^2 / (4 * pi * A), or ``None`` when there is no lesion (A = 0)."""
    if area == 0:
        return None
    return perimeter_px**2 / (4 * math.pi * area)


def extract_features(
    source: Path | Image.Image, dark_threshold: int = 60, size: int = 128
) -> LesionFeatures:
    """Compute A, P, irregularity and mean grey value of one image."""
    grey = load_grey(source, size=size)
    lesion = largest_component(dark_mask(grey, dark_threshold))
    area = int(np.count_nonzero(lesion))
    perimeter_px = perimeter(lesion)
    return LesionFeatures(
        lesion_area_px=area,
        perimeter_px=perimeter_px,
        irregularity=irregularity(area, perimeter_px),
        mean_intensity=float(grey.mean()),
    )
