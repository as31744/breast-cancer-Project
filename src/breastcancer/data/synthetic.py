"""Deterministic synthetic ultrasound-like images.

Why: the non-AI baseline must be checkable by hand, and the whole pipeline (training,
evaluation, app) must run even when the real BUSI data is not available.

36 grey 128x128 PNGs, 12 per class:

* ``normal``    - noisy background only (mean 150, sd 12)
* ``benign``    - a smooth dark ellipse (lesion mean 30, sd 8)
* ``malignant`` - a spiculated dark shape r(theta) = r0 + amp * cos(n * theta + phi)

Per class the first 8 images are ``train``, the next 2 ``val`` and the last 2 ``test``.
"""

from __future__ import annotations

import csv
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 128
CLASSES = ("normal", "benign", "malignant")
IMAGES_PER_CLASS = 12
SPLITS_PER_CLASS = ["train"] * 8 + ["val"] * 2 + ["test"] * 2
BACKGROUND_MEAN, BACKGROUND_SD = 150.0, 12.0
LESION_MEAN, LESION_SD = 30.0, 8.0
LESION_GREY = 30  # grey value of the hand-made test-case shapes
METADATA_FILE = "metadata.csv"
METADATA_COLUMNS = ["image_id", "file_name", "true_class", "label", "split", "generator"]


@dataclass(frozen=True)
class SyntheticRecord:
    """One row of ``metadata.csv``."""

    image_id: str
    file_name: str
    true_class: str
    label: int
    split: str
    generator: str


def _pixel_grid() -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    return xs.astype(float), ys.astype(float)


def _ellipse_mask(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Smooth, regular lesion (benign-looking)."""
    a = rng.uniform(16, 24)  # semi-axis 1 (px)
    b = rng.uniform(11, 17)  # semi-axis 2 (px)
    angle = rng.uniform(0, np.pi)
    cx, cy = 64 + rng.uniform(-8, 8), 64 + rng.uniform(-8, 8)
    xs, ys = _pixel_grid()
    dx, dy = xs - cx, ys - cy
    # Rotate the coordinates so the ellipse can point in any direction.
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)
    mask = (u / a) ** 2 + (v / b) ** 2 <= 1.0
    return mask, f"ellipse(a={a:.1f},b={b:.1f},angle={angle:.2f})"


def _spiculated_mask(rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Star-like lesion with spikes (malignant-looking): r(theta) = r0 + amp*cos(n*theta+phi)."""
    r0 = rng.uniform(14, 18)
    amp = rng.uniform(6, 9)
    n = int(rng.integers(7, 12))  # 7..11 spikes
    phi = rng.uniform(0, 2 * np.pi)
    cx, cy = 64 + rng.uniform(-8, 8), 64 + rng.uniform(-8, 8)
    xs, ys = _pixel_grid()
    dx, dy = xs - cx, ys - cy
    radius = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)
    mask = radius <= r0 + amp * np.cos(n * theta + phi)
    return mask, f"spiculated(r0={r0:.1f},amp={amp:.1f},n={n},phi={phi:.2f})"


def _make_image(true_class: str, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    image = rng.normal(BACKGROUND_MEAN, BACKGROUND_SD, size=(IMAGE_SIZE, IMAGE_SIZE))
    if true_class == "normal":
        generator = f"background(mean={BACKGROUND_MEAN:.0f},sd={BACKGROUND_SD:.0f})"
    else:
        mask, generator = _ellipse_mask(rng) if true_class == "benign" else _spiculated_mask(rng)
        lesion = rng.normal(LESION_MEAN, LESION_SD, size=(IMAGE_SIZE, IMAGE_SIZE))
        image = np.where(mask, lesion, image)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8), generator


def generate(out_dir: Path, seed: int = 42) -> list[SyntheticRecord]:
    """Write the 36 synthetic PNGs and ``metadata.csv`` into ``out_dir``.

    The same seed always gives the same images (``syn_0001`` .. ``syn_0036``):
    1-12 normal, 13-24 benign, 25-36 malignant.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    records: list[SyntheticRecord] = []
    index = 1
    for true_class in CLASSES:
        for position in range(IMAGES_PER_CLASS):
            pixels, generator = _make_image(true_class, rng)
            image_id = f"syn_{index:04d}"
            file_name = f"{image_id}.png"
            Image.fromarray(pixels).save(out_dir / file_name)
            records.append(
                SyntheticRecord(
                    image_id=image_id,
                    file_name=file_name,
                    true_class=true_class,
                    label=1 if true_class == "malignant" else 0,
                    split=SPLITS_PER_CLASS[position],
                    generator=generator,
                )
            )
            index += 1
    with (out_dir / METADATA_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))
    return records


def read_metadata(synthetic_dir: Path) -> list[SyntheticRecord]:
    """Read ``metadata.csv`` written by :func:`generate`."""
    with (synthetic_dir / METADATA_FILE).open(newline="", encoding="utf-8") as handle:
        return [
            SyntheticRecord(
                image_id=row["image_id"],
                file_name=row["file_name"],
                true_class=row["true_class"],
                label=int(row["label"]),
                split=row["split"],
                generator=row["generator"],
            )
            for row in csv.DictReader(handle)
        ]


def _blank() -> np.ndarray:
    return np.full((IMAGE_SIZE, IMAGE_SIZE), int(BACKGROUND_MEAN), dtype=np.uint8)


def _save(pixels: np.ndarray, path: Path) -> Path:
    Image.fromarray(pixels).save(path)
    return path


def generate_test_cases(out_dir: Path, synthetic_dir: Path | None = None) -> dict[str, Path]:
    """Write the hand-made Week-2 test inputs into ``out_dir``.

    ``syn_0025_copy.png`` is a byte copy of the first malignant synthetic image, taken from
    ``synthetic_dir`` (default: ``out_dir``); the synthetic set is generated there if missing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    synthetic_dir = synthetic_dir or out_dir
    if not (synthetic_dir / "syn_0025.png").exists():
        generate(synthetic_dir)

    paths: dict[str, Path] = {}

    empty = out_dir / "empty_file.png"
    empty.write_bytes(b"")  # 0 bytes: must be rejected as "empty file"
    paths["empty_file"] = empty

    paths["blank_no_lesion"] = _save(_blank(), out_dir / "blank_no_lesion.png")

    copy = out_dir / "syn_0025_copy.png"
    shutil.copyfile(synthetic_dir / "syn_0025.png", copy)
    paths["syn_0025_copy"] = copy

    square = _blank()
    square[59:69, 59:69] = LESION_GREY  # 10 x 10 -> A = 100, P = 36
    paths["square_10x10"] = _save(square, out_dir / "square_10x10.png")

    cross = _blank()
    cross[63:66, 49:79] = LESION_GREY  # horizontal bar 30 x 3
    cross[49:79, 63:66] = LESION_GREY  # vertical bar 3 x 30 -> A = 171, P = 112
    paths["cross_shape"] = _save(cross, out_dir / "cross_shape.png")

    line = _blank()
    line[64, 50:69] = LESION_GREY  # 1 x 19 line -> A = 19 < MIN_AREA
    paths["tiny_19px"] = _save(line, out_dir / "tiny_19px.png")

    block = _blank()
    block[62:66, 62:67] = LESION_GREY  # 4 x 5 block -> A = 20, P = 14
    paths["tiny_20px"] = _save(block, out_dir / "tiny_20px.png")

    return paths
