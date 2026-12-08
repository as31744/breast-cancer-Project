"""Build a tiny fake BUSI tree on disk, so the data pipeline is tested without network.

Layout (``root/benign``, ``root/malignant``, ``root/normal``), 12 images per class, each with a
``_mask.png``; ``benign (3)`` has two masks. Extra files exercise every pipeline branch:

* ``benign (13).png``    byte copy of ``benign (1).png``                 -> exact duplicate
* ``malignant (13).png`` ``benign (2).png`` with one pixel changed       -> label conflict
* ``normal (13).png``    ``normal (1).png`` with one pixel changed       -> near-duplicate
* ``normal (14).png``    0 bytes                                         -> invalid
"""

from __future__ import annotations

import shutil
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

PER_CLASS = 12
SIZE = 64

EXPECTED = {
    "images_found": 3 * PER_CLASS + 4,
    "masks_skipped": 3 * PER_CLASS + 1,
    "invalid": 1,
    "exact_duplicates": 1,
    "near_duplicates": 1,
    "conflicts": 2,
    "final_counts": {"benign": PER_CLASS - 1, "malignant": PER_CLASS, "normal": PER_CLASS},
}


def _pattern(seed: int) -> np.ndarray:
    """A blocky random grey pattern (8x8 cells): distinct pHash per seed, stable under
    one-pixel edits."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)
    return np.kron(cells, np.ones((SIZE // 8, SIZE // 8), dtype=np.uint8))


def _save(pixels: np.ndarray, path: Path) -> None:
    Image.fromarray(pixels).save(path)


def _near_copy(source: Path, target: Path) -> None:
    pixels = np.array(Image.open(source).convert("L"))
    pixels[0, 0] = (int(pixels[0, 0]) + 1) % 256  # different bytes, same picture
    _save(pixels, target)
    same_phash = imagehash.phash(Image.open(source).convert("L")) == imagehash.phash(
        Image.open(target).convert("L")
    )
    assert same_phash, "fixture bug: near-copy must keep the pHash"


def build_fake_busi(root: Path) -> Path:
    """Create the fake tree under ``root`` and return ``root``."""
    seed = 0
    for true_class in ("benign", "malignant", "normal"):
        folder = root / true_class
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(1, PER_CLASS + 1):
            seed += 1
            _save(_pattern(seed), folder / f"{true_class} ({i}).png")
            mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
            mask[20:40, 20:40] = 255
            _save(mask, folder / f"{true_class} ({i})_mask.png")
    second_mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    _save(second_mask, root / "benign" / "benign (3)_mask_1.png")

    shutil.copyfile(root / "benign" / "benign (1).png", root / "benign" / "benign (13).png")
    _near_copy(root / "benign" / "benign (2).png", root / "malignant" / "malignant (13).png")
    _near_copy(root / "normal" / "normal (1).png", root / "normal" / "normal (13).png")
    (root / "normal" / "normal (14).png").write_bytes(b"")
    return root
