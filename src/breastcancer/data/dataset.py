"""PyTorch dataset over the frozen BUSI split (or the synthetic fallback).

The test split is protected: building a test dataset requires ``allow_test=True``, which only
``bc evaluate --split test --final`` passes (CLAUDE.md §7.3).
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from breastcancer.config import PROJECT_ROOT, Settings, get_settings
from breastcancer.data.transforms import Transform, build_transforms

DataSource = Literal["busi", "synthetic"]


class LockedTestSplitError(PermissionError):
    """Raised when code tries to read the test split without the explicit final flag."""


@dataclass(frozen=True)
class SampleRecord:
    """One image of a split."""

    image_id: str
    path: Path
    label: int
    true_class: str
    split: str


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_records(source: DataSource, split: str, settings: Settings) -> list[SampleRecord]:
    """All records of one split, in file order."""
    if source == "busi":
        index = settings.splits_csv
        if not index.exists():
            raise FileNotFoundError(
                f"{index} not found: run `make data` first, or use `--source synthetic`."
            )
        with index.open(newline="", encoding="utf-8") as handle:
            return [
                SampleRecord(
                    image_id=row["image_id"],
                    path=_resolve(row["file_path"]),
                    label=int(row["label"]),
                    true_class=row["true_class"],
                    split=row["split"],
                )
                for row in csv.DictReader(handle)
                if row["split"] == split
            ]
    if source == "synthetic":
        from breastcancer.data.synthetic import METADATA_FILE, generate

        folder = settings.synthetic_dir
        if not (folder / METADATA_FILE).exists():
            generate(folder, seed=settings.seed)
        with (folder / METADATA_FILE).open(newline="", encoding="utf-8") as handle:
            return [
                SampleRecord(
                    image_id=row["image_id"],
                    path=folder / row["file_name"],
                    label=int(row["label"]),
                    true_class=row["true_class"],
                    split=row["split"],
                )
                for row in csv.DictReader(handle)
                if row["split"] == split
            ]
    raise ValueError(f"unknown source {source!r}: use 'busi' or 'synthetic'")


def subsample(records: list[SampleRecord], limit: int, seed: int) -> list[SampleRecord]:
    """Deterministic subset of ``limit`` records that keeps both classes when possible:
    shuffle each class with the seed, then take them alternately."""
    if limit >= len(records):
        return list(records)
    rng = random.Random(seed)
    by_label: dict[int, list[SampleRecord]] = {}
    for record in records:
        by_label.setdefault(record.label, []).append(record)
    for group in by_label.values():
        rng.shuffle(group)
    chosen: list[SampleRecord] = []
    while len(chosen) < limit:
        for label in sorted(by_label):
            if by_label[label] and len(chosen) < limit:
                chosen.append(by_label[label].pop())
    return chosen


class UltrasoundDataset(Dataset[tuple[torch.Tensor, int]]):
    """Returns ``(image_tensor, label)``: a ``(3, H, W)`` float tensor and 0/1."""

    def __init__(
        self,
        split: str,
        transform: Transform | None = None,
        limit: int | None = None,
        source: DataSource = "busi",
        settings: Settings | None = None,
        allow_test: bool = False,
    ) -> None:
        if split == "test" and not allow_test:
            raise LockedTestSplitError(
                "The test split is only used once, by `bc evaluate --split test --final`."
            )
        self.settings = settings or get_settings()
        self.split = split
        self.source = source
        self.transform = transform or build_transforms(self.settings.img_size, train=False)
        records = load_records(source, split, self.settings)
        if limit is not None:
            records = subsample(records, limit, self.settings.seed)
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.path) as image:
            rgb = image.convert("RGB")  # greyscale ultrasound -> 3 channels for ImageNet models
        return self.transform(rgb), record.label

    @property
    def labels(self) -> list[int]:
        return [record.label for record in self.records]


def make_loaders(
    batch_size: int,
    limit: int | None = None,
    source: DataSource = "busi",
    settings: Settings | None = None,
    num_workers: int = 0,
) -> tuple[DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]]]:
    """Train loader (shuffled, augmented) and val loader (fixed order, no augmentation)."""
    settings = settings or get_settings()
    train_set = UltrasoundDataset(
        "train", build_transforms(settings.img_size, train=True), limit, source, settings
    )
    val_set = UltrasoundDataset(
        "val", build_transforms(settings.img_size, train=False), limit, source, settings
    )
    generator = torch.Generator().manual_seed(settings.seed)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        generator=generator,
    )  # fmt: skip
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader
