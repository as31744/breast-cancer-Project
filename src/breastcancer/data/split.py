"""Stratified, frozen train / val / test split of the ingested BUSI images.

* two stages with ``train_test_split`` (seed 42): train vs temp, then val vs test;
* stratified on the label, so every split has the same share of "Po" images;
* written to ``data/processed/splits.csv`` and copied into ``images.split``;
* if ``splits.csv`` already exists it is **reused** (frozen): the test set never changes
  between runs. ``--force`` regenerates it.
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from breastcancer.config import SplitConfig
from breastcancer.data.files import relative_to_root
from breastcancer.db.connection import transaction
from breastcancer.db.repository import list_images, update_image_split
from breastcancer.logging_utils import get_logger

log = get_logger(__name__)

SPLITS_COLUMNS = ["image_id", "file_path", "label", "true_class", "split"]


@dataclass(frozen=True)
class SplitRow:
    """One row of ``splits.csv``."""

    image_id: str
    file_path: str  # relative to the project root, POSIX separators
    label: int
    true_class: str
    split: str


@dataclass(frozen=True)
class SplitResult:
    rows: list[SplitRow]
    reused: bool


def stratified_split(
    image_ids: list[str], labels: list[int], fractions: SplitConfig, seed: int
) -> dict[str, str]:
    """Assign every image id to train / val / test, stratified on ``labels``."""
    from sklearn.model_selection import train_test_split

    temp_fraction = fractions.val + fractions.test
    train_ids, temp_ids, _, temp_labels = train_test_split(
        image_ids, labels, test_size=temp_fraction, stratify=labels, random_state=seed
    )
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=fractions.test / temp_fraction,
        stratify=temp_labels,
        random_state=seed,
    )
    assignment = {image_id: "train" for image_id in train_ids}
    assignment.update({image_id: "val" for image_id in val_ids})
    assignment.update({image_id: "test" for image_id in test_ids})
    return assignment


def read_splits(path: Path) -> list[SplitRow]:
    """Read ``splits.csv``."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            SplitRow(
                image_id=row["image_id"],
                file_path=row["file_path"],
                label=int(row["label"]),
                true_class=row["true_class"],
                split=row["split"],
            )
            for row in csv.DictReader(handle)
        ]


def write_splits(path: Path, rows: list[SplitRow]) -> None:
    """Write ``splits.csv`` (sorted by image id)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLITS_COLUMNS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r.image_id):
            writer.writerow(
                {
                    "image_id": row.image_id,
                    "file_path": row.file_path,
                    "label": row.label,
                    "true_class": row.true_class,
                    "split": row.split,
                }
            )


def split_busi(
    conn: sqlite3.Connection,
    splits_csv: Path,
    busi_dir: Path,
    project_root: Path,
    fractions: SplitConfig,
    seed: int,
    force: bool = False,
) -> SplitResult:
    """Create (or reuse) the frozen split and store it in ``images.split``."""
    images = list_images(conn, source="BUSI")
    if not images:
        raise ValueError("No BUSI images in the database: run `bc data ingest` first.")
    known = {image.image_id for image in images}

    if splits_csv.exists() and not force:
        rows = read_splits(splits_csv)
        in_csv = {row.image_id for row in rows}
        missing_in_db = sorted(in_csv - known)
        if missing_in_db:
            raise ValueError(
                f"{len(missing_in_db)} images of the frozen split are not in the database "
                f"(e.g. {missing_in_db[0]}): re-run `bc data ingest`, or `bc data split --force`."
            )
        not_in_csv = sorted(known - in_csv)
        if not_in_csv:
            log.warning(
                "%d BUSI images are not in the frozen split and stay unused; "
                "use `bc data split --force` to regenerate it.",
                len(not_in_csv),
            )
        result = SplitResult(rows=rows, reused=True)
    else:
        assignment = stratified_split(
            [image.image_id for image in images],
            [int(image.label or 0) for image in images],
            fractions,
            seed,
        )
        rows = [
            SplitRow(
                image_id=image.image_id,
                file_path=relative_to_root(
                    busi_dir / str(image.true_class) / image.file_name, project_root
                ),
                label=int(image.label or 0),
                true_class=str(image.true_class),
                split=assignment[image.image_id],
            )
            for image in images
        ]
        write_splits(splits_csv, rows)
        result = SplitResult(rows=rows, reused=False)

    with transaction(conn):
        for row in result.rows:
            update_image_split(conn, row.image_id, row.split)  # type: ignore[arg-type]
    return result
