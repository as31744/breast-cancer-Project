"""Ingest the raw BUSI folders into the ``images`` table.

* walk ``benign/``, ``malignant/``, ``normal/`` in a fixed (natural) order;
* skip mask files (``*_mask*.png``) but link the first mask to its image (``mask_path``);
* label mapping: ``malignant -> 1``, ``benign`` / ``normal`` -> 0;
* compute SHA-256 and pHash, de-duplicate (``dedup.py``), insert the kept images;
* log every file to ``ingest_log`` (accepted / invalid / duplicate / conflict).
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

from breastcancer.data.dedup import deduplicate
from breastcancer.data.files import (
    perceptual_hash,
    relative_to_root,
    sha256_file,
    validate_image_file,
)
from breastcancer.db.connection import transaction
from breastcancer.db.repository import (
    ImageRow,
    TrueClass,
    get_image,
    get_image_by_sha256,
    insert_image,
    log_ingest,
    new_run_id,
)

CLASS_LABELS: dict[TrueClass, int] = {"benign": 0, "malignant": 1, "normal": 0}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class ScannedImage:
    """One valid (non-mask) image found on disk, with everything needed to insert it."""

    image_id: str
    path: Path
    file_name: str
    true_class: TrueClass
    label: int
    sha256: str
    phash: str
    width: int
    height: int
    mask_path: str | None


@dataclass
class IngestReport:
    """Real counts of one ingestion run (saved as JSON for ``bc data report``)."""

    run_id: str
    images_found: int = 0  # non-mask image files on disk
    masks_skipped: int = 0
    raw_counts: dict[str, int] = field(default_factory=dict)  # valid images per class
    invalid: list[tuple[str, str]] = field(default_factory=list)
    accepted_new: int = 0
    already_present: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    conflicts: int = 0
    conflict_files: list[str] = field(default_factory=list)
    final_counts: dict[str, int] = field(default_factory=dict)  # BUSI images in the DB

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8", newline="\n")


def natural_key(name: str) -> list[int | str]:
    """Sort key so that ``benign (2)`` comes before ``benign (10)``."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def make_image_id(stem: str) -> str:
    """``benign (12)`` -> ``busi_benign_12`` (readable and stable)."""
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    return f"busi_{slug}"


def is_mask(path: Path) -> bool:
    """BUSI masks are named ``<image>_mask.png`` or ``<image>_mask_1.png``."""
    return "_mask" in path.stem


def find_mask(image_path: Path, masks: list[Path]) -> Path | None:
    """First mask (natural order) that belongs to ``image_path``, or ``None``."""
    prefix = f"{image_path.stem}_mask"
    matches = [m for m in masks if m.stem.startswith(prefix)]
    return sorted(matches, key=lambda m: natural_key(m.name))[0] if matches else None


def scan_busi(root: Path, project_root: Path) -> tuple[list[ScannedImage], IngestReport]:
    """Read every class folder once and return the valid images plus scan counts."""
    report = IngestReport(run_id="")
    images: list[ScannedImage] = []
    for true_class, label in CLASS_LABELS.items():
        folder = root / true_class
        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: natural_key(p.name),
        )
        masks = [p for p in files if is_mask(p)]
        report.masks_skipped += len(masks)
        report.raw_counts[true_class] = 0
        for path in files:
            if is_mask(path):
                continue
            report.images_found += 1
            problem = validate_image_file(path)
            if problem is not None:
                report.invalid.append((f"{true_class}/{path.name}", problem))
                continue
            with Image.open(path) as image:
                width, height = image.size
            mask = find_mask(path, masks)
            images.append(
                ScannedImage(
                    image_id=make_image_id(path.stem),
                    path=path,
                    file_name=path.name,
                    true_class=true_class,
                    label=label,
                    sha256=sha256_file(path),
                    phash=perceptual_hash(path),
                    width=width,
                    height=height,
                    mask_path=relative_to_root(mask, project_root) if mask else None,
                )
            )
            report.raw_counts[true_class] += 1
    return images, report


def ingest(
    conn: sqlite3.Connection, root: Path, project_root: Path, run_id: str | None = None
) -> IngestReport:
    """Scan ``root`` (the folder with benign/malignant/normal), de-duplicate, and insert."""
    scanned, report = scan_busi(root, project_root)
    report.run_id = run_id or new_run_id("ingest")
    result = deduplicate(scanned)
    report.exact_duplicates = result.exact_count
    report.near_duplicates = result.near_count
    report.conflicts = len(result.conflicts)
    report.conflict_files = [f"{c.image.true_class}/{c.image.file_name}" for c in result.conflicts]

    with transaction(conn):
        for file_name, reason in report.invalid:
            log_ingest(conn, file_name, "invalid", reason, run_id=report.run_id)

        for image in result.kept:
            existing = get_image_by_sha256(conn, image.sha256)
            if existing is not None and existing.image_id == image.image_id:
                report.already_present += 1
                log_ingest(
                    conn, image.file_name, "accepted", "already in database",
                    image_id=image.image_id, run_id=report.run_id,
                )  # fmt: skip
                continue
            if existing is not None:
                report.exact_duplicates += 1
                log_ingest(
                    conn, image.file_name, "duplicate",
                    f"exact duplicate of {existing.image_id} (already in database)",
                    image_id=existing.image_id, run_id=report.run_id,
                )  # fmt: skip
                continue
            if get_image(conn, image.image_id) is not None:
                reason = f"image_id {image.image_id} is already used by a different file"
                report.invalid.append((image.file_name, reason))
                log_ingest(conn, image.file_name, "invalid", reason, run_id=report.run_id)
                continue
            insert_image(
                conn,
                ImageRow(
                    image_id=image.image_id,
                    file_name=image.file_name,
                    source="BUSI",
                    sha256=image.sha256,
                    width=image.width,
                    height=image.height,
                    true_class=image.true_class,
                    label=image.label,
                    phash=image.phash,
                    mask_path=image.mask_path,
                ),
            )
            report.accepted_new += 1
            log_ingest(
                conn, image.file_name, "accepted", "new image",
                image_id=image.image_id, run_id=report.run_id,
            )  # fmt: skip

        for duplicate in result.duplicates:
            kept = duplicate.kept
            kept_in_db = get_image(conn, kept.image_id) is not None
            log_ingest(
                conn,
                duplicate.image.file_name,
                "duplicate",
                f"{duplicate.kind} duplicate of {kept.true_class}/{kept.file_name} "
                f"({'same SHA-256' if duplicate.kind == 'exact' else 'same pHash'})",
                image_id=kept.image_id if kept_in_db else None,
                run_id=report.run_id,
            )

        for conflict in result.conflicts:
            others = ", ".join(
                f"{o.true_class}/{o.file_name}" for o in conflict.group if o is not conflict.image
            )
            log_ingest(
                conn,
                conflict.image.file_name,
                "conflict",
                f"same image as {others} but different label; all copies dropped",
                run_id=report.run_id,
            )

    report.final_counts = {
        row["true_class"]: row["n"]
        for row in conn.execute(
            "SELECT true_class, COUNT(*) AS n FROM images WHERE source = 'BUSI' "
            "GROUP BY true_class ORDER BY true_class"
        )
    }
    return report
