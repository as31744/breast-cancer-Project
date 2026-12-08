"""Make sure the images used by a training / evaluation run exist in the ``images`` table,
so their predictions can reference them (foreign key)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable

from PIL import Image

from breastcancer.data.dataset import SampleRecord
from breastcancer.data.files import perceptual_hash, sha256_file
from breastcancer.db.connection import transaction
from breastcancer.db.repository import (
    ImageRow,
    Source,
    get_image,
    get_image_by_sha256,
    insert_image,
)


def register_records(
    conn: sqlite3.Connection, records: Iterable[SampleRecord], source: Source
) -> set[str]:
    """Insert records that are not in the database yet. Returns the ids that can be used.

    BUSI images are already there after ``bc data ingest``; synthetic images are inserted on
    first use. A file whose bytes already belong to another image id is skipped.
    """
    usable: set[str] = set()
    with transaction(conn):
        for record in records:
            if get_image(conn, record.image_id) is not None:
                usable.add(record.image_id)
                continue
            sha256 = sha256_file(record.path)
            if get_image_by_sha256(conn, sha256) is not None:
                continue
            with Image.open(record.path) as image:
                width, height = image.size
            insert_image(
                conn,
                ImageRow(
                    image_id=record.image_id,
                    file_name=record.path.name,
                    source=source,
                    sha256=sha256,
                    width=width,
                    height=height,
                    true_class=record.true_class,  # type: ignore[arg-type]
                    label=record.label,
                    split=record.split,  # type: ignore[arg-type]
                    phash=perceptual_hash(record.path),
                ),
            )
            usable.add(record.image_id)
    return usable
