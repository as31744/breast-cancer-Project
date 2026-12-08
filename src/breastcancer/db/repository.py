"""Typed functions for reading and writing the database.

Every function takes an open connection (see ``db/connection.py``). Functions that write
do **not** commit; wrap them in ``with transaction(conn): ...``.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

Source = Literal["synthetic", "BUSI"]
TrueClass = Literal["normal", "benign", "malignant"]
Split = Literal["train", "val", "test"]
RunSplit = Literal["train", "val", "test", "all"]
Method = Literal["baseline_majority", "baseline_rule", "resnet101", "vit_b16"]
Triage = Literal["yes", "no", "uncertain", "no_lesion"]
IngestStatus = Literal["accepted", "invalid", "duplicate", "conflict"]

TABLES = ("images", "features", "model_runs", "predictions", "ingest_log", "inference_log")


def utc_now() -> str:
    """Current UTC time as ISO-8601 text (SQLite has no date type)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_run_id(method: str) -> str:
    """A readable, unique run id, e.g. ``resnet101-20261208-231500-a1b2c3``."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{method}-{stamp}-{uuid.uuid4().hex[:6]}"


# --------------------------------------------------------------------------- rows


@dataclass(frozen=True)
class ImageRow:
    """One image (table ``images``)."""

    image_id: str
    file_name: str
    source: Source
    sha256: str
    width: int
    height: int
    true_class: TrueClass | None = None
    label: int | None = None
    split: Split | None = None
    phash: str | None = None
    mask_path: str | None = None
    created_at: str = field(default_factory=utc_now)


@dataclass(frozen=True)
class FeatureRow:
    """Baseline features of one image (table ``features``)."""

    image_id: str
    lesion_area_px: int
    perimeter_px: int
    irregularity: float | None
    mean_intensity: float


@dataclass(frozen=True)
class RunMetrics:
    """Metrics written to a run when it finishes. ``None`` means "not measurable"."""

    n_images: int
    recall: float | None = None
    precision: float | None = None
    accuracy: float | None = None
    f1: float | None = None
    auc: float | None = None
    uncertain_rate: float | None = None


@dataclass(frozen=True)
class RunRow:
    """One run of a method on a split (table ``model_runs``)."""

    run_id: str
    method: Method
    params: dict[str, Any]
    dataset_version: str
    split: RunSplit
    n_images: int | None
    recall: float | None
    precision: float | None
    accuracy: float | None
    f1: float | None
    auc: float | None
    uncertain_rate: float | None
    checkpoint_path: str | None
    created_at: str


@dataclass(frozen=True)
class PredictionRow:
    """One prediction of one run for one image (table ``predictions``)."""

    run_id: str
    image_id: str
    predicted_label: int
    triage: Triage
    reason: str
    probability: float | None = None
    score: float | None = None


@dataclass(frozen=True)
class RunSummary:
    """A run plus how its predictions are distributed over the triage classes."""

    run: RunRow
    n_predictions: int
    triage_counts: dict[str, int]


# --------------------------------------------------------------------------- images


def _image_from_row(row: sqlite3.Row) -> ImageRow:
    return ImageRow(
        image_id=row["image_id"],
        file_name=row["file_name"],
        source=row["source"],
        sha256=row["sha256"],
        width=row["width"],
        height=row["height"],
        true_class=row["true_class"],
        label=row["label"],
        split=row["split"],
        phash=row["phash"],
        mask_path=row["mask_path"],
        created_at=row["created_at"],
    )


def insert_image(conn: sqlite3.Connection, image: ImageRow) -> None:
    """Insert an image. Raises ``sqlite3.IntegrityError`` if the SHA-256 already exists."""
    conn.execute(
        """INSERT INTO images (image_id, file_name, source, true_class, label, split, sha256,
                               phash, width, height, mask_path, created_at)
           VALUES (:image_id, :file_name, :source, :true_class, :label, :split, :sha256,
                   :phash, :width, :height, :mask_path, :created_at)""",
        asdict(image),
    )


def get_image(conn: sqlite3.Connection, image_id: str) -> ImageRow | None:
    """Return the image with this id, or ``None``."""
    row = conn.execute("SELECT * FROM images WHERE image_id = ?", (image_id,)).fetchone()
    return _image_from_row(row) if row else None


def get_image_by_sha256(conn: sqlite3.Connection, sha256: str) -> ImageRow | None:
    """Return the image with this exact file hash, or ``None`` (used for duplicate checks)."""
    row = conn.execute("SELECT * FROM images WHERE sha256 = ?", (sha256,)).fetchone()
    return _image_from_row(row) if row else None


def list_images(
    conn: sqlite3.Connection, split: str | None = None, source: str | None = None
) -> list[ImageRow]:
    """All images, optionally filtered by split and/or source, ordered by id."""
    query = "SELECT * FROM images WHERE 1 = 1"
    params: list[str] = []
    if split is not None:
        query += " AND split = ?"
        params.append(split)
    if source is not None:
        query += " AND source = ?"
        params.append(source)
    query += " ORDER BY image_id"
    return [_image_from_row(row) for row in conn.execute(query, params)]


def update_image_split(conn: sqlite3.Connection, image_id: str, split: Split | None) -> None:
    """Set the split (train/val/test) of one image."""
    conn.execute("UPDATE images SET split = ? WHERE image_id = ?", (split, image_id))


def delete_image(conn: sqlite3.Connection, image_id: str) -> None:
    """Delete an image; its features and predictions are removed by ``ON DELETE CASCADE``."""
    conn.execute("DELETE FROM images WHERE image_id = ?", (image_id,))


# --------------------------------------------------------------------------- features


def upsert_features(conn: sqlite3.Connection, features: FeatureRow) -> None:
    """Insert or replace the baseline features of an image."""
    conn.execute(
        """INSERT INTO features (image_id, lesion_area_px, perimeter_px, irregularity,
                                 mean_intensity)
           VALUES (:image_id, :lesion_area_px, :perimeter_px, :irregularity, :mean_intensity)
           ON CONFLICT (image_id) DO UPDATE SET
               lesion_area_px = excluded.lesion_area_px,
               perimeter_px   = excluded.perimeter_px,
               irregularity   = excluded.irregularity,
               mean_intensity = excluded.mean_intensity""",
        asdict(features),
    )


def get_features(conn: sqlite3.Connection, image_id: str) -> FeatureRow | None:
    """Return the stored baseline features of an image, or ``None``."""
    row = conn.execute("SELECT * FROM features WHERE image_id = ?", (image_id,)).fetchone()
    if row is None:
        return None
    return FeatureRow(
        image_id=row["image_id"],
        lesion_area_px=row["lesion_area_px"],
        perimeter_px=row["perimeter_px"],
        irregularity=row["irregularity"],
        mean_intensity=row["mean_intensity"],
    )


# --------------------------------------------------------------------------- runs


def create_run(
    conn: sqlite3.Connection,
    run_id: str,
    method: Method,
    params: dict[str, Any],
    dataset_version: str,
    split: RunSplit,
    checkpoint_path: str | None = None,
) -> None:
    """Start a run. Metrics stay NULL until :func:`finish_run` is called."""
    conn.execute(
        """INSERT INTO model_runs (run_id, method, params_json, dataset_version, split,
                                   checkpoint_path, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            run_id,
            method,
            json.dumps(params, sort_keys=True),
            dataset_version,
            split,
            checkpoint_path,
            utc_now(),
        ),
    )


def finish_run(
    conn: sqlite3.Connection,
    run_id: str,
    metrics: RunMetrics,
    checkpoint_path: str | None = None,
) -> None:
    """Store the final metrics (and optionally the checkpoint path) of a run."""
    values = asdict(metrics)
    values["run_id"] = run_id
    values["checkpoint_path"] = checkpoint_path
    conn.execute(
        """UPDATE model_runs
           SET n_images = :n_images, recall = :recall, precision = :precision,
               accuracy = :accuracy, f1 = :f1, auc = :auc, uncertain_rate = :uncertain_rate,
               checkpoint_path = COALESCE(:checkpoint_path, checkpoint_path)
           WHERE run_id = :run_id""",
        values,
    )


def update_run_params(conn: sqlite3.Connection, run_id: str, params: dict[str, Any]) -> None:
    """Replace the ``params_json`` of a run (e.g. to add tuned thresholds)."""
    conn.execute(
        "UPDATE model_runs SET params_json = ? WHERE run_id = ?",
        (json.dumps(params, sort_keys=True), run_id),
    )


def _run_from_row(row: sqlite3.Row) -> RunRow:
    return RunRow(
        run_id=row["run_id"],
        method=row["method"],
        params=json.loads(row["params_json"]),
        dataset_version=row["dataset_version"],
        split=row["split"],
        n_images=row["n_images"],
        recall=row["recall"],
        precision=row["precision"],
        accuracy=row["accuracy"],
        f1=row["f1"],
        auc=row["auc"],
        uncertain_rate=row["uncertain_rate"],
        checkpoint_path=row["checkpoint_path"],
        created_at=row["created_at"],
    )


def get_run(conn: sqlite3.Connection, run_id: str) -> RunRow | None:
    """Return one run, or ``None``."""
    row = conn.execute("SELECT * FROM model_runs WHERE run_id = ?", (run_id,)).fetchone()
    return _run_from_row(row) if row else None


def list_runs(
    conn: sqlite3.Connection,
    method: str | None = None,
    split: str | None = None,
    limit: int | None = None,
) -> list[RunRow]:
    """Runs, newest first, optionally filtered by method and split."""
    query = "SELECT * FROM model_runs WHERE 1 = 1"
    params: list[Any] = []
    if method is not None:
        query += " AND method = ?"
        params.append(method)
    if split is not None:
        query += " AND split = ?"
        params.append(split)
    query += " ORDER BY created_at DESC, rowid DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)
    return [_run_from_row(row) for row in conn.execute(query, params)]


def run_summary(conn: sqlite3.Connection, run_id: str) -> RunSummary:
    """A run with its number of predictions per triage class. Raises ``KeyError`` if missing."""
    run = get_run(conn, run_id)
    if run is None:
        raise KeyError(f"run {run_id!r} not found")
    counts = {
        row["triage"]: row["n"]
        for row in conn.execute(
            "SELECT triage, COUNT(*) AS n FROM predictions WHERE run_id = ? GROUP BY triage",
            (run_id,),
        )
    }
    return RunSummary(run=run, n_predictions=sum(counts.values()), triage_counts=counts)


# --------------------------------------------------------------------------- predictions


def insert_prediction(conn: sqlite3.Connection, prediction: PredictionRow) -> int:
    """Insert one prediction and return its id."""
    cursor = conn.execute(
        """INSERT INTO predictions (run_id, image_id, probability, score, predicted_label,
                                    triage, reason, created_at)
           VALUES (:run_id, :image_id, :probability, :score, :predicted_label, :triage,
                   :reason, :created_at)""",
        {**asdict(prediction), "created_at": utc_now()},
    )
    return int(cursor.lastrowid or 0)


def list_predictions(conn: sqlite3.Connection, run_id: str) -> list[PredictionRow]:
    """All predictions of a run, ordered by image id."""
    rows = conn.execute(
        "SELECT * FROM predictions WHERE run_id = ? ORDER BY image_id", (run_id,)
    ).fetchall()
    return [
        PredictionRow(
            run_id=row["run_id"],
            image_id=row["image_id"],
            predicted_label=row["predicted_label"],
            triage=row["triage"],
            reason=row["reason"],
            probability=row["probability"],
            score=row["score"],
        )
        for row in rows
    ]


# --------------------------------------------------------------------------- logs


def log_ingest(
    conn: sqlite3.Connection,
    file_name: str,
    status: IngestStatus,
    reason: str,
    image_id: str | None = None,
    run_id: str | None = None,
) -> int:
    """Record what happened to one file during ingestion; returns the log id."""
    cursor = conn.execute(
        """INSERT INTO ingest_log (run_id, file_name, status, reason, image_id, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (run_id, file_name, status, reason, image_id, utc_now()),
    )
    return int(cursor.lastrowid or 0)


def log_inference(
    conn: sqlite3.Connection,
    file_sha256: str,
    method: str,
    triage: Triage,
    latency_ms: int,
    probability: float | None = None,
    run_id: str | None = None,
) -> int:
    """Record one app inference. By design there is no parameter for the file name or the
    image: only the SHA-256 of the uploaded file is kept (privacy, CLAUDE.md §7.5)."""
    cursor = conn.execute(
        """INSERT INTO inference_log (file_sha256, run_id, method, probability, triage,
                                      latency_ms, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (file_sha256, run_id, method, probability, triage, latency_ms, utc_now()),
    )
    return int(cursor.lastrowid or 0)


# --------------------------------------------------------------------------- overview


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Number of rows in every table."""
    counts: dict[str, int] = {}
    for table in TABLES:
        # Table names come from the fixed TABLES tuple, never from user input.
        counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    return counts
