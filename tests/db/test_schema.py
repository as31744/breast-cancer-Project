"""Schema-level tests: the database itself refuses bad data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from breastcancer.db.connection import apply_schema, connect, transaction
from breastcancer.db.repository import (
    TABLES,
    FeatureRow,
    ImageRow,
    PredictionRow,
    create_run,
    delete_image,
    get_features,
    insert_image,
    insert_prediction,
    upsert_features,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _image(image_id: str = "img_1", sha256: str = SHA_A, **overrides: object) -> ImageRow:
    values: dict[str, object] = {
        "image_id": image_id,
        "file_name": f"{image_id}.png",
        "source": "synthetic",
        "sha256": sha256,
        "width": 128,
        "height": 128,
    }
    values.update(overrides)
    return ImageRow(**values)  # type: ignore[arg-type]


def test_schema_applies_twice_without_error(tmp_path: Path) -> None:
    conn = connect(tmp_path / "twice.db")
    apply_schema(conn)
    apply_schema(conn)
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert set(TABLES) <= names
    conn.close()
    # Re-opening an existing database also re-applies the schema.
    connect(tmp_path / "twice.db").close()


def test_foreign_keys_are_enabled(conn: sqlite3.Connection) -> None:
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_duplicate_sha256_raises(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image("img_1", SHA_A))
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        insert_image(conn, _image("img_2", SHA_A))


def test_feature_for_unknown_image_violates_foreign_key(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        upsert_features(conn, FeatureRow("missing", 10, 5, 0.2, 100.0))


def test_prediction_for_unknown_run_violates_foreign_key(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image())
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        insert_prediction(conn, PredictionRow("no-such-run", "img_1", 0, "no", "test"))


def test_features_are_deleted_with_their_image(conn: sqlite3.Connection) -> None:
    with transaction(conn):
        insert_image(conn, _image())
        upsert_features(conn, FeatureRow("img_1", 100, 36, 1.031, 140.0))
    assert get_features(conn, "img_1") is not None
    with transaction(conn):
        delete_image(conn, "img_1")
    assert get_features(conn, "img_1") is None


def test_irregularity_may_be_null_when_area_is_zero(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image())
    upsert_features(conn, FeatureRow("img_1", 0, 0, None, 150.0))
    stored = get_features(conn, "img_1")
    assert stored is not None
    assert stored.irregularity is None


def test_irregularity_must_be_null_exactly_when_area_is_zero(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image())
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        upsert_features(conn, FeatureRow("img_1", 0, 0, 1.2, 150.0))
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        upsert_features(conn, FeatureRow("img_1", 50, 20, None, 150.0))


@pytest.mark.parametrize(
    "overrides",
    [
        {"label": 2},
        {"split": "holdout"},
        {"source": "hospital"},
        {"true_class": "unknown"},
        {"width": 0},
        {"true_class": "malignant", "label": 0},
    ],
)
def test_check_constraints_reject_invalid_image_values(
    conn: sqlite3.Connection, overrides: dict[str, object]
) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        insert_image(conn, _image(**overrides))


def test_check_constraint_rejects_invalid_triage(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image())
    create_run(conn, "run_1", "baseline_rule", {}, "v1", "val")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        insert_prediction(conn, PredictionRow("run_1", "img_1", 1, "maybe", "x"))  # type: ignore[arg-type]


def test_check_constraint_rejects_invalid_method_and_params(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        create_run(conn, "run_1", "svm", {}, "v1", "val")  # type: ignore[arg-type]
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        conn.execute(
            "INSERT INTO model_runs (run_id, method, params_json, dataset_version, split, "
            "created_at) VALUES ('r', 'resnet101', 'not json', 'v1', 'val', 'now')"
        )


def test_prediction_unique_per_run_and_image(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image())
    create_run(conn, "run_1", "baseline_rule", {}, "v1", "val")
    insert_prediction(conn, PredictionRow("run_1", "img_1", 0, "no", "first"))
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        insert_prediction(conn, PredictionRow("run_1", "img_1", 1, "yes", "second"))


def test_transaction_rolls_back_on_error(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError), transaction(conn):
        insert_image(conn, _image("img_1", SHA_A))
        insert_image(conn, _image("img_2", SHA_A))
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0


def test_second_image_with_other_hash_is_fine(conn: sqlite3.Connection) -> None:
    insert_image(conn, _image("img_1", SHA_A))
    insert_image(conn, _image("img_2", SHA_B))
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 2
