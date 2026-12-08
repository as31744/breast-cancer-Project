"""Repository-level tests: typed read/write helpers."""

from __future__ import annotations

import sqlite3

import pytest
from typer.testing import CliRunner

from breastcancer.cli import app
from breastcancer.db.repository import (
    ImageRow,
    PredictionRow,
    RunMetrics,
    create_run,
    finish_run,
    get_image_by_sha256,
    get_run,
    insert_image,
    insert_prediction,
    list_images,
    list_predictions,
    list_runs,
    log_inference,
    log_ingest,
    new_run_id,
    run_summary,
    table_counts,
    update_image_split,
    update_run_params,
)


def _add_image(conn: sqlite3.Connection, image_id: str, sha: str, label: int = 0) -> None:
    insert_image(
        conn,
        ImageRow(
            image_id=image_id,
            file_name=f"{image_id}.png",
            source="BUSI",
            sha256=sha * 64,
            width=500,
            height=400,
            true_class="malignant" if label == 1 else "benign",
            label=label,
        ),
    )


def test_get_image_by_sha256(conn: sqlite3.Connection) -> None:
    _add_image(conn, "img_1", "a")
    found = get_image_by_sha256(conn, "a" * 64)
    assert found is not None
    assert found.image_id == "img_1"
    assert get_image_by_sha256(conn, "f" * 64) is None


def test_list_images_filters_by_split_and_source(conn: sqlite3.Connection) -> None:
    _add_image(conn, "img_1", "a")
    _add_image(conn, "img_2", "b", label=1)
    update_image_split(conn, "img_2", "val")
    assert [i.image_id for i in list_images(conn)] == ["img_1", "img_2"]
    assert [i.image_id for i in list_images(conn, split="val")] == ["img_2"]
    assert list_images(conn, source="synthetic") == []


def test_run_lifecycle_and_summary(conn: sqlite3.Connection) -> None:
    _add_image(conn, "img_1", "a", label=1)
    _add_image(conn, "img_2", "b")
    run_id = new_run_id("baseline_rule")
    create_run(conn, run_id, "baseline_rule", {"smoke": False}, "busi-abc", "val")
    insert_prediction(conn, PredictionRow(run_id, "img_1", 1, "yes", "irregular", score=2.0))
    insert_prediction(conn, PredictionRow(run_id, "img_2", 0, "no_lesion", "no lesion"))
    finish_run(conn, run_id, RunMetrics(n_images=2, recall=1.0, accuracy=1.0))
    update_run_params(conn, run_id, {"smoke": False, "t_low": 0.3})

    run = get_run(conn, run_id)
    assert run is not None
    assert run.recall == 1.0
    assert run.precision is None
    assert run.params == {"smoke": False, "t_low": 0.3}

    summary = run_summary(conn, run_id)
    assert summary.n_predictions == 2
    assert summary.triage_counts == {"yes": 1, "no_lesion": 1}
    assert [p.image_id for p in list_predictions(conn, run_id)] == ["img_1", "img_2"]
    assert [r.run_id for r in list_runs(conn, method="baseline_rule", split="val")] == [run_id]


def test_run_summary_unknown_run_raises(conn: sqlite3.Connection) -> None:
    with pytest.raises(KeyError):
        run_summary(conn, "nope")


def test_log_ingest_records_status(conn: sqlite3.Connection) -> None:
    log_ingest(conn, "broken.png", "invalid", "empty file")
    row = conn.execute("SELECT * FROM ingest_log").fetchone()
    assert (row["file_name"], row["status"], row["reason"]) == (
        "broken.png",
        "invalid",
        "empty file",
    )


def test_log_inference_stores_no_file_name(conn: sqlite3.Connection) -> None:
    log_inference(conn, "c" * 64, "baseline_rule", "no", latency_ms=12)
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(inference_log)")]
    assert "file_name" not in columns
    assert not any("image" in column for column in columns)
    row = conn.execute("SELECT * FROM inference_log").fetchone()
    assert row["file_sha256"] == "c" * 64
    assert row["latency_ms"] == 12


def test_table_counts(conn: sqlite3.Connection) -> None:
    _add_image(conn, "img_1", "a")
    counts = table_counts(conn)
    assert counts["images"] == 1
    assert counts["inference_log"] == 0


def test_cli_db_init_and_show(isolated_settings: object) -> None:
    runner = CliRunner()
    init = runner.invoke(app, ["db", "init"])
    assert init.exit_code == 0, init.output
    show = runner.invoke(app, ["db", "show"])
    assert show.exit_code == 0, show.output
    assert "images" in show.output
    assert "inference_log" in show.output
