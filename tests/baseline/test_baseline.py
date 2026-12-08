"""Tests for synthetic data, baseline features, rules and the baseline runner."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from breastcancer.baseline.features import (
    extract_features,
    irregularity,
    largest_component,
    perimeter,
)
from breastcancer.baseline.rules import MajorityBaseline, ShapeRuleBaseline
from breastcancer.baseline.run import run_baselines, synthetic_items
from breastcancer.cli import app
from breastcancer.config import BaselineConfig
from breastcancer.data.files import dataset_version
from breastcancer.data.synthetic import METADATA_FILE, generate, read_metadata
from breastcancer.db.repository import get_run, list_predictions


@pytest.fixture(scope="module")
def synthetic_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    generate(out)
    return out


def test_generate_writes_36_images_with_metadata(synthetic_dir: Path) -> None:
    records = read_metadata(synthetic_dir)
    assert len(records) == 36
    assert len(list(synthetic_dir.glob("syn_*.png"))) == 36
    for true_class in ("normal", "benign", "malignant"):
        per_class = [r for r in records if r.true_class == true_class]
        assert [r.split for r in per_class].count("train") == 8
        assert [r.split for r in per_class].count("val") == 2
        assert [r.split for r in per_class].count("test") == 2
    assert {r.label for r in records if r.true_class == "malignant"} == {1}
    assert {r.label for r in records if r.true_class != "malignant"} == {0}


def test_generate_is_deterministic(tmp_path: Path, synthetic_dir: Path) -> None:
    generate(tmp_path)
    for name in ("syn_0001.png", "syn_0020.png", "syn_0036.png"):
        assert (tmp_path / name).read_bytes() == (synthetic_dir / name).read_bytes()


def test_largest_component_keeps_biggest_blob_only() -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[0:2, 0:2] = True  # 4 px
    mask[5:9, 5:9] = True  # 16 px
    kept = largest_component(mask)
    assert kept.sum() == 16
    assert not kept[0, 0]


def test_diagonal_pixels_are_not_4_connected() -> None:
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = mask[1, 1] = True
    assert largest_component(mask).sum() == 1


def test_perimeter_of_filled_square() -> None:
    square = np.zeros((20, 20), dtype=bool)
    square[5:15, 5:15] = True
    assert perimeter(square) == 36


def test_irregularity_none_when_no_area() -> None:
    assert irregularity(0, 0) is None
    assert irregularity(100, 36) == pytest.approx(1.031, abs=0.001)


def test_extract_features_on_benign_and_malignant(synthetic_dir: Path) -> None:
    benign = extract_features(synthetic_dir / "syn_0013.png")
    malignant = extract_features(synthetic_dir / "syn_0025.png")
    assert benign.irregularity is not None and malignant.irregularity is not None
    assert malignant.irregularity > benign.irregularity


def test_majority_baseline_always_says_jo() -> None:
    decision = MajorityBaseline().predict()
    assert (decision.predicted_label, decision.triage) == (0, "no")


def test_rule_reason_names_value_and_threshold(synthetic_dir: Path) -> None:
    rule = ShapeRuleBaseline(min_area=20, irregularity_t=1.60)
    decision = rule.predict(extract_features(synthetic_dir / "syn_0025.png"))
    assert decision.predicted_label == 1
    assert "1.60" in decision.reason
    assert "irregularity" in decision.reason


def test_run_baselines_on_36_synthetic_images(
    conn: sqlite3.Connection, synthetic_dir: Path, tmp_path: Path
) -> None:
    csv_path = tmp_path / "reports" / "baseline_synthetic_all_results.csv"
    report = run_baselines(
        conn,
        synthetic_items(synthetic_dir),
        split="all",
        dataset_version=dataset_version("synthetic", synthetic_dir / METADATA_FILE),
        config=BaselineConfig(),
        csv_path=csv_path,
    )
    rule_run, majority_run = report.runs

    # Contract from the task: majority -> recall 0.0, accuracy 24/36.
    assert majority_run.metrics is not None
    assert majority_run.metrics.recall == 0.0
    assert majority_run.metrics.accuracy == pytest.approx(24 / 36)

    # Rule baseline: real values are recorded, not asserted beyond being valid.
    assert rule_run.metrics is not None
    assert rule_run.metrics.n == 36
    stored = get_run(conn, rule_run.run_id)
    assert stored is not None
    assert stored.method == "baseline_rule"
    assert stored.recall == pytest.approx(rule_run.metrics.recall)
    assert stored.params["min_area"] == 20
    assert len(list_predictions(conn, majority_run.run_id)) == 36

    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 36
    assert {"irregularity", "rule_triage", "majority_label"} <= set(rows[0])


def test_rerun_reuses_images_instead_of_flagging_duplicates(
    conn: sqlite3.Connection, synthetic_dir: Path, tmp_path: Path
) -> None:
    items = synthetic_items(synthetic_dir, split="val")
    version = dataset_version("synthetic", synthetic_dir / METADATA_FILE)
    first = run_baselines(conn, items, "val", version, BaselineConfig(), tmp_path / "a.csv")
    second = run_baselines(conn, items, "val", version, BaselineConfig(), tmp_path / "b.csv")
    assert all(p.status == "ok" for p in first.prepared + second.prepared)
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 6


def test_cli_baseline_synthetic_and_run(isolated_settings: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["baseline", "synthetic"])
    assert result.exit_code == 0, result.output
    reports = isolated_settings / "artifacts" / "reports"
    assert (reports / "baseline_synthetic_all_results.csv").exists()
    run = runner.invoke(app, ["baseline", "run", "--source", "synthetic", "--split", "val"])
    assert run.exit_code == 0, run.output
    assert (reports / "baseline_synthetic_val_results.csv").exists()
    refused = runner.invoke(app, ["baseline", "run", "--source", "synthetic", "--split", "test"])
    assert refused.exit_code == 2
    missing = runner.invoke(app, ["baseline", "run", "--source", "busi", "--split", "val"])
    assert missing.exit_code == 1
