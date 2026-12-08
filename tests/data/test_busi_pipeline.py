"""BUSI pipeline tests on a fake BUSI tree (no network)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from breastcancer.cli import app
from breastcancer.config import SplitConfig, get_settings
from breastcancer.data import busi_download
from breastcancer.data.busi_download import DatasetUnavailableError, download, find_busi_root
from breastcancer.data.dataset import (
    LockedTestSplitError,
    UltrasoundDataset,
    make_loaders,
    subsample,
)
from breastcancer.data.dedup import deduplicate
from breastcancer.data.ingest import find_mask, ingest, make_image_id, natural_key, scan_busi
from breastcancer.data.report import build_dataset_report
from breastcancer.data.split import read_splits, split_busi
from breastcancer.db.repository import get_image, list_images
from breastcancer.training.class_weights import class_weights, positive_weight
from tests.fixtures.fake_busi import EXPECTED, build_fake_busi

# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def busi_root(tmp_path: Path) -> Path:
    return build_fake_busi(tmp_path / "busi")


@pytest.fixture
def ingested(conn: sqlite3.Connection, busi_root: Path, tmp_path: Path) -> sqlite3.Connection:
    ingest(conn, busi_root, tmp_path)
    return conn


def _split(conn: sqlite3.Connection, tmp_path: Path, busi_root: Path, force: bool = False):  # type: ignore[no-untyped-def]
    return split_busi(
        conn, tmp_path / "processed" / "splits.csv", busi_root, tmp_path, SplitConfig(), 42, force
    )


# --------------------------------------------------------------------------- ingest


def test_natural_sort_and_image_ids() -> None:
    names = ["benign (10).png", "benign (2).png", "benign (1).png"]
    assert sorted(names, key=natural_key) == ["benign (1).png", "benign (2).png", "benign (10).png"]
    assert make_image_id("benign (12)") == "busi_benign_12"


def test_find_mask_picks_first_mask_and_not_similar_names(tmp_path: Path) -> None:
    masks = [tmp_path / n for n in ("a (1)_mask_1.png", "a (1)_mask.png", "a (10)_mask.png")]
    found = find_mask(tmp_path / "a (1).png", masks)
    assert found is not None and found.name == "a (1)_mask.png"
    assert find_mask(tmp_path / "a (2).png", masks) is None


def test_scan_skips_masks_and_links_them(busi_root: Path, tmp_path: Path) -> None:
    images, report = scan_busi(busi_root, tmp_path)
    assert report.images_found == EXPECTED["images_found"]
    assert report.masks_skipped == EXPECTED["masks_skipped"]
    assert all("_mask" not in image.file_name for image in images)
    benign_3 = next(image for image in images if image.file_name == "benign (3).png")
    assert benign_3.mask_path is not None
    assert benign_3.mask_path.endswith("benign (3)_mask.png")  # first of the two masks


def test_label_mapping(busi_root: Path, tmp_path: Path) -> None:
    images, _ = scan_busi(busi_root, tmp_path)
    labels = {(image.true_class, image.label) for image in images}
    assert labels == {("benign", 0), ("normal", 0), ("malignant", 1)}


def test_ingest_counts_and_log(
    ingested: sqlite3.Connection, busi_root: Path, tmp_path: Path
) -> None:
    statuses = dict(
        ingested.execute("SELECT status, COUNT(*) FROM ingest_log GROUP BY status").fetchall()
    )
    assert statuses["invalid"] == EXPECTED["invalid"]
    assert statuses["duplicate"] == EXPECTED["exact_duplicates"] + EXPECTED["near_duplicates"]
    assert statuses["conflict"] == EXPECTED["conflicts"]
    counts = dict(
        ingested.execute(
            "SELECT true_class, COUNT(*) FROM images WHERE source='BUSI' GROUP BY true_class"
        ).fetchall()
    )
    assert counts == EXPECTED["final_counts"]
    # The conflicting pair is gone completely; the exact and near copies are not inserted.
    assert get_image(ingested, "busi_benign_2") is None
    assert get_image(ingested, "busi_malignant_13") is None
    assert get_image(ingested, "busi_benign_13") is None
    assert get_image(ingested, "busi_normal_13") is None
    assert get_image(ingested, "busi_benign_1") is not None


def test_ingest_report_counts(conn: sqlite3.Connection, busi_root: Path, tmp_path: Path) -> None:
    report = ingest(conn, busi_root, tmp_path)
    assert report.exact_duplicates == EXPECTED["exact_duplicates"]
    assert report.near_duplicates == EXPECTED["near_duplicates"]
    assert report.conflicts == EXPECTED["conflicts"]
    assert len(report.invalid) == EXPECTED["invalid"]
    assert report.final_counts == EXPECTED["final_counts"]
    again = ingest(conn, busi_root, tmp_path)  # idempotent
    assert again.accepted_new == 0
    assert again.already_present == sum(EXPECTED["final_counts"].values())


# --------------------------------------------------------------------------- dedup


@dataclass(frozen=True)
class FakeImage:
    image_id: str
    sha256: str
    phash: str
    label: int


def test_dedup_exact_keeps_first() -> None:
    result = deduplicate([FakeImage("a", "s1", "p1", 0), FakeImage("b", "s1", "p1", 0)])
    assert [i.image_id for i in result.kept] == ["a"]
    assert result.exact_count == 1


def test_dedup_near_same_label_keeps_one() -> None:
    result = deduplicate([FakeImage("a", "s1", "p1", 1), FakeImage("b", "s2", "p1", 1)])
    assert [i.image_id for i in result.kept] == ["a"]
    assert result.near_count == 1


def test_dedup_near_conflict_drops_all() -> None:
    images = [
        FakeImage("a", "s1", "p1", 0),
        FakeImage("b", "s2", "p1", 1),
        FakeImage("c", "s3", "p2", 0),
    ]
    result = deduplicate(images)
    assert [i.image_id for i in result.kept] == ["c"]
    assert sorted(c.image.image_id for c in result.conflicts) == ["a", "b"]


def test_dedup_exact_copies_with_different_labels_are_a_conflict() -> None:
    result = deduplicate([FakeImage("a", "s1", "p1", 0), FakeImage("b", "s1", "p1", 1)])
    assert result.kept == []
    assert len(result.conflicts) == 2


# --------------------------------------------------------------------------- split


def test_split_is_stratified_and_written(
    ingested: sqlite3.Connection, busi_root: Path, tmp_path: Path
) -> None:
    result = _split(ingested, tmp_path, busi_root)
    assert not result.reused
    rows = read_splits(tmp_path / "processed" / "splits.csv")
    assert len(rows) == sum(EXPECTED["final_counts"].values())
    total_share = sum(r.label for r in rows) / len(rows)
    for split in ("train", "val", "test"):
        part = [r for r in rows if r.split == split]
        assert part, f"{split} is empty"
        assert abs(sum(r.label for r in part) / len(part) - total_share) < 0.15
    assert {i.split for i in list_images(ingested, source="BUSI")} == {"train", "val", "test"}


def test_split_is_deterministic(
    ingested: sqlite3.Connection, busi_root: Path, tmp_path: Path
) -> None:
    first = {r.image_id: r.split for r in _split(ingested, tmp_path, busi_root).rows}
    second = {r.image_id: r.split for r in _split(ingested, tmp_path, busi_root, force=True).rows}
    assert first == second


def test_frozen_split_is_reused(
    ingested: sqlite3.Connection, busi_root: Path, tmp_path: Path
) -> None:
    _split(ingested, tmp_path, busi_root)
    csv_path = tmp_path / "processed" / "splits.csv"
    # Edit the frozen file: a reused split must keep the edit, a forced one must not.
    text = csv_path.read_text(encoding="utf-8")
    edited_row = next(line for line in text.splitlines()[1:] if line.endswith(",train"))
    csv_path.write_text(text.replace(edited_row, edited_row[: -len("train")] + "val"), "utf-8")
    image_id = edited_row.split(",")[0]

    reused = _split(ingested, tmp_path, busi_root)
    assert reused.reused
    assert next(r.split for r in reused.rows if r.image_id == image_id) == "val"
    stored = get_image(ingested, image_id)
    assert stored is not None and stored.split == "val"

    forced = _split(ingested, tmp_path, busi_root, force=True)
    assert not forced.reused
    assert next(r.split for r in forced.rows if r.image_id == image_id) == "train"


def test_split_without_images_raises(conn: sqlite3.Connection, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ingest"):
        _split(conn, tmp_path, tmp_path)


# --------------------------------------------------------------------------- weights


def test_class_weights_on_toy_split() -> None:
    weights = class_weights([0, 0, 0, 1])
    assert weights.tolist() == pytest.approx([4 / 6, 2.0])
    assert positive_weight(weights).item() == pytest.approx(3.0)
    assert class_weights([0, 1]).tolist() == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        class_weights([0, 0])


# --------------------------------------------------------------------------- dataset


@pytest.fixture
def busi_settings(isolated_settings: Path, busi_root: Path) -> Path:
    """Fake BUSI ingested and split inside the isolated data folder."""
    from breastcancer.config import PROJECT_ROOT
    from breastcancer.db.connection import connect

    settings = get_settings()
    connection = connect(settings.paths.db_path)
    # busi_root is outside the project, so splits.csv stores absolute paths.
    ingest(connection, busi_root, PROJECT_ROOT)
    split_busi(connection, settings.splits_csv, busi_root, PROJECT_ROOT, SplitConfig(), 42)
    connection.close()
    return isolated_settings


def test_dataset_returns_tensor_and_int_label(busi_settings: Path) -> None:
    dataset = UltrasoundDataset("train", source="busi")
    image, label = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert isinstance(label, int) and label in (0, 1)


def test_dataset_limit_keeps_both_classes(busi_settings: Path) -> None:
    dataset = UltrasoundDataset("train", source="busi", limit=6)
    assert len(dataset) == 6
    assert set(dataset.labels) == {0, 1}


def test_test_split_is_locked(busi_settings: Path) -> None:
    with pytest.raises(LockedTestSplitError):
        UltrasoundDataset("test", source="busi")
    assert len(UltrasoundDataset("test", source="busi", allow_test=True)) > 0


def test_make_loaders_batches(busi_settings: Path) -> None:
    train_loader, val_loader = make_loaders(batch_size=4, limit=8, source="busi")
    images, labels = next(iter(train_loader))
    assert images.shape == (4, 3, 224, 224)
    assert labels.dtype == torch.int64
    assert len(val_loader.dataset) > 0  # type: ignore[arg-type]


def test_synthetic_fallback_dataset(isolated_settings: Path) -> None:
    dataset = UltrasoundDataset("train", source="synthetic")
    assert len(dataset) == 24
    image, _ = dataset[0]
    assert image.shape == (3, 224, 224)


def test_missing_split_file_gives_clear_error(isolated_settings: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        UltrasoundDataset("train", source="busi")


def test_subsample_is_deterministic() -> None:
    from breastcancer.data.dataset import SampleRecord

    records = [SampleRecord(str(i), Path(f"{i}.png"), i % 2, "x", "train") for i in range(20)]
    assert subsample(records, 5, 42) == subsample(records, 5, 42)


# --------------------------------------------------------------------------- download + CLI


def test_download_uses_existing_folder_without_network(busi_root: Path) -> None:
    assert download(busi_root.parent) == busi_root
    assert find_busi_root(busi_root.parent / "missing") is None


def test_download_failure_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kagglehub

    def refuse(handle: str) -> str:
        raise ConnectionError("no network")

    monkeypatch.setattr(kagglehub, "dataset_download", refuse)
    with pytest.raises(DatasetUnavailableError, match="no network"):
        download(tmp_path / "empty")


def test_cli_download_failure_writes_blocked_file(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(dest: Path, handle: str, force: bool = False) -> Path:
        raise DatasetUnavailableError("No Kaggle credentials were found.")

    monkeypatch.setattr(busi_download, "download", fail)
    monkeypatch.setattr("breastcancer.config.PROJECT_ROOT", isolated_settings)
    result = CliRunner().invoke(app, ["data", "download"])
    assert result.exit_code == 1
    blocked = (isolated_settings / "BLOCKED.md").read_text(encoding="utf-8")
    assert "KAGGLE_USERNAME" in blocked and "make data" in blocked


def test_cli_data_pipeline_end_to_end(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_fake_busi(isolated_settings / "data" / "raw" / "busi")
    monkeypatch.setattr("breastcancer.config.PROJECT_ROOT", isolated_settings)
    runner = CliRunner()
    for command in (["download"], ["ingest"], ["split"], ["split"], ["report"]):
        result = runner.invoke(app, ["data", *command])
        assert result.exit_code == 0, result.output
    report = isolated_settings / "artifacts" / "reports" / "dataset_report.md"
    text = report.read_text(encoding="utf-8")
    assert "Near-duplicates removed" in text and "pos_weight" in text


def test_dataset_report_from_counts() -> None:
    from breastcancer.data.split import SplitRow

    rows = [
        SplitRow("a", "a.png", 1, "malignant", "train"),
        SplitRow("b", "b.png", 0, "benign", "train"),
        SplitRow("c", "c.png", 0, "normal", "val"),
    ]
    text = build_dataset_report(
        {"images_found": 3, "masks_skipped": 3, "raw_counts": {"benign": 1}},
        rows,
        {"benign": 437},
        "busi-test",
        "now",
    )
    assert "| benign | 1 | 437 |" in text
    assert "w1 (Po) = 1.0000" in text
