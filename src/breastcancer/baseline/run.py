"""Run both non-AI baselines on a set of images and record everything in the database.

For every file:

1. validate (exists, non-empty, decodable) -> otherwise ``invalid`` in ``ingest_log``;
2. SHA-256 duplicate check against ``images`` -> ``duplicate``, not inserted;
3. insert the image (once) and its features;
4. each baseline writes one prediction per valid image into its own run.

Then recall / accuracy (and the other metrics) are computed for the labelled images and a
per-image CSV is written to ``artifacts/reports/``.
"""

from __future__ import annotations

import csv
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PIL import Image

from breastcancer.baseline.features import LesionFeatures, extract_features
from breastcancer.baseline.rules import Decision, MajorityBaseline, ShapeRuleBaseline
from breastcancer.config import BaselineConfig
from breastcancer.data.files import perceptual_hash, sha256_file, validate_image_file
from breastcancer.db.connection import transaction
from breastcancer.db.repository import (
    FeatureRow,
    ImageRow,
    PredictionRow,
    RunMetrics,
    RunSplit,
    Source,
    Split,
    TrueClass,
    create_run,
    finish_run,
    get_image,
    get_image_by_sha256,
    insert_image,
    insert_prediction,
    log_ingest,
    new_run_id,
    update_run_params,
    upsert_features,
)
from breastcancer.evaluation.metrics import BinaryMetrics, binary_metrics

PrepareStatus = Literal["ok", "invalid", "duplicate"]


@dataclass(frozen=True)
class BaselineItem:
    """One file to process, with its known labels (if any)."""

    path: Path
    image_id: str
    source: Source
    true_class: TrueClass | None = None
    label: int | None = None
    split: Split | None = None
    mask_path: str | None = None


@dataclass(frozen=True)
class PreparedImage:
    """Result of validating, de-duplicating and featurising one file."""

    item: BaselineItem
    status: PrepareStatus
    reason: str
    features: LesionFeatures | None = None
    duplicate_of: str | None = None
    feature_ms: float = 0.0


@dataclass
class BaselineRunResult:
    """One finished baseline run."""

    run_id: str
    method: str
    metrics: BinaryMetrics | None
    latency_ms_per_image: float
    decisions: dict[str, Decision] = field(default_factory=dict)


@dataclass
class BaselineReport:
    """Everything produced by :func:`run_baselines`."""

    prepared: list[PreparedImage]
    runs: list[BaselineRunResult]
    csv_path: Path


def prepare_image(
    conn: sqlite3.Connection,
    item: BaselineItem,
    config: BaselineConfig,
    run_id: str | None = None,
) -> PreparedImage:
    """Validate, de-duplicate, insert (if new) and featurise one file. Never raises for a
    bad file: the problem is returned as ``status`` + ``reason`` and logged."""
    file_name = item.path.name
    problem = validate_image_file(item.path)
    if problem is not None:
        log_ingest(conn, file_name, "invalid", problem, run_id=run_id)
        return PreparedImage(item, "invalid", problem)

    sha256 = sha256_file(item.path)
    existing = get_image_by_sha256(conn, sha256)
    if existing is not None and existing.image_id != item.image_id:
        reason = f"exact duplicate of {existing.image_id} (same SHA-256)"
        log_ingest(conn, file_name, "duplicate", reason, image_id=existing.image_id, run_id=run_id)
        return PreparedImage(item, "duplicate", reason, duplicate_of=existing.image_id)

    if existing is None:
        if get_image(conn, item.image_id) is not None:
            reason = f"image_id {item.image_id} is already used by a different file"
            log_ingest(conn, file_name, "invalid", reason, run_id=run_id)
            return PreparedImage(item, "invalid", reason)
        with Image.open(item.path) as image:
            width, height = image.size
        insert_image(
            conn,
            ImageRow(
                image_id=item.image_id,
                file_name=file_name,
                source=item.source,
                sha256=sha256,
                width=width,
                height=height,
                true_class=item.true_class,
                label=item.label,
                split=item.split,
                phash=perceptual_hash(item.path),
                mask_path=item.mask_path,
            ),
        )
        log_ingest(
            conn, file_name, "accepted", "valid image", image_id=item.image_id, run_id=run_id
        )

    start = time.perf_counter()
    features = extract_features(item.path, config.dark_threshold, config.image_size)
    feature_ms = (time.perf_counter() - start) * 1000
    upsert_features(
        conn,
        FeatureRow(
            image_id=item.image_id,
            lesion_area_px=features.lesion_area_px,
            perimeter_px=features.perimeter_px,
            irregularity=features.irregularity,
            mean_intensity=features.mean_intensity,
        ),
    )
    return PreparedImage(item, "ok", "ok", features=features, feature_ms=feature_ms)


def _metrics(prepared: list[PreparedImage], decisions: dict[str, Decision]) -> BinaryMetrics | None:
    labelled = [p for p in prepared if p.status == "ok" and p.item.label is not None]
    if not labelled:
        return None
    y_true = [int(p.item.label) for p in labelled if p.item.label is not None]
    y_pred = [decisions[p.item.image_id].predicted_label for p in labelled]
    # Ranking score for AUC: the irregularity (0 when there is no lesion).
    scores = [decisions[p.item.image_id].score or 0.0 for p in labelled]
    return binary_metrics(y_true, y_pred, scores)


def _run_one(
    conn: sqlite3.Connection,
    baseline: MajorityBaseline | ShapeRuleBaseline,
    run_id: str,
    prepared: list[PreparedImage],
    params: dict[str, object],
    dataset_version: str,
    split: RunSplit,
) -> BaselineRunResult:
    ok = [p for p in prepared if p.status == "ok" and p.features is not None]
    create_run(conn, run_id, baseline.method, dict(params), dataset_version, split)
    decisions: dict[str, Decision] = {}
    total_ms = 0.0
    for image in ok:
        assert image.features is not None
        start = time.perf_counter()
        decision = baseline.predict(image.features)
        predict_ms = (time.perf_counter() - start) * 1000
        # The rule needs the features, so its latency includes feature extraction.
        total_ms += predict_ms + (image.feature_ms if baseline.method == "baseline_rule" else 0)
        decisions[image.item.image_id] = decision
        insert_prediction(
            conn,
            PredictionRow(
                run_id=run_id,
                image_id=image.item.image_id,
                predicted_label=decision.predicted_label,
                triage=decision.triage,
                reason=decision.reason,
                score=decision.score,
            ),
        )
    metrics = _metrics(prepared, decisions)
    latency = total_ms / len(ok) if ok else 0.0
    finish_run(
        conn,
        run_id,
        RunMetrics(
            n_images=len(ok),
            recall=metrics.recall if metrics else None,
            precision=metrics.precision if metrics else None,
            accuracy=metrics.accuracy if metrics else None,
            f1=metrics.f1 if metrics else None,
            auc=metrics.auc if metrics else None,
            uncertain_rate=0.0 if ok else None,  # baselines never answer "uncertain"
        ),
    )
    update_run_params(conn, run_id, {**params, "latency_ms_per_image": round(latency, 3)})
    return BaselineRunResult(run_id, baseline.method, metrics, latency, decisions)


def _write_csv(
    path: Path, prepared: list[PreparedImage], rule: BaselineRunResult, majority: BaselineRunResult
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "image_id",
        "file_name",
        "true_class",
        "label",
        "status",
        "reason",
        "lesion_area_px",
        "perimeter_px",
        "irregularity",
        "mean_intensity",
        "rule_label",
        "rule_triage",
        "rule_reason",
        "majority_label",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for image in prepared:
            f = image.features
            rule_decision = rule.decisions.get(image.item.image_id)
            majority_decision = majority.decisions.get(image.item.image_id)
            writer.writerow(
                {
                    "image_id": image.item.image_id,
                    "file_name": image.item.path.name,
                    "true_class": image.item.true_class or "",
                    "label": "" if image.item.label is None else image.item.label,
                    "status": image.status,
                    "reason": image.reason,
                    "lesion_area_px": f.lesion_area_px if f else "",
                    "perimeter_px": f.perimeter_px if f else "",
                    "irregularity": ""
                    if not f or f.irregularity is None
                    else f"{f.irregularity:.4f}",
                    "mean_intensity": f"{f.mean_intensity:.2f}" if f else "",
                    "rule_label": rule_decision.predicted_label if rule_decision else "",
                    "rule_triage": rule_decision.triage if rule_decision else "",
                    "rule_reason": rule_decision.reason if rule_decision else "",
                    "majority_label": majority_decision.predicted_label
                    if majority_decision
                    else "",
                }
            )


def run_baselines(
    conn: sqlite3.Connection,
    items: list[BaselineItem],
    split: RunSplit,
    dataset_version: str,
    config: BaselineConfig,
    csv_path: Path,
) -> BaselineReport:
    """Run the rule baseline and the majority baseline on ``items`` (one run each)."""
    rule = ShapeRuleBaseline(min_area=config.min_area, irregularity_t=config.irregularity_t)
    majority = MajorityBaseline()
    rule_run_id = new_run_id(rule.method)
    majority_run_id = new_run_id(majority.method)
    source = items[0].source if items else "unknown"
    common: dict[str, object] = {"source": source, "smoke": False, "n_parameters": 0}
    rule_params: dict[str, object] = {
        **common,
        "dark_threshold": config.dark_threshold,
        "min_area": config.min_area,
        "irregularity_t": config.irregularity_t,
        "image_size": config.image_size,
    }
    with transaction(conn):
        prepared = [prepare_image(conn, item, config, run_id=rule_run_id) for item in items]
        rule_result = _run_one(
            conn, rule, rule_run_id, prepared, rule_params, dataset_version, split
        )
        majority_result = _run_one(
            conn, majority, majority_run_id, prepared, common, dataset_version, split
        )
    _write_csv(csv_path, prepared, rule_result, majority_result)
    return BaselineReport(prepared, [rule_result, majority_result], csv_path)


def synthetic_items(synthetic_dir: Path, split: str | None = None) -> list[BaselineItem]:
    """The synthetic images (optionally one split) as baseline inputs."""
    from breastcancer.data.synthetic import read_metadata

    items: list[BaselineItem] = []
    for record in read_metadata(synthetic_dir):
        if split is not None and record.split != split:
            continue
        items.append(
            BaselineItem(
                path=synthetic_dir / record.file_name,
                image_id=record.image_id,
                source="synthetic",
                true_class=record.true_class,  # type: ignore[arg-type]
                label=record.label,
                split=record.split,  # type: ignore[arg-type]
            )
        )
    return items


def busi_items(splits_csv: Path, split: str) -> list[BaselineItem]:
    """BUSI images of one split, read from the frozen ``splits.csv`` (task 04)."""
    from breastcancer.config import PROJECT_ROOT

    items: list[BaselineItem] = []
    with splits_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            path = Path(row["file_path"])
            items.append(
                BaselineItem(
                    path=path if path.is_absolute() else PROJECT_ROOT / path,
                    image_id=row["image_id"],
                    source="BUSI",
                    true_class=row["true_class"],  # type: ignore[arg-type]
                    label=int(row["label"]),
                    split=row["split"],  # type: ignore[arg-type]
                )
            )
    return items
