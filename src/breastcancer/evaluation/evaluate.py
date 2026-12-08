"""Evaluate a trained model on val (any time) or on test (once, with ``--final``).

The test split is sacred (CLAUDE.md §7.3): thresholds and the model choice come from val only,
and the test split is opened only through :func:`evaluate_run` with ``final=True``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from breastcancer.config import PROJECT_ROOT, Settings, get_settings
from breastcancer.data.dataset import DataSource, UltrasoundDataset
from breastcancer.data.files import dataset_version, resolve_from_root
from breastcancer.data.registry import register_records
from breastcancer.data.transforms import build_transforms
from breastcancer.db.connection import connect, transaction
from breastcancer.db.repository import (
    PredictionRow,
    RunMetrics,
    RunRow,
    create_run,
    finish_run,
    get_image,
    get_run,
    insert_prediction,
    list_runs,
    new_run_id,
)
from breastcancer.device import get_device
from breastcancer.evaluation.gradcam import mask_overlap, overlay, resnet_gradcam
from breastcancer.evaluation.metrics import (
    BinaryMetrics,
    metrics_from_probabilities,
    uncertain_rate,
)
from breastcancer.evaluation.reports import plot_confusion_matrix, plot_roc
from breastcancer.inference.triage import triage
from breastcancer.logging_utils import get_logger
from breastcancer.training.checkpoint import load_model
from breastcancer.training.loop import predict_probabilities

log = get_logger(__name__)


class TestSetGuardError(PermissionError):
    """Raised when the test split is requested without ``--final``."""

    __test__ = False  # not a pytest test class


def run_data_source(run: RunRow) -> DataSource:
    """Which data a model run was trained on."""
    return "synthetic" if str(run.params.get("source", "busi")).lower() == "synthetic" else "busi"


def check_split_access(split: str, final: bool) -> None:
    """Refuse the test split unless ``final`` is set."""
    if split not in {"val", "test"}:
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    if split == "test" and not final:
        raise TestSetGuardError(
            "Refusing to use the test split. The test set is used exactly once, at the end "
            "(week 5): `bc evaluate --split test --final`."
        )


@dataclass
class EvaluationResult:
    """Metrics and artefacts of one evaluation."""

    source_run_id: str
    split: str
    metrics: BinaryMetrics
    uncertain_rate: float | None
    t_low: float
    t_high: float
    ms_per_image: float
    reports: list[Path] = field(default_factory=list)
    recorded_run_id: str | None = None  # set for the final test evaluation


def choose_best_model_run(settings: Settings | None = None) -> RunRow | None:
    """The model run to use when none is given: the real (non-smoke) val run with the highest
    val AUC. Uses val only, never test."""
    settings = settings or get_settings()
    conn = connect(settings.paths.db_path)
    try:
        candidates = [
            run
            for method in ("resnet101", "vit_b16")
            for run in list_runs(conn, method=method, split="val")
            if not run.params.get("smoke") and run.checkpoint_path
        ]
    finally:
        conn.close()
    if not candidates:
        return None
    return max(candidates, key=lambda run: run.auc if run.auc is not None else -math.inf)


def _load_run(run_id: str, settings: Settings) -> RunRow:
    conn = connect(settings.paths.db_path)
    try:
        run = get_run(conn, run_id)
    finally:
        conn.close()
    if run is None:
        raise KeyError(f"run {run_id!r} not found in {settings.paths.db_path}")
    if not run.checkpoint_path:
        raise ValueError(f"run {run_id!r} has no checkpoint (baselines cannot be re-evaluated)")
    return run


def evaluate_run(
    run_id: str,
    split: str = "val",
    final: bool = False,
    settings: Settings | None = None,
    device_name: str | None = None,
    batch_size: int = 16,
) -> EvaluationResult:
    """Evaluate the checkpoint of ``run_id`` with its stored thresholds and write reports.

    With ``split="test", final=True`` the result is also recorded as a new ``model_runs``
    row with ``split = 'test'`` (plus its predictions).
    """
    check_split_access(split, final)
    settings = settings or get_settings()
    run = _load_run(run_id, settings)
    device = get_device(device_name)
    model, metadata = load_model(resolve_from_root(str(run.checkpoint_path), PROJECT_ROOT), device)
    thresholds: dict[str, Any] = metadata.get("thresholds", {})
    t_low = float(thresholds.get("t_low", settings.thresholds.t_low))
    t_high = float(thresholds.get("t_high", settings.thresholds.t_high))
    source = run_data_source(run)
    limit = run.params.get("limit")
    img_size = int(metadata.get("img_size", settings.img_size))

    if split == "test":
        log.warning("THE TEST SET IS NOW USED (final evaluation). Do not tune anything after this.")
    dataset = UltrasoundDataset(
        split,
        build_transforms(img_size, train=False),
        limit=limit,
        source=source,
        settings=settings,
        allow_test=split == "test" and final,
    )
    loader: DataLoader[tuple[torch.Tensor, int]] = DataLoader(dataset, batch_size=batch_size)
    probs, labels, _, ms_per_image = predict_probabilities(model, loader, device)
    metrics = metrics_from_probabilities(labels, probs)
    unc = uncertain_rate(probs, t_low, t_high)

    reports_dir = settings.reports_dir
    title = f"{run.method} on {split} ({source}{', SMOKE' if run.params.get('smoke') else ''})"
    reports = [
        plot_confusion_matrix(
            metrics.confusion, title, reports_dir / f"{run_id}_{split}_confusion.png"
        )
    ]
    roc = plot_roc(labels, probs, title, reports_dir / f"{run_id}_{split}_roc.png")
    if roc is not None:
        reports.append(roc)

    result = EvaluationResult(run_id, split, metrics, unc, t_low, t_high, ms_per_image, reports)
    if split == "test":
        result.recorded_run_id = _record_test_run(
            run, dataset, probs, metrics, unc, t_low, t_high, ms_per_image, settings
        )
    return result


def _record_test_run(
    run: RunRow,
    dataset: UltrasoundDataset,
    probs: list[float],
    metrics: BinaryMetrics,
    unc: float | None,
    t_low: float,
    t_high: float,
    ms_per_image: float,
    settings: Settings,
) -> str:
    test_run_id = new_run_id(run.method)
    source = dataset.source
    index_file = (
        settings.splits_csv if source == "busi" else settings.synthetic_dir / "metadata.csv"
    )
    params = {
        "source_run_id": run.run_id,
        "final": True,
        "smoke": bool(run.params.get("smoke", False)),
        "source": source,
        "limit": run.params.get("limit"),
        "t_low": t_low,
        "t_high": t_high,
        "latency_ms_per_image": round(ms_per_image, 3),
        "n_parameters": run.params.get("n_parameters"),
    }
    conn = connect(settings.paths.db_path)
    try:
        usable = register_records(
            conn, dataset.records, "BUSI" if source == "busi" else "synthetic"
        )
        with transaction(conn):
            create_run(
                conn, test_run_id, run.method, params, dataset_version(source, index_file),
                "test", run.checkpoint_path,
            )  # fmt: skip
            for record, p in zip(dataset.records, probs, strict=True):
                if record.image_id in usable:
                    insert_prediction(
                        conn,
                        PredictionRow(
                            run_id=test_run_id,
                            image_id=record.image_id,
                            probability=p,
                            predicted_label=1 if p >= 0.5 else 0,
                            triage=triage(p, t_low, t_high),
                            reason=f"p = {p:.3f}; T_LOW = {t_low:.2f}, T_HIGH = {t_high:.2f}",
                        ),
                    )
            finish_run(
                conn,
                test_run_id,
                RunMetrics(
                    n_images=metrics.n,
                    recall=metrics.recall,
                    precision=metrics.precision,
                    accuracy=metrics.accuracy,
                    f1=metrics.f1,
                    auc=metrics.auc,
                    uncertain_rate=unc,
                ),
            )
    finally:
        conn.close()
    return test_run_id


def gradcam_grid(
    run_id: str,
    n: int = 8,
    split: str = "val",
    settings: Settings | None = None,
    device_name: str | None = None,
) -> Path:
    """Save a grid of Grad-CAM overlays for ``n`` images of ``split`` (cancers first)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check_split_access(split, final=False)
    settings = settings or get_settings()
    run = _load_run(run_id, settings)
    if run.method != "resnet101":
        raise ValueError("Grad-CAM is implemented for ResNet-101 runs only")
    device = get_device(device_name)
    model, metadata = load_model(resolve_from_root(str(run.checkpoint_path), PROJECT_ROOT), device)
    cam = resnet_gradcam(model)
    img_size = int(metadata.get("img_size", settings.img_size))
    source = run_data_source(run)
    dataset = UltrasoundDataset(
        split,
        build_transforms(img_size),
        source=source,
        settings=settings,
    )
    records = sorted(dataset.records, key=lambda r: (-r.label, r.image_id))[:n]

    conn = connect(settings.paths.db_path)
    cols = min(4, max(1, len(records)))
    rows = max(1, math.ceil(len(records) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.5 * rows), squeeze=False)
    try:
        for ax in axes.flat:
            ax.axis("off")
        for ax, record in zip(axes.flat, records, strict=False):
            with Image.open(record.path) as opened:
                image = opened.convert("RGB")
            tensor = dataset.transform(image).unsqueeze(0).to(device)
            heat = cam(tensor)
            with torch.no_grad():
                p = float(torch.sigmoid(model(tensor)[0, 0]).item())
            iou_text = "no mask"
            stored = get_image(conn, record.image_id)
            if stored is not None and stored.mask_path:
                mask_file = PROJECT_ROOT / stored.mask_path
                if mask_file.exists():
                    with Image.open(mask_file) as mask_image:
                        iou = mask_overlap(heat, np.asarray(mask_image.convert("L")))
                    iou_text = "IoU n/a" if iou is None else f"IoU {iou:.2f}"
            ax.imshow(overlay(image, heat))
            ax.set_title(
                f"{record.true_class} | p={p:.2f} | {iou_text}", fontsize=8, color="#191919"
            )
    finally:
        conn.close()
    smoke = " (SMOKE RUN: untrained weights)" if run.params.get("smoke") else ""
    fig.suptitle(f"Grad-CAM, {run_id}{smoke}", fontsize=9, color="#191919")
    out = settings.reports_dir / f"gradcam_{run_id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out
