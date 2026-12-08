"""Evaluation tests: metrics, triage, threshold tuning, test guard, comparison, Grad-CAM."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from breastcancer.cli import app
from breastcancer.config import get_settings
from breastcancer.db.repository import RunMetrics, create_run, finish_run
from breastcancer.evaluation.compare import NOT_MEASURED, select_runs, to_markdown, write_comparison
from breastcancer.evaluation.evaluate import (
    TestSetGuardError,
    check_split_access,
    evaluate_run,
    gradcam_grid,
)
from breastcancer.evaluation.gradcam import GradCAM, mask_overlap, overlay, resnet_gradcam
from breastcancer.evaluation.metrics import (
    binary_metrics,
    confusion_counts,
    metrics_from_probabilities,
    uncertain_rate,
)
from breastcancer.evaluation.reports import plot_comparison, plot_confusion_matrix, plot_roc
from breastcancer.evaluation.thresholds import tune_thresholds
from breastcancer.inference.triage import triage

# --------------------------------------------------------------------------- metrics


def test_metrics_on_hand_made_example() -> None:
    # y = [1, 1, 0, 0], p = [0.9, 0.4, 0.2, 0.7] -> predictions at 0.5: [1, 0, 0, 1]
    m = metrics_from_probabilities([1, 1, 0, 0], [0.9, 0.4, 0.2, 0.7])
    assert (m.confusion.tp, m.confusion.fn, m.confusion.fp, m.confusion.tn) == (1, 1, 1, 1)
    assert m.recall == 0.5
    assert m.accuracy == 0.5
    assert m.precision == 0.5
    assert m.f1 == 0.5
    # AUC by hand: of the 4 (cancer, no-cancer) pairs, 3 are ranked correctly.
    assert m.auc == pytest.approx(0.75)


def test_confusion_matrix_layout() -> None:
    counts = confusion_counts([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])
    assert counts.as_matrix() == [[1, 1], [1, 2]]


def test_undefined_metrics_are_none_not_zero() -> None:
    m = binary_metrics([0, 0, 1], [0, 0, 0])
    assert m.precision is None  # no "Po" answers at all
    assert m.recall == 0.0
    only_negatives = binary_metrics([0, 0], [0, 1], scores=[0.1, 0.9])
    assert only_negatives.recall is None
    assert only_negatives.auc is None


def test_metrics_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        confusion_counts([0, 1], [0])
    with pytest.raises(ValueError):
        confusion_counts([0, 2], [0, 1])


def test_uncertain_rate_uses_open_interval() -> None:
    assert uncertain_rate([0.1, 0.5, 0.9, 0.35, 0.65], 0.35, 0.65) == pytest.approx(0.2)
    assert uncertain_rate([], 0.35, 0.65) is None


# --------------------------------------------------------------------------- triage


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (0.35, "no"),
        (0.65, "yes"),
        (0.50, "uncertain"),
        (0.0, "no"),
        (1.0, "yes"),
        (0.3501, "uncertain"),
    ],
)
def test_triage_boundaries_with_default_thresholds(p: float, expected: str) -> None:
    assert triage(p, 0.35, 0.65) == expected


def test_triage_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        triage(1.2, 0.35, 0.65)
    with pytest.raises(ValueError):
        triage(0.5, 0.7, 0.6)


# --------------------------------------------------------------------------- thresholds


def _synthetic_scores(seed: int = 0) -> tuple[list[int], list[float]]:
    rng = np.random.default_rng(seed)
    negatives = rng.beta(2, 5, size=200)
    positives = rng.beta(5, 2, size=80)
    y = [0] * len(negatives) + [1] * len(positives)
    return y, [float(v) for v in np.concatenate([negatives, positives])]


def test_threshold_tuner_meets_both_constraints() -> None:
    y, p = _synthetic_scores()
    choice = tune_thresholds(y, p)
    assert choice.tuned
    assert 0.0 <= choice.t_low < choice.t_high < 1.0
    positives = np.array(p)[np.array(y) == 1]
    assert np.mean(positives > choice.t_low) >= 0.85  # at most 15 % of cancers sent to "no"
    assert uncertain_rate(p, choice.t_low, choice.t_high) <= 0.20 + 1e-9
    assert choice.uncertain_rate == pytest.approx(uncertain_rate(p, choice.t_low, choice.t_high))


def test_threshold_tuner_t_low_is_the_largest_valid_value() -> None:
    y, p = _synthetic_scores(1)
    choice = tune_thresholds(y, p)
    positives = np.array(p)[np.array(y) == 1]
    assert np.mean(positives > choice.t_low + 0.01) < 0.85


def test_threshold_tuner_band_options() -> None:
    y, p = _synthetic_scores(2)
    widest = tune_thresholds(y, p, band="widest")
    narrowest = tune_thresholds(y, p, band="narrowest")
    assert narrowest.t_low == widest.t_low
    assert narrowest.t_high == pytest.approx(widest.t_low + 0.01)
    assert widest.t_high >= narrowest.t_high


def test_threshold_tuner_falls_back_when_impossible() -> None:
    no_cancers = tune_thresholds([0, 0, 0], [0.1, 0.2, 0.3])
    assert (no_cancers.t_low, no_cancers.t_high, no_cancers.tuned) == (0.35, 0.65, False)
    # 20 of 50 images sit at p = 0.555: any band above T_LOW = 0.55 holds 40 % of the images.
    y = [1] * 20 + [0] * 30
    p = [0.555] * 20 + [0.1] * 30
    crowded = tune_thresholds(y, p)
    assert not crowded.tuned
    assert "uncertain" in crowded.message


# --------------------------------------------------------------------------- test guard


def test_test_split_guard() -> None:
    with pytest.raises(TestSetGuardError, match="--final"):
        check_split_access("test", final=False)
    check_split_access("test", final=True)
    check_split_access("val", final=False)
    with pytest.raises(ValueError):
        check_split_access("train", final=False)


def test_cli_evaluate_refuses_test_without_final(isolated_settings: Path) -> None:
    result = CliRunner().invoke(app, ["evaluate", "--run", "anything", "--split", "test"])
    assert result.exit_code == 2
    assert "--final" in result.output


# --------------------------------------------------------------------------- comparison


def _add_run(conn: sqlite3.Connection, run_id: str, method: str, source: str, smoke: bool) -> None:
    params = {"source": source, "smoke": smoke, "latency_ms_per_image": 12.5, "n_parameters": 0}
    create_run(conn, run_id, method, params, f"{source}-abc", "val")  # type: ignore[arg-type]
    finish_run(conn, run_id, RunMetrics(n_images=10, recall=0.9, accuracy=0.8, precision=0.7))


def test_compare_prefers_busi_and_marks_missing(conn: sqlite3.Connection, tmp_path: Path) -> None:
    _add_run(conn, "rule-syn", "baseline_rule", "synthetic", False)
    _add_run(conn, "rule-busi", "baseline_rule", "BUSI", False)
    _add_run(conn, "res-smoke", "resnet101", "synthetic", True)
    rows = {row.method: row for row in select_runs(conn, "val")}
    assert rows["baseline_rule"].run is not None
    assert rows["baseline_rule"].run.run_id == "rule-busi"
    assert rows["vit_b16"].run is None
    text = to_markdown(list(rows.values()), "val")
    assert NOT_MEASURED in text
    assert "resnet101 (smoke)" in text
    assert "different data" in text  # busi and synthetic rows mixed
    md, csv_path = write_comparison(list(rows.values()), "val", tmp_path)
    assert md.exists() and csv_path.exists()
    only_synthetic = {r.method: r for r in select_runs(conn, "val", source="synthetic")}
    assert only_synthetic["baseline_rule"].run is not None
    assert only_synthetic["baseline_rule"].run.run_id == "rule-syn"


def test_compare_cli_runs_on_empty_database(isolated_settings: Path) -> None:
    result = CliRunner().invoke(app, ["compare", "--split", "val"])
    assert result.exit_code == 0, result.output
    text = (isolated_settings / "artifacts" / "reports" / "compare_val.md").read_text("utf-8")
    assert text.count(NOT_MEASURED) >= 4


# --------------------------------------------------------------------------- charts


def test_report_charts_are_written(tmp_path: Path) -> None:
    counts = confusion_counts([0, 1, 1, 0], [0, 1, 0, 1])
    assert plot_confusion_matrix(counts, "cm", tmp_path / "cm.png").exists()
    roc = plot_roc([0, 1, 1, 0], [0.1, 0.8, 0.4, 0.3], "roc", tmp_path / "roc.png")
    assert roc is not None and roc.exists()
    assert plot_roc([1, 1], [0.2, 0.3], "roc", tmp_path / "none.png") is None
    bars = plot_comparison(["a", "b"], [0.9, 0.5], [0.8, 0.7], 0.85, "t", tmp_path / "c.png")
    assert bars is not None and bars.exists()
    assert plot_comparison([], [], [], 0.85, "t", tmp_path / "empty.png") is None


# --------------------------------------------------------------------------- Grad-CAM


def _tiny_resnet() -> torch.nn.Module:
    from torchvision.models import resnet18

    torch.manual_seed(0)
    model: torch.nn.Module = resnet18(weights=None, num_classes=1)
    return model


def test_gradcam_shape_and_range() -> None:
    model = _tiny_resnet()
    model.train()
    heat = resnet_gradcam(model)(torch.randn(1, 3, 64, 64))
    assert heat.shape == (64, 64)
    assert heat.min() >= 0.0 and heat.max() <= 1.0
    assert model.training  # the previous mode is restored after Grad-CAM


def test_gradcam_rejects_batches_and_non_resnets() -> None:
    cam = GradCAM(_tiny_resnet(), _tiny_resnet().layer4)
    with pytest.raises(ValueError):
        cam(torch.randn(2, 3, 64, 64))
    with pytest.raises(ValueError):
        resnet_gradcam(torch.nn.Linear(2, 1))


def test_overlay_and_mask_overlap() -> None:
    from PIL import Image

    heat = np.zeros((10, 10), dtype=np.float32)
    heat[:2, :] = 1.0  # hottest 20 % = first two rows
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:2, :] = 255
    assert mask_overlap(heat, mask) == pytest.approx(1.0)
    mask_half = np.zeros((10, 10), dtype=np.uint8)
    mask_half[:4, :] = 255
    assert mask_overlap(heat, mask_half) == pytest.approx(0.5)
    assert mask_overlap(heat, np.zeros((10, 10), dtype=np.uint8)) is None
    assert mask_overlap(heat, np.full((20, 20), 255, dtype=np.uint8)) == pytest.approx(0.2)
    blended = overlay(Image.new("L", (30, 30), 100), heat)
    assert blended.size == (10, 10)
    assert blended.mode == "RGB"


# --------------------------------------------------------------------------- end to end


@pytest.mark.slow
def test_evaluate_gradcam_and_final_test_on_a_tiny_run(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from breastcancer.training.loop import train

    monkeypatch.setenv("BC_IMG_SIZE", "64")
    get_settings.cache_clear()
    result = train(
        "resnet101", epochs=1, lr=1e-3, batch_size=4, limit=8, source="synthetic",
        pretrained=False, device_name="cpu",
    )  # fmt: skip

    val = evaluate_run(result.run_id, "val", device_name="cpu")
    assert val.metrics.n == 6
    assert val.recorded_run_id is None
    assert all(path.exists() for path in val.reports)

    grid = gradcam_grid(result.run_id, n=4, device_name="cpu")
    assert grid.exists()

    with pytest.raises(TestSetGuardError):
        evaluate_run(result.run_id, "test", final=False)
    final = evaluate_run(result.run_id, "test", final=True, device_name="cpu")
    assert final.recorded_run_id is not None
    runner = CliRunner()
    compared = runner.invoke(app, ["compare", "--split", "test"])
    assert compared.exit_code == 0, compared.output
    text = (isolated_settings / "artifacts" / "reports" / "compare_test.md").read_text("utf-8")
    assert "resnet101 (smoke)" in text
