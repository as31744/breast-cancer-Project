"""Training tests: CPU only, random weights (no downloads), tiny tensors."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import torch
from torch import nn

from breastcancer.config import PROJECT_ROOT, get_settings
from breastcancer.data.files import resolve_from_root
from breastcancer.db.connection import connect
from breastcancer.db.repository import get_run, list_predictions
from breastcancer.models.factory import build_model, count_parameters
from breastcancer.training.checkpoint import load_checkpoint, load_model, save_checkpoint
from breastcancer.training.class_weights import class_weights
from breastcancer.training.early_stopping import EarlyStopping
from breastcancer.training.loop import make_loss, train, train_step


@pytest.mark.slow
@pytest.mark.parametrize("name", ["resnet101", "vit_b16"])
def test_factory_head_outputs_one_logit(name: str) -> None:
    model = build_model(name, pretrained=False)  # type: ignore[arg-type]
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)
    assert count_parameters(model) > 1_000_000


def test_factory_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("alexnet", pretrained=False)  # type: ignore[arg-type]


def _toy_model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 1))


def test_one_step_changes_parameters_and_reduces_loss() -> None:
    model = _toy_model()
    torch.manual_seed(1)
    images = torch.randn(8, 3, 4, 4)
    labels = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    before = [p.detach().clone() for p in model.parameters()]

    with torch.no_grad():
        loss_before = loss_fn(model(images).squeeze(1), labels.float()).item()
    train_step(model, images, labels, loss_fn, optimizer)
    with torch.no_grad():
        loss_after = loss_fn(model(images).squeeze(1), labels.float()).item()

    assert any(not torch.equal(b, a) for b, a in zip(before, model.parameters(), strict=True))
    assert loss_after < loss_before


def test_early_stopping_triggers_after_patience() -> None:
    stopper = EarlyStopping(patience=3)
    improved = [
        stopper.step(loss, epoch) for epoch, loss in enumerate([1.0, 0.8, 0.9, 0.85, 0.95], 1)
    ]
    assert improved == [True, True, False, False, False]
    assert stopper.should_stop
    assert stopper.best_epoch == 2
    assert stopper.best_loss == pytest.approx(0.8)


def test_early_stopping_resets_on_improvement() -> None:
    stopper = EarlyStopping(patience=2)
    stopper.step(1.0, 1)
    stopper.step(1.1, 2)
    stopper.step(0.5, 3)
    assert not stopper.should_stop
    with pytest.raises(ValueError):
        EarlyStopping(patience=0)


def test_class_weighted_loss_uses_pos_weight() -> None:
    weights = class_weights([0, 0, 0, 1])  # w0 = 2/3, w1 = 2 -> pos_weight = 3
    loss_fn = make_loss(weights, torch.device("cpu"))
    assert loss_fn.pos_weight is not None
    assert loss_fn.pos_weight.item() == pytest.approx(3.0)
    # A missed cancer (label 1, logit 0) costs 3x as much as a false alarm (label 0, logit 0).
    zero = torch.zeros(1)
    missed = loss_fn(zero, torch.ones(1)).item()
    false_alarm = loss_fn(zero, torch.zeros(1)).item()
    assert missed == pytest.approx(3 * false_alarm)


@pytest.mark.slow
def test_checkpoint_round_trip_gives_same_outputs(tmp_path: Path) -> None:
    model = build_model("resnet101", pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected = model(x)
    path = save_checkpoint(tmp_path / "ckpt.pt", model, {"model_name": "resnet101", "epoch": 3})
    loaded, metadata = load_model(path)
    with torch.no_grad():
        actual = loaded(x)
    assert torch.allclose(expected, actual)
    assert metadata["epoch"] == 3
    assert load_checkpoint(path)[1]["model_name"] == "resnet101"


def test_checkpoint_requires_model_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path / "x.pt", _toy_model(), {})


@pytest.mark.slow
def test_tiny_training_run_end_to_end(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BC_IMG_SIZE", "64")  # ResNet accepts small inputs; keeps the test fast
    get_settings.cache_clear()
    result = train(
        "resnet101",
        epochs=1,
        lr=1e-3,
        batch_size=4,
        limit=8,
        source="synthetic",
        pretrained=False,
        device_name="cpu",
        patience=5,
    )
    assert result.smoke
    assert Path(result.checkpoint_path).exists()
    assert 0.0 <= result.thresholds.t_low < result.thresholds.t_high <= 1.0

    conn: sqlite3.Connection = connect(get_settings().paths.db_path)
    run = get_run(conn, result.run_id)
    assert run is not None
    assert run.method == "resnet101"
    assert run.split == "val"
    assert run.params["smoke"] is True
    assert run.params["patience"] == 5  # the explicit value wins over the config default
    assert run.params["t_low"] == result.thresholds.t_low
    # Stored relative to the project root when possible; it must point at the same file.
    assert run.checkpoint_path is not None
    stored = resolve_from_root(run.checkpoint_path, PROJECT_ROOT)
    assert stored.resolve() == Path(result.checkpoint_path).resolve()
    predictions = list_predictions(conn, result.run_id)
    assert len(predictions) == 6  # synthetic val split: 2 per class
    assert all(p.probability is not None and 0 <= p.probability <= 1 for p in predictions)
    conn.close()

    metadata = load_checkpoint(Path(result.checkpoint_path))[1]
    assert metadata["thresholds"]["t_low"] == result.thresholds.t_low
    assert metadata["class_weights"] == run.params["class_weights"]
    assert "git_commit" in metadata
