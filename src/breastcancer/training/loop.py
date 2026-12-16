"""Training loop for ResNet-101 and ViT-B/16 (identical on CUDA, Apple MPS and CPU).

This is where the AI *learns*. Everything around it (data loading, thresholds, logging,
database) is ordinary software. Full training runs in Colab (``notebooks/train_colab.ipynb``);
locally only tiny smoke runs (``--limit``) are made.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from breastcancer.config import PROJECT_ROOT, Settings, get_settings
from breastcancer.data.dataset import DataSource, UltrasoundDataset, make_loaders
from breastcancer.data.files import dataset_version, relative_to_root
from breastcancer.data.registry import register_records
from breastcancer.db.connection import connect, transaction
from breastcancer.db.repository import (
    PredictionRow,
    RunMetrics,
    create_run,
    finish_run,
    insert_prediction,
    new_run_id,
)
from breastcancer.device import get_device, seed_everything
from breastcancer.evaluation.metrics import (
    BinaryMetrics,
    metrics_from_probabilities,
    uncertain_rate,
)
from breastcancer.evaluation.thresholds import ThresholdChoice, tune_thresholds
from breastcancer.inference.triage import triage
from breastcancer.logging_utils import get_logger
from breastcancer.models.factory import ModelName, build_model, count_parameters
from breastcancer.training.checkpoint import git_commit_hash, save_checkpoint
from breastcancer.training.class_weights import class_weights, positive_weight
from breastcancer.training.early_stopping import EarlyStopping

log = get_logger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class EpochLog:
    """Numbers logged after every epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    val_recall: float | None
    val_accuracy: float | None


@dataclass
class TrainResult:
    """Everything a finished training run produced."""

    run_id: str
    model_name: str
    best_epoch: int
    best_val_loss: float
    val_metrics: BinaryMetrics
    thresholds: ThresholdChoice
    checkpoint_path: str
    n_parameters: int
    smoke: bool
    history: list[EpochLog] = field(default_factory=list)


def make_loss(weights: torch.Tensor, device: torch.device) -> nn.BCEWithLogitsLoss:
    """Binary cross-entropy on logits; errors on "Po" images count ``w1 / w0`` times more."""
    return nn.BCEWithLogitsLoss(pos_weight=positive_weight(weights).to(device))


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 1.0,
) -> float:
    """One optimisation step on one batch. Returns the batch loss."""
    use_amp = scaler is not None  # mixed precision only on CUDA
    optimizer.zero_grad(set_to_none=True)

    # ======================= THE AI LEARNING STEP =======================
    # 1. forward:   the model looks at the images and outputs one logit each
    # 2. loss:      how wrong are these outputs compared with the true labels?
    # 3. backward:  compute, for every weight, how the loss changes with it (gradients)
    # 4. optimizer: move every weight a little in the direction that lowers the loss
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        logits = model(images).squeeze(1)  # 1. forward
        loss: torch.Tensor = loss_fn(logits, labels.float())  # 2. loss
    if scaler is not None:
        scaler.scale(loss).backward()  # type: ignore[no-untyped-call]  # 3. backward (float16)
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)  # 4. optimizer step
        scaler.update()
    else:
        loss.backward()  # type: ignore[no-untyped-call]  # 3. backward
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # avoid exploding steps
        optimizer.step()  # 4. optimizer step
    # ====================================================================
    return float(loss.item())


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    loss_fn: nn.Module | None = None,
) -> tuple[list[float], list[int], float, float]:
    """Run the model on a loader (in order). Returns probabilities, labels, mean loss
    (0 if no ``loss_fn``) and milliseconds per image."""
    model.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    total_loss, n_batches = 0.0, 0
    start = time.perf_counter()
    for images, batch_labels in loader:
        images = images.to(device)
        logits = model(images).squeeze(1).float()
        if loss_fn is not None:
            total_loss += float(loss_fn(logits, batch_labels.to(device).float()).item())
            n_batches += 1
        probabilities += torch.sigmoid(logits).cpu().tolist()
        labels += [int(y) for y in batch_labels]
    elapsed_ms = (time.perf_counter() - start) * 1000
    per_image = elapsed_ms / len(probabilities) if probabilities else 0.0
    return probabilities, labels, (total_loss / n_batches if n_batches else 0.0), per_image


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    grad_clip: float,
) -> float:
    model.train()
    losses = [
        train_step(
            model, images.to(device), labels.to(device), loss_fn, optimizer, scaler, grad_clip
        )
        for images, labels in loader
    ]
    return sum(losses) / len(losses) if losses else 0.0


def train(
    model_name: ModelName,
    epochs: int,
    lr: float,
    batch_size: int,
    limit: int | None = None,
    run_id: str | None = None,
    source: DataSource = "busi",
    pretrained: bool = True,
    settings: Settings | None = None,
    device_name: str | None = None,
    cosine: bool = True,
    num_workers: int = 0,
    patience: int | None = None,
) -> TrainResult:
    """Train one model, keep the best epoch (lowest val loss), tune the triage thresholds on
    val, save a checkpoint and record the run plus its val predictions in the database.

    A run with ``limit`` set is a **smoke run** (``params_json.smoke = true``).
    ``patience`` (epochs without val-loss improvement before stopping) defaults to
    ``training.patience`` from the config.
    """
    settings = settings or get_settings()
    if patience is None:
        patience = settings.training.patience
    run_id = run_id or new_run_id(model_name)
    smoke = limit is not None
    seed_everything(settings.seed)
    device = get_device(device_name)
    if device.type == "mps":
        log.info("Using Apple MPS; unsupported ops fall back to the CPU")
    log.info("Training %s on %s (%s data, limit=%s)", model_name, device, source, limit)

    train_loader, val_loader = make_loaders(batch_size, limit, source, settings, num_workers)
    train_set = train_loader.dataset
    val_set = val_loader.dataset
    assert isinstance(train_set, UltrasoundDataset) and isinstance(val_set, UltrasoundDataset)
    if len(train_set) % batch_size == 1:
        # BatchNorm cannot train on a last batch of one image: drop that single image.
        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            drop_last=True, generator=torch.Generator().manual_seed(settings.seed),
        )  # fmt: skip

    weights = class_weights(train_set.labels)
    model = build_model(model_name, pretrained=pretrained).to(device)
    loss_fn = make_loss(weights, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=settings.training.weight_decay
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine else None
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    stopper = EarlyStopping(patience=patience)
    best_state: dict[str, torch.Tensor] | None = None
    history: list[EpochLog] = []

    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(
            model, train_loader, device, loss_fn, optimizer, scaler, settings.training.grad_clip
        )
        probs, y, val_loss, _ = predict_probabilities(model, val_loader, device, loss_fn)
        metrics = metrics_from_probabilities(y, probs)
        history.append(EpochLog(epoch, train_loss, val_loss, metrics.recall, metrics.accuracy))
        log.info(
            "epoch %d/%d  train_loss=%.4f  val_loss=%.4f  val_recall=%s  val_accuracy=%s",
            epoch, epochs, train_loss, val_loss, _fmt(metrics.recall), _fmt(metrics.accuracy),
        )  # fmt: skip
        if stopper.step(val_loss, epoch):
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if stopper.should_stop:
            log.info("Early stopping: no val-loss improvement for %d epochs", stopper.patience)
            break
        if scheduler is not None:
            scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final validation pass with the best weights: metrics, thresholds, latency.
    probs, y, val_loss, ms_per_image = predict_probabilities(model, val_loader, device, loss_fn)
    val_metrics = metrics_from_probabilities(y, probs)
    choice = tune_thresholds(
        y, probs, recall_target=settings.kpi.recall_yes, max_uncertain=settings.kpi.uncertain_rate,
        default=(settings.thresholds.t_low, settings.thresholds.t_high),
    )  # fmt: skip
    log.info("Thresholds: %s", choice.message)

    index_file = (
        settings.splits_csv if source == "busi" else settings.synthetic_dir / "metadata.csv"
    )
    version = dataset_version(source, index_file)
    n_parameters = count_parameters(model)
    params: dict[str, Any] = {
        "model": model_name,
        "epochs": epochs,
        "epochs_run": len(history),
        "best_epoch": stopper.best_epoch,
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": settings.training.weight_decay,
        "patience": patience,
        "cosine": cosine,
        "limit": limit,
        "smoke": smoke,
        "source": source,
        "pretrained": pretrained,
        "seed": settings.seed,
        "img_size": settings.img_size,
        "device": device.type,
        "class_weights": [round(float(w), 6) for w in weights],
        "pos_weight": round(float(positive_weight(weights).item()), 6),
        "t_low": choice.t_low,
        "t_high": choice.t_high,
        "thresholds_tuned": choice.tuned,
        "thresholds_message": choice.message,
        "latency_ms_per_image": round(ms_per_image, 3),
        "n_parameters": n_parameters,
        "history": [vars(h) for h in history],
    }

    checkpoint_path = settings.checkpoints_dir / f"{run_id}.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        {
            "model_name": model_name,
            "run_id": run_id,
            "epoch": stopper.best_epoch,
            "val_metrics": {
                "loss": val_loss,
                "recall": val_metrics.recall,
                "precision": val_metrics.precision,
                "accuracy": val_metrics.accuracy,
                "f1": val_metrics.f1,
                "auc": val_metrics.auc,
            },
            "config": {k: v for k, v in params.items() if k != "history"},
            "git_commit": git_commit_hash(),
            "class_weights": params["class_weights"],
            "thresholds": {"t_low": choice.t_low, "t_high": choice.t_high, "tuned": choice.tuned},
            "img_size": settings.img_size,
            "dataset_version": version,
            "smoke": smoke,
        },
    )

    # Stored relative to the project root so the database still points at the right file
    # after artifacts/ is copied from Colab to another machine.
    _record_run(
        run_id, model_name, params, version, val_set, probs, val_metrics, choice,
        relative_to_root(checkpoint_path, PROJECT_ROOT), settings,
    )  # fmt: skip
    log.info("Saved %s and recorded run %s", checkpoint_path, run_id)
    return TrainResult(
        run_id=run_id,
        model_name=model_name,
        best_epoch=stopper.best_epoch,
        best_val_loss=stopper.best_loss,
        val_metrics=val_metrics,
        thresholds=choice,
        checkpoint_path=str(checkpoint_path),
        n_parameters=n_parameters,
        smoke=smoke,
        history=history,
    )


def _record_run(
    run_id: str,
    model_name: ModelName,
    params: dict[str, Any],
    version: str,
    val_set: UltrasoundDataset,
    probs: list[float],
    metrics: BinaryMetrics,
    choice: ThresholdChoice,
    checkpoint_path: str,
    settings: Settings,
) -> None:
    """Write the run and one prediction per val image to the database."""
    conn = connect(settings.paths.db_path)
    try:
        usable = register_records(
            conn, val_set.records, "BUSI" if val_set.source == "busi" else "synthetic"
        )
        with transaction(conn):
            create_run(conn, run_id, model_name, params, version, "val", checkpoint_path)
            for record, p in zip(val_set.records, probs, strict=True):
                if record.image_id not in usable:
                    continue
                decision = triage(p, choice.t_low, choice.t_high)
                insert_prediction(
                    conn,
                    PredictionRow(
                        run_id=run_id,
                        image_id=record.image_id,
                        probability=p,
                        predicted_label=1 if p >= 0.5 else 0,
                        triage=decision,
                        reason=(
                            f"p = {p:.3f}; T_LOW = {choice.t_low:.2f}, T_HIGH = {choice.t_high:.2f}"
                        ),
                    ),
                )
            finish_run(
                conn,
                run_id,
                RunMetrics(
                    n_images=metrics.n,
                    recall=metrics.recall,
                    precision=metrics.precision,
                    accuracy=metrics.accuracy,
                    f1=metrics.f1,
                    auc=metrics.auc,
                    uncertain_rate=uncertain_rate(probs, choice.t_low, choice.t_high),
                ),
            )
    finally:
        conn.close()


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"
