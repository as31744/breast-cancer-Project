"""Command line interface: ``bc``.

Heavy libraries (torch, torchvision, sklearn) are imported inside the commands, so that
``bc --help`` stays fast.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.table import Table

from breastcancer import __version__
from breastcancer.config import get_settings
from breastcancer.logging_utils import console, setup_logging

if TYPE_CHECKING:
    from breastcancer.baseline.run import BaselineReport
    from breastcancer.db.repository import RunSplit

app = typer.Typer(
    help="Breast Cancer ultrasound classifier (Po/Jo) - project CLI.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Database commands.", no_args_is_help=True)
baseline_app = typer.Typer(help="Non-AI baselines.", no_args_is_help=True)
data_app = typer.Typer(help="BUSI data pipeline.", no_args_is_help=True)
app.add_typer(db_app, name="db")
app.add_typer(baseline_app, name="baseline")
app.add_typer(data_app, name="data")


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging.")) -> None:
    setup_logging("DEBUG" if verbose else "INFO")


def _open_db() -> sqlite3.Connection:
    from breastcancer.db.connection import connect

    return connect(get_settings().paths.db_path)


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"breastcancer {__version__}")


# --------------------------------------------------------------------------- db


@db_app.command("init")
def db_init() -> None:
    """Create the SQLite database (idempotent)."""
    conn = _open_db()
    conn.close()
    console.print(f"Database ready: {get_settings().paths.db_path}")


@db_app.command("show")
def db_show() -> None:
    """Show row counts per table and the last 5 runs."""
    from breastcancer.db.repository import list_runs, table_counts

    conn = _open_db()
    counts = Table(title=f"Tables in {get_settings().paths.db_path.name}")
    counts.add_column("table")
    counts.add_column("rows", justify="right")
    for table, n in table_counts(conn).items():
        counts.add_row(table, str(n))
    console.print(counts)

    runs = Table(title="Last 5 runs")
    for column in ("run_id", "method", "split", "n", "recall", "accuracy", "smoke", "data"):
        runs.add_column(column)
    for run in list_runs(conn, limit=5):
        runs.add_row(
            run.run_id,
            run.method,
            run.split,
            "-" if run.n_images is None else str(run.n_images),
            _fmt(run.recall),
            _fmt(run.accuracy),
            "yes" if run.params.get("smoke") else "no",
            run.dataset_version,
        )
    console.print(runs)
    conn.close()


# --------------------------------------------------------------------------- baseline


def _print_baseline_report(report: BaselineReport) -> None:
    table = Table(title="Rule baseline per image")
    for column in ("image", "class", "label", "A", "P", "irregularity", "rule", "triage", "status"):
        table.add_column(column)
    rule_run = report.runs[0]
    for image in report.prepared:
        f = image.features
        decision = rule_run.decisions.get(image.item.image_id)
        irregularity = "-" if not f or f.irregularity is None else f"{f.irregularity:.3f}"
        answer = "-" if decision is None else ("Po" if decision.predicted_label else "Jo")
        table.add_row(
            image.item.image_id,
            image.item.true_class or "-",
            "-" if image.item.label is None else str(image.item.label),
            "-" if f is None else str(f.lesion_area_px),
            "-" if f is None else str(f.perimeter_px),
            irregularity,
            answer,
            "-" if decision is None else decision.triage,
            image.status if image.status == "ok" else f"{image.status}: {image.reason}",
        )
    console.print(table)

    summary = Table(title="Baseline metrics (labelled images, real run)")
    for column in ("method", "run_id", "n", "recall", "precision", "accuracy", "f1", "auc"):
        summary.add_column(column)
    for run in report.runs:
        m = run.metrics
        summary.add_row(
            run.method,
            run.run_id,
            "-" if m is None else str(m.n),
            _fmt(m.recall if m else None),
            _fmt(m.precision if m else None),
            _fmt(m.accuracy if m else None),
            _fmt(m.f1 if m else None),
            _fmt(m.auc if m else None),
        )
    console.print(summary)
    for run in report.runs:
        if run.metrics is not None:
            c = run.metrics.confusion
            console.print(f"{run.method}: TP={c.tp} FN={c.fn} FP={c.fp} TN={c.tn}")
    console.print(f"Per-image CSV: {report.csv_path}")


@baseline_app.command("synthetic")
def baseline_synthetic() -> None:
    """Generate the 36 synthetic images and run both baselines on all of them."""
    from breastcancer.baseline.run import run_baselines, synthetic_items
    from breastcancer.data.files import dataset_version
    from breastcancer.data.synthetic import METADATA_FILE, generate, generate_test_cases

    settings = get_settings()
    out_dir = settings.synthetic_dir
    generate(out_dir, seed=settings.seed)
    generate_test_cases(out_dir / "test_cases", out_dir)
    conn = _open_db()
    report = run_baselines(
        conn,
        synthetic_items(out_dir),
        split="all",
        dataset_version=dataset_version("synthetic", out_dir / METADATA_FILE),
        config=settings.baseline,
        csv_path=settings.reports_dir / "baseline_synthetic_all_results.csv",
    )
    conn.close()
    _print_baseline_report(report)


@baseline_app.command("run")
def baseline_run(
    source: str = typer.Option("busi", help="busi or synthetic"),
    split: str = typer.Option("val", help="train or val (test only via `bc evaluate --final`)"),
) -> None:
    """Run both baselines on one split of BUSI (after `make data`) or of the synthetic set."""
    from breastcancer.baseline.run import busi_items, run_baselines, synthetic_items
    from breastcancer.data.files import dataset_version
    from breastcancer.data.synthetic import METADATA_FILE, generate

    if split not in {"train", "val"}:
        console.print(
            "[red]The test split is only used by `bc evaluate --split test --final`.[/red]"
        )
        raise typer.Exit(code=2)
    settings = get_settings()
    if source == "synthetic":
        if not (settings.synthetic_dir / METADATA_FILE).exists():
            generate(settings.synthetic_dir, seed=settings.seed)
        items = synthetic_items(settings.synthetic_dir, split)
        version = dataset_version("synthetic", settings.synthetic_dir / METADATA_FILE)
        csv_name = f"baseline_synthetic_{split}_results.csv"
    elif source == "busi":
        if not settings.splits_csv.exists():
            console.print("[red]splits.csv not found: run `make data` first.[/red]")
            raise typer.Exit(code=1)
        items = busi_items(settings.splits_csv, split)
        version = dataset_version("busi", settings.splits_csv)
        csv_name = f"baseline_{split}_results.csv"
    else:
        console.print(f"[red]unknown source {source!r}: use busi or synthetic[/red]")
        raise typer.Exit(code=2)
    conn = _open_db()
    run_split: RunSplit = "train" if split == "train" else "val"
    report = run_baselines(
        conn, items, run_split, version, settings.baseline, settings.reports_dir / csv_name
    )
    conn.close()
    _print_baseline_report(report)


@baseline_app.command("test-log")
def baseline_test_log() -> None:
    """Run the 11 Week-2 cases for real and write docs/TEST_LOG.md."""
    import tempfile

    from breastcancer.baseline.week2_cases import render_test_log, run_week2_cases
    from breastcancer.config import PROJECT_ROOT
    from breastcancer.db.repository import utc_now

    settings = get_settings()
    with tempfile.TemporaryDirectory() as workdir:
        results = run_week2_cases(Path(workdir), settings.baseline)
    text = render_test_log(results, "uv run bc baseline test-log", utc_now())
    out = PROJECT_ROOT / "docs" / "TEST_LOG.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    passed = sum(r.passed for r in results)
    console.print(f"{passed}/{len(results)} cases passed -> {out}")
    if passed != len(results):
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- data


def _busi_dir() -> Path:
    return get_settings().raw_dir / "busi"


def _ingest_summary_path() -> Path:
    return get_settings().processed_dir / "ingest_summary.json"


@data_app.command("download")
def data_download(
    force: bool = typer.Option(False, help="Download again even if the data is present."),
) -> None:
    """Download BUSI from Kaggle into data/raw/busi (needs Kaggle credentials)."""
    from breastcancer.config import PROJECT_ROOT
    from breastcancer.data.busi_download import (
        DatasetUnavailableError,
        download,
        write_blocked_file,
    )

    settings = get_settings()
    try:
        root = download(_busi_dir(), settings.busi.kaggle_handle, force=force)
    except DatasetUnavailableError as error:
        blocked = PROJECT_ROOT / "BLOCKED.md"
        write_blocked_file(blocked, str(error))
        console.print(f"[red]{error}[/red]")
        console.print(f"Wrote {blocked} with the steps to fix this.")
        raise typer.Exit(code=1) from error
    console.print(f"BUSI ready in {root}")


@data_app.command("ingest")
def data_ingest() -> None:
    """Ingest data/raw/busi into the database (masks linked, duplicates removed)."""
    from breastcancer.config import PROJECT_ROOT
    from breastcancer.data.busi_download import find_busi_root
    from breastcancer.data.ingest import ingest

    settings = get_settings()
    root = find_busi_root(_busi_dir())
    if root is None:
        console.print("[red]data/raw/busi not found: run `bc data download` first.[/red]")
        raise typer.Exit(code=1)
    conn = _open_db()
    report = ingest(conn, root, PROJECT_ROOT)
    conn.close()
    report.save(_ingest_summary_path())

    table = Table(title="BUSI ingestion (real counts)")
    table.add_column("step")
    table.add_column("count", justify="right")
    table.add_row("image files found (masks excluded)", str(report.images_found))
    table.add_row("mask files skipped", str(report.masks_skipped))
    table.add_row("invalid files", str(len(report.invalid)))
    table.add_row("exact duplicates removed", str(report.exact_duplicates))
    table.add_row("near-duplicates removed", str(report.near_duplicates))
    table.add_row("label conflicts dropped", str(report.conflicts))
    table.add_row("new images inserted", str(report.accepted_new))
    table.add_row("already in database", str(report.already_present))
    console.print(table)
    console.print(f"Raw valid images per class: {report.raw_counts}")
    console.print(f"BUSI images in the database: {report.final_counts}")
    for name, expected in settings.busi.expected_counts.items():
        found = report.raw_counts.get(name, 0)
        if found != expected:
            console.print(
                f"[yellow]Warning: {name}: found {found} images, expected {expected}.[/yellow]"
            )


@data_app.command("split")
def data_split(
    force: bool = typer.Option(False, "--force", help="Regenerate instead of reusing."),
) -> None:
    """Stratified 70/15/15 split -> data/processed/splits.csv (frozen; reused if present)."""
    from breastcancer.config import PROJECT_ROOT
    from breastcancer.data.split import split_busi

    settings = get_settings()
    conn = _open_db()
    try:
        result = split_busi(
            conn,
            settings.splits_csv,
            _busi_dir(),
            PROJECT_ROOT,
            settings.split,
            settings.seed,
            force=force,
        )
    except ValueError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    finally:
        conn.close()
    state = "reused frozen" if result.reused else "created new"
    console.print(f"{state} split with {len(result.rows)} images: {settings.splits_csv}")
    for split in ("train", "val", "test"):
        part = [r for r in result.rows if r.split == split]
        positives = sum(r.label for r in part)
        console.print(f"  {split}: {len(part)} images, {positives} malignant (label 1)")


@data_app.command("report")
def data_report() -> None:
    """Write artifacts/reports/dataset_report.md from the real counts."""
    import json

    from breastcancer.data.files import dataset_version
    from breastcancer.data.report import build_dataset_report
    from breastcancer.data.split import read_splits
    from breastcancer.db.repository import utc_now

    settings = get_settings()
    if not settings.splits_csv.exists() or not _ingest_summary_path().exists():
        console.print("[red]Run `bc data ingest` and `bc data split` first.[/red]")
        raise typer.Exit(code=1)
    summary = json.loads(_ingest_summary_path().read_text(encoding="utf-8"))
    text = build_dataset_report(
        summary,
        read_splits(settings.splits_csv),
        settings.busi.expected_counts,
        dataset_version("busi", settings.splits_csv),
        utc_now(),
    )
    out = settings.reports_dir / "dataset_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    console.print(f"Wrote {out}")


# --------------------------------------------------------------------------- train


@app.command()
def train(
    model: str = typer.Option(..., "--model", help="resnet101 or vit_b16"),
    epochs: int | None = typer.Option(None, help="Default: training.epochs (12)."),
    batch_size: int | None = typer.Option(None, help="Default: training.batch_size (16)."),
    lr: float | None = typer.Option(None, help="Default: training.lr (1e-4)."),
    limit: int | None = typer.Option(None, help="Use at most N images per split (smoke run)."),
    source: str = typer.Option("busi", help="busi or synthetic"),
    pretrained: bool = typer.Option(True, "--pretrained/--no-pretrained"),
    device: str = typer.Option("auto", help="auto, cpu, cuda or mps"),
    cosine: bool = typer.Option(True, "--cosine/--no-cosine", help="Cosine LR schedule."),
    num_workers: int = typer.Option(0, help="DataLoader worker processes."),
    patience: int | None = typer.Option(
        None, min=1, help="Early stopping: epochs without val-loss improvement. Default: 3."
    ),
) -> None:
    """Train ResNet-101 or ViT-B/16. Full training belongs in Colab; locally use --limit."""
    from breastcancer.models.factory import MODEL_NAMES
    from breastcancer.training.loop import train as run_training

    if model not in MODEL_NAMES:
        console.print(f"[red]--model must be one of {', '.join(MODEL_NAMES)}[/red]")
        raise typer.Exit(code=2)
    if source not in {"busi", "synthetic"}:
        console.print("[red]--source must be busi or synthetic[/red]")
        raise typer.Exit(code=2)
    settings = get_settings()
    try:
        result = run_training(
            model,  # type: ignore[arg-type]
            epochs=epochs or settings.training.epochs,
            lr=lr or settings.training.lr,
            batch_size=batch_size or settings.training.batch_size,
            limit=limit,
            source=source,  # type: ignore[arg-type]
            pretrained=pretrained,
            device_name=device,
            cosine=cosine,
            num_workers=num_workers,
            patience=patience,
        )
    except FileNotFoundError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    m = result.val_metrics
    console.print(
        f"run {result.run_id}: best epoch {result.best_epoch}, val recall {_fmt(m.recall)}, "
        f"val accuracy {_fmt(m.accuracy)}, AUC {_fmt(m.auc)}, "
        f"thresholds T_LOW={result.thresholds.t_low:.2f} T_HIGH={result.thresholds.t_high:.2f}"
        + (" [SMOKE RUN - not a real result]" if result.smoke else "")
    )
    console.print(f"checkpoint: {result.checkpoint_path}")


# --------------------------------------------------------------------------- evaluation


@app.command()
def evaluate(
    run: str | None = typer.Option(None, "--run", help="Model run id (default: best val AUC)."),
    split: str = typer.Option("val", help="val, or test together with --final"),
    final: bool = typer.Option(False, "--final", help="Allow the test split (use once!)."),
    with_baselines: bool = typer.Option(
        True, "--with-baselines/--no-baselines", help="Final test: also run both baselines."
    ),
    device: str = typer.Option("auto", help="auto, cpu, cuda or mps"),
) -> None:
    """Evaluate a trained model with its tuned thresholds (confusion matrix + ROC)."""
    from breastcancer.evaluation.evaluate import (
        TestSetGuardError,
        check_split_access,
        choose_best_model_run,
        evaluate_run,
    )

    try:
        check_split_access(split, final)
    except (TestSetGuardError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=2) from error
    settings = get_settings()
    if run is None:
        best = choose_best_model_run(settings)
        if best is None:
            console.print("[red]No trained (non-smoke) model run found: pass --run <id>.[/red]")
            raise typer.Exit(code=1)
        run = best.run_id
        console.print(f"Using the model with the best val AUC: {run}")
    try:
        result = evaluate_run(run, split, final, settings, device)
    except (KeyError, ValueError, FileNotFoundError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    m = result.metrics
    c = m.confusion
    console.print(
        f"{run} on {split}: n={m.n} recall={_fmt(m.recall)} precision={_fmt(m.precision)} "
        f"accuracy={_fmt(m.accuracy)} f1={_fmt(m.f1)} auc={_fmt(m.auc)} "
        f"uncertain_rate={_fmt(result.uncertain_rate)} "
        f"(T_LOW={result.t_low:.2f}, T_HIGH={result.t_high:.2f}), "
        f"{result.ms_per_image:.1f} ms/image"
    )
    console.print(f"TP={c.tp} FN={c.fn} FP={c.fp} TN={c.tn}")
    for path in result.reports:
        console.print(f"report: {path}")
    if result.recorded_run_id:
        console.print(f"[yellow]Test set used. Recorded as run {result.recorded_run_id}.[/yellow]")
        if with_baselines and settings.splits_csv.exists():
            from breastcancer.baseline.run import busi_items, run_baselines
            from breastcancer.data.files import dataset_version

            conn = _open_db()
            report = run_baselines(
                conn,
                busi_items(settings.splits_csv, "test"),
                "test",
                dataset_version("busi", settings.splits_csv),
                settings.baseline,
                settings.reports_dir / "baseline_test_results.csv",
            )
            conn.close()
            _print_baseline_report(report)


@app.command()
def compare(
    split: str = typer.Option("val", help="val (or test after the final evaluation)"),
    source: str = typer.Option("auto", help="auto (prefer BUSI, real runs), busi, synthetic"),
) -> None:
    """Compare baseline_majority, baseline_rule, resnet101 and vit_b16 on one split."""
    from breastcancer.evaluation.compare import (
        METRICS,
        NOT_MEASURED,
        method_label,
        mixes_datasets,
        select_runs,
        write_comparison,
    )
    from breastcancer.evaluation.reports import plot_comparison

    settings = get_settings()
    conn = _open_db()
    rows = select_runs(conn, split, source)
    conn.close()
    md_path, csv_path = write_comparison(rows, split, settings.reports_dir)

    table = Table(title=f"Comparison on {split}")
    for column in ("method", *METRICS, "ms/image", "params", "data"):
        table.add_column(column)
    for row in rows:
        if row.run is None:
            table.add_row(row.method, *([NOT_MEASURED] + [""] * (len(METRICS) + 2)))
            continue
        latency = row.latency_ms
        n_params = row.n_parameters
        table.add_row(
            method_label(row),
            *[_fmt(row.metric(m)) for m in METRICS],
            "-" if latency is None else f"{latency:.1f}",
            "-" if n_params is None else ("0" if n_params == 0 else f"{n_params / 1e6:.1f}M"),
            row.run.dataset_version,
        )
    console.print(table)
    if mixes_datasets(rows):
        console.print(
            "[yellow]Rows come from different datasets: compare only rows with the same "
            "data value.[/yellow]"
        )
    measured = [
        r for r in rows if r.run is not None and r.metric("recall") is not None
        and r.metric("accuracy") is not None
    ]  # fmt: skip
    chart = plot_comparison(
        [method_label(r).replace(" (smoke)", "\n(smoke)") for r in measured],
        [float(r.metric("recall") or 0.0) for r in measured],
        [float(r.metric("accuracy") or 0.0) for r in measured],
        settings.kpi.recall_yes,
        f"Recall and accuracy on {split}",
        settings.reports_dir / f"compare_{split}.png",
    )
    console.print(f"Wrote {md_path}, {csv_path}" + (f" and {chart}" if chart else ""))


@app.command()
def gradcam(
    run: str = typer.Option(..., "--run", help="ResNet-101 run id."),
    n: int = typer.Option(8, "--n", help="Number of val images."),
    device: str = typer.Option("auto", help="auto, cpu, cuda or mps"),
) -> None:
    """Grad-CAM overlays (where did ResNet-101 look?) for n val images."""
    from breastcancer.evaluation.evaluate import gradcam_grid

    try:
        path = gradcam_grid(run, n=n, device_name=device)
    except (KeyError, ValueError, FileNotFoundError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    console.print(f"Wrote {path}")


if __name__ == "__main__":  # pragma: no cover
    app()
