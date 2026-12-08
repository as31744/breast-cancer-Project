"""Command line interface: ``bc``.

Heavy libraries (torch, torchvision, sklearn) are imported inside the commands, so that
``bc --help`` stays fast.
"""

from __future__ import annotations

import sqlite3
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
app.add_typer(db_app, name="db")
app.add_typer(baseline_app, name="baseline")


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
    from pathlib import Path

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


def _not_implemented(task: str) -> None:
    console.print(f"not implemented yet (task {task})")


@app.command()
def train() -> None:
    """Train ResNet-101 or ViT-B/16 (task 05)."""
    _not_implemented("05")


if __name__ == "__main__":  # pragma: no cover
    app()
