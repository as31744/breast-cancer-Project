"""Command line interface: ``bc``.

Heavy libraries (torch, torchvision, sklearn) are imported inside the commands, so that
``bc --help`` stays fast.
"""

from __future__ import annotations

import sqlite3

import typer
from rich.table import Table

from breastcancer import __version__
from breastcancer.config import get_settings
from breastcancer.logging_utils import console, setup_logging

app = typer.Typer(
    help="Breast Cancer ultrasound classifier (Po/Jo) - project CLI.",
    no_args_is_help=True,
    add_completion=False,
)
db_app = typer.Typer(help="Database commands.", no_args_is_help=True)
app.add_typer(db_app, name="db")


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


def _not_implemented(task: str) -> None:
    console.print(f"not implemented yet (task {task})")


@app.command()
def train() -> None:
    """Train ResNet-101 or ViT-B/16 (task 05)."""
    _not_implemented("05")


if __name__ == "__main__":  # pragma: no cover
    app()
