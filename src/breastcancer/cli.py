"""Command line interface: ``bc``.

Heavy libraries (torch, torchvision, sklearn) are imported inside the commands, so that
``bc --help`` stays fast.
"""

from __future__ import annotations

import typer

from breastcancer import __version__
from breastcancer.logging_utils import console, setup_logging

app = typer.Typer(
    help="Breast Cancer ultrasound classifier (Po/Jo) - project CLI.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging.")) -> None:
    setup_logging("DEBUG" if verbose else "INFO")


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"breastcancer {__version__}")


def _not_implemented(task: str) -> None:
    console.print(f"not implemented yet (task {task})")


@app.command()
def train() -> None:
    """Train ResNet-101 or ViT-B/16 (task 05)."""
    _not_implemented("05")


if __name__ == "__main__":  # pragma: no cover
    app()
