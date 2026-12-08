"""Logging setup shared by the CLI and the training loop (pretty output via ``rich``)."""

from __future__ import annotations

import logging
import sys

from rich.console import Console
from rich.logging import RichHandler

# When output is redirected (CI, evidence files) use a wide console instead of 80 columns.
console = Console(width=None if sys.stdout.isatty() else 160)

_CONFIGURED = False


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger once with a ``rich`` handler."""
    global _CONFIGURED
    if _CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger (``get_logger(__name__)``)."""
    return logging.getLogger(name)
