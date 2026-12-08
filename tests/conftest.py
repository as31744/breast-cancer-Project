"""Shared pytest fixtures."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from breastcancer.config import get_settings
from breastcancer.db.connection import connect


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """A fresh database in a temporary folder."""
    connection = connect(tmp_path / "test.db")
    yield connection
    connection.close()


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point data/, artifacts/ and the DB to a temporary folder for CLI tests."""
    monkeypatch.setenv("BC_PATHS__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BC_PATHS__ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("BC_PATHS__DB_PATH", str(tmp_path / "artifacts" / "bc.db"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()
