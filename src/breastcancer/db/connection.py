"""Opening the SQLite database and running transactions."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from breastcancer.config import PROJECT_ROOT

SCHEMA_PATH = PROJECT_ROOT / "schema" / "schema.sql"


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create all tables if they do not exist yet (safe to call repeatedly)."""
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open (and if needed create) the database, apply the schema, enable foreign keys.

    Rows come back as ``sqlite3.Row`` so columns can be read by name: ``row["label"]``.
    Pass ``":memory:"`` for a throw-away in-memory database.
    """
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    # SQLite does not enforce foreign keys unless asked to, on every connection.
    conn.execute("PRAGMA foreign_keys = ON")
    apply_schema(conn)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Commit everything done inside the ``with`` block, or roll it all back on error."""
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()
