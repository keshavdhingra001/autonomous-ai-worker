"""SQLite storage for the simulated accounts-payable application.

Money is stored as integer cents. (vendor_norm, invoice_number) is UNIQUE and idempotency keys are
UNIQUE, so the database itself refuses duplicates even if every layer above it misbehaves.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS invoices (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    vendor          TEXT NOT NULL,
    vendor_norm     TEXT NOT NULL,
    invoice_number  TEXT NOT NULL,
    amount_cents    INTEGER NOT NULL CHECK (amount_cents > 0),
    currency        TEXT NOT NULL,
    invoice_date    TEXT NOT NULL,
    due_date        TEXT,
    status          TEXT NOT NULL DEFAULT 'unpaid',
    idempotency_key TEXT UNIQUE,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    UNIQUE (vendor_norm, invoice_number)
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """One short-lived connection per request; commits on success, rolls back on error."""
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def reset(self) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM invoices")
            conn.execute("DELETE FROM sqlite_sequence WHERE name = 'invoices'")
