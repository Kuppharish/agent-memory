"""Immutable append-only SQLite + FTS5 event log (L2 source of truth)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL DEFAULT 'MessageLog',
    date TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'user',
    session_id TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_events_date ON events(date);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content,
    date,
    event_type,
    content='events',
    content_rowid='seq',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, content, date, event_type)
    VALUES (new.seq, new.content, new.date, new.event_type);
END;

CREATE TRIGGER IF NOT EXISTS events_ad AFTER DELETE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, content, date, event_type)
    VALUES ('delete', old.seq, old.content, old.date, old.event_type);
END;

CREATE TRIGGER IF NOT EXISTS events_au AFTER UPDATE ON events BEGIN
    INSERT INTO events_fts(events_fts, rowid, content, date, event_type)
    VALUES ('delete', old.seq, old.content, old.date, old.event_type);
    INSERT INTO events_fts(rowid, content, date, event_type)
    VALUES (new.seq, new.content, new.date, new.event_type);
END;
"""

# Read-only PRAGMAs required internally by FTS5 and schema introspection.
_READONLY_ALLOWED_PRAGMAS = {
    "data_version",
    "table_info",
    "table_xinfo",
    "index_list",
    "index_info",
}
_READONLY_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    # Needed for CTEs, subqueries, and FTS5 virtual table scans:
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


@dataclass(frozen=True)
class EventRecord:
    """Single immutable event stored in the log."""

    date: str
    content: str
    event_type: str = "MessageLog"
    actor: str = "user"
    session_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    seq: int | None = None


class EventLog:
    """Append-only SQLite + FTS5 event log with strict read-only query mode."""

    def __init__(self, db_path: str | Path, *, readonly: bool = False) -> None:
        self.db_path = Path(db_path)
        self.readonly = readonly
        if not readonly:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect_rw() as conn:
                conn.executescript(SCHEMA_SQL)

    def _connect_rw(self) -> sqlite3.Connection:
        if self.readonly:
            raise PermissionError("EventLog was opened in read-only mode")
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def connect_readonly(self, *, timeout_seconds: float = 5.0) -> sqlite3.Connection:
        """Open a strictly read-only SQLite connection with authorizer & timeout."""
        resolved = self.db_path.resolve()
        uri = f"file:{resolved}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")

        deadline = time.monotonic() + timeout_seconds

        def _progress() -> int:
            return 1 if time.monotonic() > deadline else 0

        def _authorizer(
            action: int,
            arg1: str | None,
            arg2: str | None,
            dbname: str | None,
            source: str | None,
        ) -> int:
            if action in _READONLY_ALLOWED_ACTIONS:
                return sqlite3.SQLITE_OK
            if (
                action == sqlite3.SQLITE_PRAGMA
                and arg1 is not None
                and arg1.lower() in _READONLY_ALLOWED_PRAGMAS
                and arg2 is None
            ):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_progress_handler(_progress, 10_000)
        conn.set_authorizer(_authorizer)
        return conn

    def append(self, event: EventRecord) -> int:
        """Append a single verbatim event and return its assigned sequence number."""
        with self._connect_rw() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (seq, event_type, date, actor, session_id, content, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.seq,
                    event.event_type,
                    event.date,
                    event.actor,
                    event.session_id,
                    event.content,
                    json.dumps(event.metadata, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def append_many(self, events: Iterable[EventRecord]) -> int:
        """Bulk-append events in a single transaction. Returns count inserted."""
        rows = [
            (
                e.seq,
                e.event_type,
                e.date,
                e.actor,
                e.session_id,
                e.content,
                json.dumps(e.metadata, ensure_ascii=False),
            )
            for e in events
        ]
        if not rows:
            return 0
        with self._connect_rw() as conn:
            conn.executemany(
                """
                INSERT INTO events (seq, event_type, date, actor, session_id, content, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def optimize_fts(self) -> None:
        """Compact the FTS5 index after bulk ingestion for faster searches."""
        with self._connect_rw() as conn:
            conn.execute("INSERT INTO events_fts(events_fts) VALUES('optimize');")

    def count(self) -> int:
        with self.connect_readonly() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()
            return int(row["n"])

    def checkpoint(self) -> dict[str, Any]:
        """Compute a deterministic content digest over all stored events."""
        hasher = hashlib.sha256()
        count = 0
        min_date: str | None = None
        max_date: str | None = None
        with self.connect_readonly() as conn:
            for row in conn.execute(
                "SELECT seq, event_type, date, actor, session_id, content, metadata "
                "FROM events ORDER BY seq ASC"
            ):
                count += 1
                if min_date is None:
                    min_date = row["date"]
                max_date = row["date"]
                payload = json.dumps(
                    [
                        row["seq"],
                        row["event_type"],
                        row["date"],
                        row["actor"],
                        row["session_id"],
                        row["content"],
                        row["metadata"],
                    ],
                    ensure_ascii=False,
                )
                hasher.update(payload.encode("utf-8"))
                hasher.update(b"\n")
        return {
            "db_path": str(self.db_path),
            "event_count": count,
            "date_min": min_date,
            "date_max": max_date,
            "sha256": hasher.hexdigest(),
        }

    def verify_checkpoint(self, expected: dict[str, Any]) -> None:
        """Raise ValueError if the stored log does not match the frozen checkpoint."""
        actual = self.checkpoint()
        for key in ("event_count", "date_min", "date_max", "sha256"):
            if actual.get(key) != expected.get(key):
                raise ValueError(
                    f"EventLog checkpoint mismatch on {key}: "
                    f"expected {expected.get(key)!r}, got {actual.get(key)!r}"
                )
