"""L0 (Hot Cache) and L1 (High-Scent Index) derived views over an immutable L2 EventLog.

Architecture:
  - L0 (`l0_cache`): Materialized standing rules, user profile/preferences, and key
    contacts pinned into the system prompt (0 hops). Every entry tracks `scope`
    ('standing' vs 'one_off'), `source_seqs`, and `verified_through_seq`.
  - L1 (`l1_entities`, `l1_episodes` + FTS5): High-scent topic/entity cards and
    chronological episode summaries pointing directly to exact L2 `seq` IDs (1 hop).
  - L2 (`events` + `events_fts`): Immutable lossless source of truth.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from agent_memory.event_log import EventLog

TIERED_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS l0_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    section TEXT NOT NULL,         -- 'standing_rule' | 'preference' | 'contact' | 'profile'
    cache_key TEXT NOT NULL UNIQUE,
    summary TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'standing',
    effective_date TEXT NOT NULL DEFAULT '',
    source_seqs TEXT NOT NULL DEFAULT '[]',
    verified_through_seq INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS l1_episodes (
    episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
    seq_start INTEGER NOT NULL,
    seq_end INTEGER NOT NULL,
    date_start TEXT NOT NULL,
    date_end TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    topics TEXT NOT NULL DEFAULT '',
    entities TEXT NOT NULL DEFAULT '',
    key_seqs TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_l1_episodes_seq ON l1_episodes(seq_start, seq_end);
CREATE INDEX IF NOT EXISTS idx_l1_episodes_date ON l1_episodes(date_start, date_end);

CREATE VIRTUAL TABLE IF NOT EXISTS l1_episodes_fts USING fts5(
    title,
    summary,
    topics,
    entities,
    content='l1_episodes',
    content_rowid='episode_id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS l1_episodes_ai AFTER INSERT ON l1_episodes BEGIN
    INSERT INTO l1_episodes_fts(rowid, title, summary, topics, entities)
    VALUES (new.episode_id, new.title, new.summary, new.topics, new.entities);
END;

CREATE TRIGGER IF NOT EXISTS l1_episodes_ad AFTER DELETE ON l1_episodes BEGIN
    INSERT INTO l1_episodes_fts(l1_episodes_fts, rowid, title, summary, topics, entities)
    VALUES ('delete', old.episode_id, old.title, old.summary, old.topics, old.entities);
END;

CREATE TRIGGER IF NOT EXISTS l1_episodes_au AFTER UPDATE ON l1_episodes BEGIN
    INSERT INTO l1_episodes_fts(l1_episodes_fts, rowid, title, summary, topics, entities)
    VALUES ('delete', old.episode_id, old.title, old.summary, old.topics, old.entities);
    INSERT INTO l1_episodes_fts(rowid, title, summary, topics, entities)
    VALUES (new.episode_id, new.title, new.summary, new.topics, new.entities);
END;

CREATE TABLE IF NOT EXISTS l1_entities (
    entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL DEFAULT 'other',
    aliases TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL,
    timeline TEXT NOT NULL DEFAULT '[]',
    source_seqs TEXT NOT NULL DEFAULT '[]',
    first_date TEXT NOT NULL DEFAULT '',
    last_date TEXT NOT NULL DEFAULT '',
    latest_seq INTEGER NOT NULL DEFAULT 0,
    verified_through_seq INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_l1_entities_cat ON l1_entities(category);
CREATE INDEX IF NOT EXISTS idx_l1_entities_latest ON l1_entities(latest_seq);

CREATE VIRTUAL TABLE IF NOT EXISTS l1_entities_fts USING fts5(
    canonical_name,
    category,
    aliases,
    summary,
    timeline,
    content='l1_entities',
    content_rowid='entity_id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS l1_entities_ai AFTER INSERT ON l1_entities BEGIN
    INSERT INTO l1_entities_fts(rowid, canonical_name, category, aliases, summary, timeline)
    VALUES (new.entity_id, new.canonical_name, new.category, new.aliases, new.summary, new.timeline);
END;

CREATE TRIGGER IF NOT EXISTS l1_entities_ad AFTER DELETE ON l1_entities BEGIN
    INSERT INTO l1_entities_fts(l1_entities_fts, rowid, canonical_name, category, aliases, summary, timeline)
    VALUES ('delete', old.entity_id, old.canonical_name, old.category, old.aliases, old.summary, old.timeline);
END;

CREATE TRIGGER IF NOT EXISTS l1_entities_au AFTER UPDATE ON l1_entities BEGIN
    INSERT INTO l1_entities_fts(l1_entities_fts, rowid, canonical_name, category, aliases, summary, timeline)
    VALUES ('delete', old.entity_id, old.canonical_name, old.category, old.aliases, old.summary, old.timeline);
    INSERT INTO l1_entities_fts(rowid, canonical_name, category, aliases, summary, timeline)
    VALUES (new.entity_id, new.canonical_name, new.category, new.aliases, new.summary, new.timeline);
END;
"""


def _sanitize_fts(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    cleaned = [t for t in tokens if t.upper() not in {"AND", "OR", "NOT"}]
    if not cleaned:
        return '""'
    return " OR ".join(f'"{t}"' for t in cleaned)


@dataclass(frozen=True)
class L0Entry:
    section: str  # 'standing_rule' | 'preference' | 'contact' | 'profile'
    cache_key: str
    summary: str
    scope: str = "standing"
    effective_date: str = ""
    source_seqs: list[int] = field(default_factory=list)
    verified_through_seq: int = 0


@dataclass(frozen=True)
class L1Episode:
    seq_start: int
    seq_end: int
    date_start: str
    date_end: str
    title: str
    summary: str
    topics: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    key_seqs: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class L1Entity:
    canonical_name: str
    category: str
    aliases: list[str]
    summary: str
    timeline: list[dict[str, Any]]
    source_seqs: list[int]
    first_date: str = ""
    last_date: str = ""
    latest_seq: int = 0
    verified_through_seq: int = 0


class TieredMemoryStore:
    """Manages L0 Hot Cache and L1 High-Scent Index tables alongside an L2 EventLog."""

    def __init__(self, event_log: EventLog) -> None:
        self.event_log = event_log
        if not event_log.readonly:
            with self.event_log._connect_rw() as conn:
                conn.executescript(TIERED_SCHEMA_SQL)

    @property
    def db_path(self) -> Path:
        return self.event_log.db_path

    def has_tiered_cache(self) -> bool:
        """Return True if L0/L1 tables exist and contain populated data."""
        with self.event_log.connect_readonly() as conn:
            tables = {
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('l0_cache', 'l1_entities', 'l1_episodes')"
                ).fetchall()
            }
            if len(tables) < 3:
                return False
            n_l0 = conn.execute("SELECT COUNT(*) FROM l0_cache").fetchone()[0]
            n_l1 = conn.execute("SELECT COUNT(*) FROM l1_entities").fetchone()[0]
            return (n_l0 + n_l1) > 0

    def clear_derived_views(self) -> None:
        """Clear L0/L1 derived views without ever touching immutable L2 `events`."""
        with self.event_log._connect_rw() as conn:
            conn.execute("DELETE FROM l0_cache")
            conn.execute("DELETE FROM l1_entities")
            conn.execute("DELETE FROM l1_episodes")
            conn.execute("DELETE FROM cache_meta")

    def set_meta(self, key: str, value: Any) -> None:
        with self.event_log._connect_rw() as conn:
            conn.execute(
                "INSERT INTO cache_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self.event_log.connect_readonly() as conn:
            has = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cache_meta'"
            ).fetchone()
            if not has:
                return default
            row = conn.execute("SELECT value FROM cache_meta WHERE key = ?", (key,)).fetchone()
            if row is None:
                return default
            return json.loads(row["value"])

    def write_l0(self, entries: Iterable[L0Entry]) -> int:
        rows = [
            (
                e.section,
                e.cache_key,
                e.summary,
                e.scope,
                e.effective_date,
                json.dumps(sorted(set(int(s) for s in e.source_seqs))),
                int(e.verified_through_seq),
            )
            for e in entries
        ]
        if not rows:
            return 0
        with self.event_log._connect_rw() as conn:
            conn.executemany(
                """
                INSERT INTO l0_cache(section, cache_key, summary, scope, effective_date, source_seqs, verified_through_seq)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    section = excluded.section,
                    summary = excluded.summary,
                    scope = excluded.scope,
                    effective_date = excluded.effective_date,
                    source_seqs = excluded.source_seqs,
                    verified_through_seq = excluded.verified_through_seq
                """,
                rows,
            )
        return len(rows)

    def write_l1_episodes(self, episodes: Iterable[L1Episode]) -> int:
        rows = [
            (
                int(ep.seq_start),
                int(ep.seq_end),
                ep.date_start,
                ep.date_end,
                ep.title,
                ep.summary,
                ", ".join(ep.topics),
                ", ".join(ep.entities),
                json.dumps(sorted(set(int(s) for s in ep.key_seqs))),
            )
            for ep in episodes
        ]
        if not rows:
            return 0
        with self.event_log._connect_rw() as conn:
            conn.executemany(
                """
                INSERT INTO l1_episodes(seq_start, seq_end, date_start, date_end, title, summary, topics, entities, key_seqs)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def write_l1_entities(self, entities: Iterable[L1Entity]) -> int:
        rows = [
            (
                ent.canonical_name,
                ent.category,
                ", ".join(ent.aliases),
                ent.summary,
                json.dumps(ent.timeline, ensure_ascii=False),
                json.dumps(sorted(set(int(s) for s in ent.source_seqs))),
                ent.first_date,
                ent.last_date,
                int(ent.latest_seq),
                int(ent.verified_through_seq),
            )
            for ent in entities
        ]
        if not rows:
            return 0
        with self.event_log._connect_rw() as conn:
            conn.executemany(
                """
                INSERT INTO l1_entities(
                    canonical_name, category, aliases, summary, timeline,
                    source_seqs, first_date, last_date, latest_seq, verified_through_seq
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_name) DO UPDATE SET
                    category = excluded.category,
                    aliases = excluded.aliases,
                    summary = excluded.summary,
                    timeline = excluded.timeline,
                    source_seqs = excluded.source_seqs,
                    first_date = excluded.first_date,
                    last_date = excluded.last_date,
                    latest_seq = excluded.latest_seq,
                    verified_through_seq = excluded.verified_through_seq
                """,
                rows,
            )
        return len(rows)

    def optimize_indexes(self) -> None:
        with self.event_log._connect_rw() as conn:
            conn.execute("INSERT INTO l1_episodes_fts(l1_episodes_fts) VALUES('optimize');")
            conn.execute("INSERT INTO l1_entities_fts(l1_entities_fts) VALUES('optimize');")

    def render_l0_prompt(self) -> str:
        """Render the compact L0 Hot Cache for zero-hop system context injection."""
        with self.event_log.connect_readonly() as conn:
            stats = conn.execute(
                "SELECT COUNT(*) AS n, MAX(seq) AS max_seq, MIN(date) AS min_date, MAX(date) AS max_date FROM events"
            ).fetchone()
            rows = conn.execute(
                "SELECT section, cache_key, summary, scope, effective_date, source_seqs, verified_through_seq "
                "FROM l0_cache ORDER BY section ASC, id ASC"
            ).fetchall()

        max_seq = int(stats["max_seq"] or 0)
        max_date = str(stats["max_date"] or "")[:10]
        total_events = int(stats["n"] or 0)

        grouped: dict[str, list[sqlite3.Row]] = {}
        for r in rows:
            grouped.setdefault(r["section"], []).append(r)

        section_order = [
            ("standing_rule", "Standing Rules & Policies (apply automatically when relevant)"),
            ("preference", "Recurring Preferences & Routines"),
            ("profile", "User Profile, Home & Household"),
            ("contact", "Key Contacts & Channels"),
        ]

        lines = [
            f"## L0 HOT CACHE (Verified through seq {max_seq} · {max_date} · {total_events} total events)",
            "These materialized facts and standing rules were derived from the complete event log through the latest event.",
            "- Apply relevant **standing rules** automatically (e.g., draft formatting, email CC, calendar boundaries) without extra defensive scans.",
            "- Every entry cites exact L2 `seq` IDs. If you need exact verbatim wording for any entry, fetch it in 1 hop with `log_read(seqs=[...])`.",
            "",
        ]

        for sec_key, heading in section_order:
            items = grouped.get(sec_key)
            if not items:
                continue
            lines.append(f"### {heading}")
            for r in items:
                seqs = json.loads(r["source_seqs"] or "[]")
                seq_str = ",".join(str(s) for s in seqs[:8])
                if len(seqs) > 8:
                    seq_str += f",+{len(seqs) - 8}"
                eff = f" (since {r['effective_date']})" if r["effective_date"] else ""
                lines.append(
                    f"- **{r['cache_key']}**{eff}: {r['summary']} "
                    f"[scope={r['scope']}; seq={seq_str}; verified_through={r['verified_through_seq']}]"
                )
            lines.append("")

        return "\n".join(lines).strip()

    def index_lookup(
        self,
        *,
        query: str,
        kind: str = "all",
        limit: int = 10,
        timeout_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """1-hop BM25 FTS5 lookup across L1 entity cards and/or episode summaries."""
        q = query.strip()
        if not q:
            return {"error": "query must be a non-empty string"}
        lim = max(1, min(25, int(limit)))
        kind_norm = kind.strip().lower()

        result: dict[str, Any] = {"query": q, "kind": kind_norm}
        with self.event_log.connect_readonly(timeout_seconds=timeout_seconds) as conn:
            if kind_norm in ("all", "entity", "entities"):
                ent_sql = """
                    SELECT e.entity_id, e.canonical_name, e.category, e.aliases, e.summary,
                           e.timeline, e.source_seqs, e.first_date, e.last_date,
                           e.latest_seq, e.verified_through_seq, bm25(l1_entities_fts) AS score
                    FROM l1_entities_fts
                    JOIN l1_entities e ON e.entity_id = l1_entities_fts.rowid
                    WHERE l1_entities_fts MATCH ?
                    ORDER BY bm25(l1_entities_fts) ASC, e.latest_seq DESC
                    LIMIT ?
                """
                ent_rows, used_q = self._run_fts_with_fallback(conn, ent_sql, q, lim)
                result["entities"] = [
                    {
                        "name": r["canonical_name"],
                        "category": r["category"],
                        "aliases": r["aliases"],
                        "summary": r["summary"],
                        "timeline": json.loads(r["timeline"] or "[]")[-15:],
                        "source_seqs": json.loads(r["source_seqs"] or "[]"),
                        "date_span": f"{r['first_date'][:10]} .. {r['last_date'][:10]}",
                        "latest_seq": r["latest_seq"],
                        "verified_through_seq": r["verified_through_seq"],
                        "score": round(float(r["score"]), 4),
                    }
                    for r in ent_rows
                ]
                if used_q != q:
                    result["entity_query_used"] = used_q

            if kind_norm in ("all", "episode", "episodes"):
                ep_sql = """
                    SELECT ep.episode_id, ep.seq_start, ep.seq_end, ep.date_start, ep.date_end,
                           ep.title, ep.summary, ep.topics, ep.entities, ep.key_seqs,
                           bm25(l1_episodes_fts) AS score
                    FROM l1_episodes_fts
                    JOIN l1_episodes ep ON ep.episode_id = l1_episodes_fts.rowid
                    WHERE l1_episodes_fts MATCH ?
                    ORDER BY bm25(l1_episodes_fts) ASC, ep.seq_end DESC
                    LIMIT ?
                """
                ep_rows, used_q = self._run_fts_with_fallback(conn, ep_sql, q, lim)
                result["episodes"] = [
                    {
                        "episode_id": r["episode_id"],
                        "seq_range": [r["seq_start"], r["seq_end"]],
                        "date_range": [r["date_start"][:10], r["date_end"][:10]],
                        "title": r["title"],
                        "summary": r["summary"],
                        "topics": r["topics"],
                        "entities": r["entities"],
                        "key_seqs": json.loads(r["key_seqs"] or "[]"),
                        "score": round(float(r["score"]), 4),
                    }
                    for r in ep_rows
                ]
                if used_q != q:
                    result["episode_query_used"] = used_q

        return result

    def index_list(
        self,
        *,
        kind: str = "entity",
        category: str | None = None,
        limit: int = 80,
        timeout_seconds: float = 5.0,
    ) -> dict[str, Any]:
        """Browse L1 directory of canonical entities/topics or chronological episodes."""
        lim = max(1, min(200, int(limit)))
        kind_norm = kind.strip().lower()
        with self.event_log.connect_readonly(timeout_seconds=timeout_seconds) as conn:
            if kind_norm in ("episode", "episodes"):
                rows = conn.execute(
                    "SELECT episode_id, seq_start, seq_end, date_start, date_end, title, entities "
                    "FROM l1_episodes ORDER BY seq_start DESC LIMIT ?",
                    (lim,),
                ).fetchall()
                return {
                    "kind": "episodes",
                    "count": len(rows),
                    "items": [
                        {
                            "episode_id": r["episode_id"],
                            "seq_range": [r["seq_start"], r["seq_end"]],
                            "date_range": [r["date_start"][:10], r["date_end"][:10]],
                            "title": r["title"],
                            "entities": r["entities"],
                        }
                        for r in rows
                    ],
                }

            if category:
                rows = conn.execute(
                    "SELECT canonical_name, category, aliases, last_date, latest_seq, source_seqs "
                    "FROM l1_entities WHERE lower(category) = lower(?) "
                    "ORDER BY latest_seq DESC LIMIT ?",
                    (category, lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT canonical_name, category, aliases, last_date, latest_seq, source_seqs "
                    "FROM l1_entities ORDER BY latest_seq DESC LIMIT ?",
                    (lim,),
                ).fetchall()
            return {
                "kind": "entities",
                "count": len(rows),
                "items": [
                    {
                        "name": r["canonical_name"],
                        "category": r["category"],
                        "aliases": r["aliases"],
                        "last_date": r["last_date"][:10],
                        "latest_seq": r["latest_seq"],
                        "mention_count": len(json.loads(r["source_seqs"] or "[]")),
                    }
                    for r in rows
                ],
            }

    @staticmethod
    def _run_fts_with_fallback(
        conn: sqlite3.Connection,
        sql: str,
        query: str,
        limit: int,
    ) -> tuple[list[sqlite3.Row], str]:
        try:
            rows = conn.execute(sql, (query, limit)).fetchall()
            if rows:
                return rows, query
        except sqlite3.OperationalError:
            pass
        sanitized = _sanitize_fts(query)
        try:
            rows = conn.execute(sql, (sanitized, limit)).fetchall()
            return rows, sanitized
        except sqlite3.OperationalError:
            return [], sanitized
