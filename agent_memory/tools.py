"""Closed-loop read-only agent tools over an immutable SQLite + FTS5 event log.

Exposes the three core tools from "The bitter lesson for agent memory":
  - log_describe: inspect event schema, counts, date range, and sample records
  - log_search:   BM25-ranked SQLite FTS5 full-text search with snippets
  - log_query:    read-only SQL queries against the events & events_fts tables
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from agent_memory.event_log import EventLog
from agent_memory.tiered_store import TieredMemoryStore


@dataclass(frozen=True)
class LogToolPolicy:
    max_search_results: int = 30
    default_search_results: int = 20
    max_query_rows: int = 150
    default_query_rows: int = 50
    max_record_chars: int = 32_768
    max_snippet_content_chars: int = 2_000
    max_result_bytes: int = 128_000
    max_samples: int = 3
    query_timeout_seconds: float = 5.0


def _sanitize_fts_query(raw: str) -> str:
    """Convert an arbitrary string into a safe FTS5 token query when raw MATCH fails."""
    # Extract alphanumeric/underscore tokens and quote each one.
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    if not tokens:
        return '""'
    # Preserve simple OR if the user explicitly wrote OR between terms, otherwise AND.
    return " ".join(f'"{t}"' for t in tokens if t.upper() not in {"AND", "OR", "NOT"})


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"... [truncated, total {len(value)} chars]"


class LogMemoryTools:
    """Read-only tool suite allowing an agent to explore its own EventLog."""

    def __init__(
        self,
        event_log: EventLog,
        *,
        policy: LogToolPolicy | None = None,
    ) -> None:
        self.event_log = event_log
        self.policy = policy or LogToolPolicy()

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return JSON-Schema tool definitions compatible with Gemini/MCP/OpenAI."""
        return [
            {
                "name": "log_describe",
                "description": (
                    "Inspect the thread event log schema, event types, total event count, "
                    "date/sequence range, and sample records. Call this if you want to "
                    "verify column names or table structure before writing SQL."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sample_limit": {
                            "type": "integer",
                            "description": "Number of earliest and latest sample events to include (default 3, max 10).",
                        }
                    },
                },
            },
            {
                "name": "log_search",
                "description": (
                    "Run SQLite FTS5 full-text search (porter stemmer, BM25 ranking) across "
                    "all past events in the log. Supports keywords, \"exact phrases\", "
                    "boolean operators (AND, OR, NOT), and prefix wildcards (term*). "
                    "Returns ranked matching events with seq, date, snippet, and content."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "FTS5 search query (e.g., 'Blue Bottle OR coffee', '\"exception intake\"', 'Hema closeout').",
                        },
                        "limit": {
                            "type": "integer",
                            "description": f"Maximum number of results to return (default {self.policy.default_search_results}, max {self.policy.max_search_results}).",
                        },
                        "date_from": {
                            "type": "string",
                            "description": "Optional inclusive lower bound ISO date/timestamp prefix (e.g., '2026-01-01').",
                        },
                        "date_to": {
                            "type": "string",
                            "description": "Optional inclusive upper bound ISO date/timestamp prefix (e.g., '2027-12-31').",
                        },
                        "order_by": {
                            "type": "string",
                            "enum": ["relevance", "date_desc", "date_asc"],
                            "description": "Sort order: 'relevance' (BM25, default), 'date_desc' (newest first), or 'date_asc' (oldest first).",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "log_query",
                "description": (
                    "Run a read-only SQLite SELECT query directly against the event log. "
                    "Main table: events(seq, event_type, date, actor, session_id, content, metadata). "
                    "FTS5 table: events_fts(content, date, event_type) joined on events.seq = events_fts.rowid. "
                    "Use this to read chronological windows around a seq (e.g. WHERE seq BETWEEN 100 AND 120), "
                    "filter by date ranges, check latest updates with ORDER BY seq DESC, or run LIKE/COUNT queries."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sql": {
                            "type": "string",
                            "description": "Read-only SQLite SELECT (or WITH ... SELECT) query.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": f"Maximum rows to return (default {self.policy.default_query_rows}, max {self.policy.max_query_rows}).",
                        },
                    },
                    "required": ["sql"],
                },
            },
        ]

    @property
    def tool_names(self) -> set[str]:
        return {"log_describe", "log_search", "log_query"}

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch a tool call by name and return a JSON-serializable dict."""
        args = arguments or {}
        if name == "log_describe":
            return self.log_describe(sample_limit=args.get("sample_limit"))
        if name == "log_search":
            return self.log_search(
                query=str(args.get("query", "")),
                limit=args.get("limit"),
                date_from=args.get("date_from"),
                date_to=args.get("date_to"),
                order_by=args.get("order_by", "relevance"),
            )
        if name == "log_query":
            return self.log_query(
                sql=str(args.get("sql", "")),
                limit=args.get("limit"),
            )
        return {"error": f"Unknown log tool: {name}"}

    def log_describe(self, *, sample_limit: int | None = None) -> dict[str, Any]:
        k = self.policy.max_samples if sample_limit is None else max(1, min(10, int(sample_limit)))
        with self.event_log.connect_readonly(timeout_seconds=self.policy.query_timeout_seconds) as conn:
            stats = conn.execute(
                "SELECT COUNT(*) AS total, MIN(seq) AS min_seq, MAX(seq) AS max_seq, "
                "MIN(date) AS min_date, MAX(date) AS max_date FROM events"
            ).fetchone()
            type_rows = conn.execute(
                "SELECT event_type, COUNT(*) AS count FROM events GROUP BY event_type ORDER BY count DESC"
            ).fetchall()
            earliest = conn.execute(
                "SELECT seq, event_type, date, actor, session_id, content "
                "FROM events ORDER BY seq ASC LIMIT ?",
                (k,),
            ).fetchall()
            latest = conn.execute(
                "SELECT seq, event_type, date, actor, session_id, content "
                "FROM events ORDER BY seq DESC LIMIT ?",
                (k,),
            ).fetchall()

        def _fmt(row: sqlite3.Row) -> dict[str, Any]:
            return {
                "seq": row["seq"],
                "event_type": row["event_type"],
                "date": row["date"],
                "actor": row["actor"],
                "session_id": row["session_id"],
                "content": _truncate_str(row["content"], 400),
            }

        return {
            "tables": {
                "events": [
                    "seq INTEGER PRIMARY KEY",
                    "event_type TEXT",
                    "date TEXT (ISO-8601 timestamp)",
                    "actor TEXT",
                    "session_id TEXT",
                    "content TEXT (verbatim message)",
                    "metadata TEXT (JSON)",
                ],
                "events_fts": [
                    "FTS5 virtual table over (content, date, event_type) with porter unicode61 tokenizer",
                    "Join condition: events.seq = events_fts.rowid",
                ],
            },
            "total_events": int(stats["total"]),
            "seq_range": {"min": stats["min_seq"], "max": stats["max_seq"]},
            "date_range": {"min": stats["min_date"], "max": stats["max_date"]},
            "event_types": [{"event_type": r["event_type"], "count": r["count"]} for r in type_rows],
            "earliest_samples": [_fmt(r) for r in earliest],
            "latest_samples": [_fmt(r) for r in latest],
        }

    def log_search(
        self,
        *,
        query: str,
        limit: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        order_by: str = "relevance",
    ) -> dict[str, Any]:
        query = query.strip()
        if not query:
            return {"error": "query must be a non-empty string"}
        lim = (
            self.policy.default_search_results
            if limit is None
            else max(1, min(self.policy.max_search_results, int(limit)))
        )

        order_clause = {
            "relevance": "bm25(events_fts) ASC, e.seq DESC",
            "date_desc": "e.date DESC, e.seq DESC",
            "date_asc": "e.date ASC, e.seq ASC",
        }.get(order_by, "bm25(events_fts) ASC, e.seq DESC")

        where_parts = ["events_fts MATCH ?"]
        base_params: list[Any] = []
        if date_from:
            where_parts.append("e.date >= ?")
            base_params.append(date_from)
        if date_to:
            # Allow date-only upper bounds like '2026-12-31' to include timestamps on that day.
            upper = f"{date_to}T23:59:59Z" if len(date_to) == 10 else date_to
            where_parts.append("e.date <= ?")
            base_params.append(upper)

        sql = f"""
            SELECT
                e.seq,
                e.event_type,
                e.date,
                e.actor,
                e.session_id,
                bm25(events_fts) AS rank_score,
                snippet(events_fts, 0, '«', '»', '…', 32) AS snippet,
                e.content
            FROM events_fts
            JOIN events e ON e.seq = events_fts.rowid
            WHERE {' AND '.join(where_parts)}
            ORDER BY {order_clause}
            LIMIT ?
        """

        used_query = query
        fallback_note: str | None = None
        with self.event_log.connect_readonly(timeout_seconds=self.policy.query_timeout_seconds) as conn:
            try:
                rows = conn.execute(sql, [used_query, *base_params, lim]).fetchall()
            except sqlite3.OperationalError as exc:
                sanitized = _sanitize_fts_query(query)
                try:
                    rows = conn.execute(sql, [sanitized, *base_params, lim]).fetchall()
                    used_query = sanitized
                    fallback_note = (
                        f"Original FTS5 query had syntax error ({exc}); "
                        f"re-ran with sanitized query: {sanitized}"
                    )
                except sqlite3.OperationalError as exc2:
                    return {
                        "error": f"FTS5 search error: {exc2}",
                        "hint": "Try simple keywords or quoted phrases like '\"term one\" term2'.",
                    }

        hits = []
        total_bytes = 0
        truncated_by_bytes = False
        for row in rows:
            item = {
                "seq": row["seq"],
                "date": row["date"],
                "event_type": row["event_type"],
                "session_id": row["session_id"],
                "score": round(float(row["rank_score"]), 4),
                "snippet": row["snippet"],
                "content": _truncate_str(row["content"], self.policy.max_snippet_content_chars),
            }
            encoded_len = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
            if total_bytes + encoded_len > self.policy.max_result_bytes and hits:
                truncated_by_bytes = True
                break
            total_bytes += encoded_len
            hits.append(item)

        out: dict[str, Any] = {
            "query": used_query,
            "count": len(hits),
            "hits": hits,
        }
        if fallback_note:
            out["note"] = fallback_note
        if truncated_by_bytes:
            out["truncated"] = True
        return out

    def log_query(self, *, sql: str, limit: int | None = None) -> dict[str, Any]:
        sql_clean = sql.strip()
        if not sql_clean:
            return {"error": "sql must be a non-empty SELECT query"}
        # Strip trailing semicolons and forbid multi-statement queries.
        sql_no_semi = sql_clean.rstrip(";").strip()
        if ";" in sql_no_semi:
            return {"error": "Only a single read-only SQL statement is allowed per call."}

        lim = (
            self.policy.default_query_rows
            if limit is None
            else max(1, min(self.policy.max_query_rows, int(limit)))
        )

        with self.event_log.connect_readonly(timeout_seconds=self.policy.query_timeout_seconds) as conn:
            try:
                cur = conn.execute(sql_no_semi)
                columns = [desc[0] for desc in (cur.description or [])]
                fetched = cur.fetchmany(lim + 1)
            except sqlite3.DatabaseError as exc:
                return {"error": f"SQL error: {exc}"}

        truncated = len(fetched) > lim
        rows_raw = fetched[:lim]

        rows_out: list[dict[str, Any]] = []
        total_bytes = 0
        for row in rows_raw:
            record: dict[str, Any] = {}
            for col in columns:
                val = row[col]
                if isinstance(val, str):
                    val = _truncate_str(val, self.policy.max_record_chars)
                record[col] = val
            encoded_len = len(json.dumps(record, ensure_ascii=False, default=str).encode("utf-8"))
            if total_bytes + encoded_len > self.policy.max_result_bytes and rows_out:
                truncated = True
                break
            total_bytes += encoded_len
            rows_out.append(record)

        return {
            "columns": columns,
            "row_count": len(rows_out),
            "truncated": truncated,
            "rows": rows_out,
        }

    def log_read(
        self,
        *,
        seqs: list[int],
        window: int = 0,
    ) -> dict[str, Any]:
        """Fetch exact verbatim L2 events by sequence IDs (with optional +/- window)."""
        if not seqs:
            return {"error": "seqs must be a non-empty list of integer sequence IDs"}
        clean_seqs: list[int] = []
        for s in seqs:
            try:
                clean_seqs.append(int(s))
            except (TypeError, ValueError):
                continue
        if not clean_seqs:
            return {"error": "No valid integer sequence IDs provided"}

        win = max(0, min(5, int(window)))
        expanded: set[int] = set()
        for s in clean_seqs[:40]:
            for delta in range(-win, win + 1):
                if s + delta >= 1:
                    expanded.add(s + delta)

        sorted_seqs = sorted(expanded)[:80]
        placeholders = ",".join("?" for _ in sorted_seqs)
        sql = (
            f"SELECT seq, event_type, date, actor, session_id, content "
            f"FROM events WHERE seq IN ({placeholders}) ORDER BY seq ASC"
        )
        with self.event_log.connect_readonly(timeout_seconds=self.policy.query_timeout_seconds) as conn:
            rows = conn.execute(sql, sorted_seqs).fetchall()

        events_out: list[dict[str, Any]] = []
        total_bytes = 0
        truncated = False
        for r in rows:
            item = {
                "seq": r["seq"],
                "date": r["date"],
                "event_type": r["event_type"],
                "session_id": r["session_id"],
                "content": _truncate_str(r["content"], self.policy.max_record_chars),
            }
            encoded_len = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
            if total_bytes + encoded_len > self.policy.max_result_bytes and events_out:
                truncated = True
                break
            total_bytes += encoded_len
            events_out.append(item)

        out: dict[str, Any] = {
            "requested_seqs": clean_seqs[:40],
            "window": win,
            "count": len(events_out),
            "events": events_out,
        }
        if truncated:
            out["truncated"] = True
        return out


class TieredMemoryTools(LogMemoryTools):
    """L1 High-Scent Index + L2 Verbatim EventLog retrieval tools."""

    def __init__(
        self,
        event_log: EventLog,
        *,
        policy: LogToolPolicy | None = None,
    ) -> None:
        super().__init__(event_log, policy=policy)
        self.store = TieredMemoryStore(event_log)

    def tool_definitions(self) -> list[dict[str, Any]]:
        l1_and_read = [
            {
                "name": "index_lookup",
                "description": (
                    "Search the L1 High-Scent Index (canonical entity/topic cards with chronological "
                    "timelines AND episode summaries) using BM25 full-text search. Returns compact "
                    "summaries and exact L2 `source_seqs` pointers so you can jump directly to verbatim "
                    "messages in 1 hop with `log_read(seqs=[...])`."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Topic, person, company, project, policy, or keywords to look up in L1.",
                        },
                        "kind": {
                            "type": "string",
                            "enum": ["all", "entity", "episode"],
                            "description": "Search both entities and episodes ('all', default), or only one.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results per kind (default 8, max 25).",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "index_list",
                "description": (
                    "Browse the L1 directory of tracked entities/topics (filterable by category) "
                    "or chronological episodes."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["entity", "episode"],
                            "description": "List 'entity' cards (default) or chronological 'episode' summaries.",
                        },
                        "category": {
                            "type": "string",
                            "description": "Optional entity category filter (e.g. person, company, project, policy, preference, incident).",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum entries to list (default 60, max 200).",
                        },
                    },
                },
            },
            {
                "name": "log_read",
                "description": (
                    "Fetch exact verbatim L2 event messages by their `seq` numbers (from L0 or L1 `source_seqs`) "
                    "in a single fast call. Optionally include +/- `window` adjacent messages for surrounding context."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "seqs": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "List of exact L2 `seq` IDs to read verbatim (up to 40).",
                        },
                        "window": {
                            "type": "integer",
                            "description": "Optional number of adjacent messages before and after each seq to include (0..5, default 0).",
                        },
                    },
                    "required": ["seqs"],
                },
            },
        ]
        return [*l1_and_read, *super().tool_definitions()]

    @property
    def tool_names(self) -> set[str]:
        return super().tool_names | {"index_lookup", "index_list", "log_read"}

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "index_lookup":
            return self.store.index_lookup(
                query=str(args.get("query", "")),
                kind=str(args.get("kind", "all")),
                limit=int(args.get("limit", 8)),
                timeout_seconds=self.policy.query_timeout_seconds,
            )
        if name == "index_list":
            return self.store.index_list(
                kind=str(args.get("kind", "entity")),
                category=args.get("category"),
                limit=int(args.get("limit", 60)),
                timeout_seconds=self.policy.query_timeout_seconds,
            )
        if name == "log_read":
            return self.log_read(
                seqs=list(args.get("seqs") or []),
                window=int(args.get("window", 0)),
            )
        return super().execute(name, arguments)
