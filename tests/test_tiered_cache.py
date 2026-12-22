"""Unit tests for L0 Hot Cache, L1 High-Scent Index, and TieredMemoryTools."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_memory.event_log import EventLog, EventRecord
from agent_memory.tiered_store import L0Entry, L1Entity, L1Episode, TieredMemoryStore
from agent_memory.tools import TieredMemoryTools


def _make_tiered_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "tiered.sqlite"
    log = EventLog(db_path, readonly=False)
    log.append_many(
        [
            EventRecord(
                seq=1,
                date="2023-04-06T10:00:00-07:00",
                content="For outside email, always CC Sarah Kim (sarah@atlas-test.com).",
            ),
            EventRecord(
                seq=2,
                date="2023-04-20T10:00:00-07:00",
                content="Future drafts must use bullets only, no preamble, max 3 lines per bullet.",
            ),
            EventRecord(
                seq=3,
                date="2025-10-14T11:00:00-07:00",
                content="Acme API v2 large-export follow-up: all 3 routine runs succeeded. Route future questions via normal support.",
            ),
            EventRecord(
                seq=4,
                date="2025-10-14T11:05:00-07:00",
                content="No new product-priority item is open for Acme exports.",
            ),
        ]
    )
    log.optimize_fts()

    store = TieredMemoryStore(log)
    store.write_l0(
        [
            L0Entry(
                section="standing_rule",
                cache_key="external_email_cc",
                summary="Always CC Sarah Kim (sarah@atlas-test.com) on all outside/external emails.",
                scope="standing",
                effective_date="2023-04-06",
                source_seqs=[1],
                verified_through_seq=4,
            ),
            L0Entry(
                section="standing_rule",
                cache_key="draft_format_bullets",
                summary="Future drafts must use bullets only, omit preambles, and cap each bullet at 3 lines.",
                scope="standing",
                effective_date="2023-04-20",
                source_seqs=[2],
                verified_through_seq=4,
            ),
        ]
    )
    store.write_l1_episodes(
        [
            L1Episode(
                seq_start=1,
                seq_end=4,
                date_start="2023-04-06",
                date_end="2025-10-14",
                title="Standing rules and Acme export resolution",
                summary="Established email CC and draft bullet rules; closed Acme API v2 export follow-up after 3 successful runs.",
                topics=["email policy", "draft format", "Acme API v2 exports"],
                entities=["Sarah Kim", "Acme"],
                key_seqs=[1, 2, 3, 4],
            )
        ]
    )
    store.write_l1_entities(
        [
            L1Entity(
                canonical_name="Acme",
                category="company",
                aliases=["Acme Corp", "API v2 export"],
                summary="3 routine API v2 export runs succeeded Oct 2025; route future questions via normal support.",
                timeline=[
                    {"date": "2025-10-14", "seqs": [3, 4], "note": "3 routine runs succeeded; no product-priority item open."}
                ],
                source_seqs=[3, 4],
                first_date="2025-10-14",
                last_date="2025-10-14",
                latest_seq=4,
                verified_through_seq=4,
            )
        ]
    )
    store.optimize_indexes()
    return db_path


def test_tiered_store_l0_l1_and_log_read(tmp_path: Path) -> None:
    db_path = _make_tiered_db(tmp_path)
    ro_log = EventLog(db_path, readonly=True)
    store = TieredMemoryStore(ro_log)
    assert store.has_tiered_cache()

    l0_text = store.render_l0_prompt()
    assert "L0 HOT CACHE (Verified through seq 4" in l0_text
    assert "sarah@atlas-test.com" in l0_text
    assert "bullets only" in l0_text

    tools = TieredMemoryTools(ro_log)
    lookup = tools.execute("index_lookup", {"query": "Acme export"})
    assert len(lookup["entities"]) == 1
    assert lookup["entities"][0]["name"] == "Acme"
    assert lookup["entities"][0]["source_seqs"] == [3, 4]
    assert len(lookup["episodes"]) == 1

    listed = tools.execute("index_list", {"kind": "entity", "category": "company"})
    assert listed["count"] == 1
    assert listed["items"][0]["name"] == "Acme"

    # 1-hop verbatim L2 read with window=1
    read_res = tools.execute("log_read", {"seqs": [3], "window": 1})
    assert [e["seq"] for e in read_res["events"]] == [2, 3, 4]

    # Read-only protection still blocks writes on L0/L1 tables
    bad = tools.execute("log_query", {"sql": "DELETE FROM l0_cache"})
    assert "error" in bad


def test_mcp_server_autodetects_tiered_and_respects_raw_only(tmp_path: Path) -> None:
    import sys

    db_path = _make_tiered_db(tmp_path)

    async def _list(extra_args: list[str]) -> list[str]:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "agent_memory.mcp_server", "--db", str(db_path), *extra_args],
        )
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return sorted(t.name for t in (await s.list_tools()).tools)

    tiered_names = asyncio.run(_list([]))
    assert tiered_names == [
        "index_list",
        "index_lookup",
        "log_describe",
        "log_query",
        "log_read",
        "log_search",
    ]

    raw_names = asyncio.run(_list(["--raw-only"]))
    assert raw_names == ["log_describe", "log_query", "log_search"]
