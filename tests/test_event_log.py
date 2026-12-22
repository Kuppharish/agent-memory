"""Unit tests for EventLog, LogMemoryTools, pricing, and GeminiLogAgent."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types

from agent_memory.agent import AgentConfig, GeminiLogAgent
from agent_memory.event_log import EventLog, EventRecord
from agent_memory.pricing import estimate_cost_usd
from agent_memory.tools import LogMemoryTools


def _make_populated_log(tmp_path: Path) -> EventLog:
    log = EventLog(tmp_path / "events.sqlite")
    log.append_many(
        [
            EventRecord(
                seq=1,
                date="2024-01-10T09:00:00Z",
                session_id="000001",
                content="Morning coffee preference: always order an oat latte from Blue Bottle if out early.",
            ),
            EventRecord(
                seq=2,
                date="2024-06-15T14:30:00Z",
                session_id="000002",
                content="Metrics pipeline services: metrics-router, ingest-edge, shard-keeper.",
            ),
            EventRecord(
                seq=3,
                date="2025-11-20T18:00:00Z",
                session_id="000003",
                content="Update on morning coffee: switched from oat latte to cortado at Sightglass.",
            ),
        ]
    )
    log.optimize_fts()
    return log


def test_event_log_describe_search_and_query(tmp_path: Path) -> None:
    log = _make_populated_log(tmp_path)
    tools = LogMemoryTools(EventLog(log.db_path, readonly=True))

    desc = tools.log_describe(sample_limit=2)
    assert desc["total_events"] == 3
    assert desc["date_range"] == {"min": "2024-01-10T09:00:00Z", "max": "2025-11-20T18:00:00Z"}
    assert len(desc["earliest_samples"]) == 2
    assert len(desc["latest_samples"]) == 2

    # Porter stemming ("switched" / "switching") & ordering by date_desc
    search = tools.log_search(query="coffee", order_by="date_desc")
    assert search["count"] == 2
    assert search["hits"][0]["seq"] == 3
    assert "Sightglass" in search["hits"][0]["content"]

    # Date range filter
    search_2024 = tools.log_search(query="coffee", date_to="2024-12-31")
    assert search_2024["count"] == 1
    assert search_2024["hits"][0]["seq"] == 1

    # Punctuation-heavy FTS5 query auto-recovery (hyphenated term like metrics-router)
    hyphen_search = tools.log_search(query="metrics-router")
    assert hyphen_search["count"] == 1
    assert hyphen_search["hits"][0]["seq"] == 2

    # Read-only SQL query
    sql_res = tools.log_query(sql="SELECT seq, date FROM events WHERE seq >= 2 ORDER BY seq ASC")
    assert sql_res["row_count"] == 2
    assert [r["seq"] for r in sql_res["rows"]] == [2, 3]


def test_log_query_blocks_writes_and_dangerous_sql(tmp_path: Path) -> None:
    log = _make_populated_log(tmp_path)
    tools = LogMemoryTools(EventLog(log.db_path, readonly=True))

    for bad_sql in (
        "DELETE FROM events WHERE seq = 1",
        "UPDATE events SET content = 'hacked' WHERE seq = 1",
        "INSERT INTO events(date, content) VALUES ('2026-01-01', 'injected')",
        "DROP TABLE events",
        "PRAGMA writable_schema = ON",
        "SELECT 1; DELETE FROM events",
    ):
        res = tools.log_query(sql=bad_sql)
        assert "error" in res

    assert log.count() == 3


def test_checkpoint_and_verify(tmp_path: Path) -> None:
    log = _make_populated_log(tmp_path)
    cp = log.checkpoint()
    assert cp["event_count"] == 3
    log.verify_checkpoint(cp)

    # Appending another event must invalidate the frozen checkpoint
    log.append(EventRecord(seq=4, date="2026-01-01T00:00:00Z", content="New event"))
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        log.verify_checkpoint(cp)


def test_gemini_helium_pricing() -> None:
    # 1M input (800k cached, 200k uncached), 100k output, 100k thoughts
    cost = estimate_cost_usd(
        "gemini-helium",
        input_tokens=1_000_000,
        cached_input_tokens=800_000,
        output_tokens=100_000,
        thoughts_tokens=100_000,
    )
    # 0.2 * 1.50 + 0.8 * 0.075 + 0.2 * 7.50 = 0.30 + 0.06 + 1.50 = 1.86
    assert abs(cost.usd - 1.86) < 1e-9


def test_agent_multi_turn_memory_and_app_routing(tmp_path: Path) -> None:
    log = _make_populated_log(tmp_path)
    tools = LogMemoryTools(EventLog(log.db_path, readonly=True))
    app_invocations: list[tuple[str, dict]] = []

    turn_idx = 0

    async def fake_generate(contents, gen_config):
        nonlocal turn_idx
        turn_idx += 1
        assert gen_config.thinking_config.thinking_level == "HIGH"
        if turn_idx == 1:
            part = types.Part(
                function_call=types.FunctionCall(
                    id="fc_1", name="log_search", args={"query": "coffee", "order_by": "date_desc"}
                )
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=500,
                    cached_content_token_count=0,
                    candidates_token_count=40,
                    thoughts_token_count=120,
                ),
            )
        if turn_idx == 2:
            # Verify tool response from log_search reached the model
            last_parts = contents[-1].parts
            assert last_parts[0].function_response.name == "log_search"
            assert "Sightglass" in str(last_parts[0].function_response.response)
            part = types.Part(
                function_call=types.FunctionCall(
                    id="fc_2", name="place_order", args={"cafe": "Sightglass", "drink": "cortado"}
                )
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=900,
                    cached_content_token_count=450,
                    candidates_token_count=30,
                    thoughts_token_count=80,
                ),
            )
        part = types.Part.from_text(text="Ordered your cortado at Sightglass.")
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1100,
                cached_content_token_count=850,
                candidates_token_count=20,
                thoughts_token_count=50,
            ),
        )

    async def fake_call_app(name: str, args: dict) -> dict:
        app_invocations.append((name, args))
        return {"ok": True, "order_id": "ord-123"}

    agent = GeminiLogAgent(
        tools,
        config=AgentConfig(model="gemini-helium", thinking_level="high"),
        generate_fn=fake_generate,
    )
    result = asyncio.run(
        agent.run(
            "[2026-01-15] Please order my usual morning coffee.",
            app_tool_specs=[
                {
                    "name": "place_order",
                    "description": "Place a cafe order",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"cafe": {"type": "string"}, "drink": {"type": "string"}},
                        "required": ["cafe", "drink"],
                    },
                }
            ],
            call_app=fake_call_app,
        )
    )

    assert result.reply == "Ordered your cortado at Sightglass."
    assert result.memory_tool_calls == 1
    assert result.app_tool_calls == 1
    assert result.totals.model_calls == 3
    assert result.totals.cached_input_tokens == 1300
    assert result.totals.usd > 0
    assert app_invocations == [("place_order", {"cafe": "Sightglass", "drink": "cortado"})]
