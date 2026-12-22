"""Offline integration tests against the real DolphinBench dataset and stdio MCP server."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_memory.agent import AgentConfig, GeminiLogAgent
from agent_memory.event_log import EventLog
from agent_memory.tools import LogMemoryTools
from benchmarks.run_dolphinbench import (
    DEFAULT_DOLPHINBENCH_DIR,
    _StubAdapter,
    _ensure_dolphinbench_on_path,
    _format_mcp_result,
    ingest_persona_log,
)


@pytest.mark.skipif(
    not (DEFAULT_DOLPHINBENCH_DIR / "registry/personas/alex/life_sim.yaml").exists(),
    reason="DolphinBench repo not cloned",
)
def test_real_dolphinbench_ingest_and_mcp_pipeline(tmp_path: Path) -> None:
    dolphin_root = DEFAULT_DOLPHINBENCH_DIR
    _ensure_dolphinbench_on_path(dolphin_root)

    # 1. Initialize DolphinBench Runner before writing run artifacts
    from graders.mechanical import load_tool_calls
    from harness.dataset import load_test
    from harness.runner import Runner
    from harness.submission import read_release

    release = read_release(dolphin_root)
    runner = Runner(
        release,
        tmp_path,
        _StubAdapter(sys.executable),
        identity={"offline_test": True},
        release_root=dolphin_root,
    )

    # 2. Real verbatim ingestion of Alex's ~500k-token history ($0 cost)
    cp = ingest_persona_log("alex", dolphin_root, tmp_path)
    assert cp["event_count"] > 1000
    assert cp["ingest_cost_usd"] == 0.0

    # Verify FTS5 search finds real historical facts from Alex's history
    event_log = EventLog(tmp_path / "event_logs/alex.sqlite", readonly=True)
    log_tools = LogMemoryTools(event_log)
    hits = log_tools.log_search(query="metrics-router", limit=5)
    assert hits["count"] >= 1
    assert any("metrics-router" in h["content"] for h in hits["hits"])

    # 3. Spin up real DolphinBench Runner._apps + stdio mock_mcp for alex/001
    spec = load_test(dolphin_root / "tests/alex/001.yaml")
    apps_cfg = runner._apps("tests", "alex", "001", spec)

    turn = 0

    async def fake_generate(contents, gen_config):
        nonlocal turn
        turn += 1
        if turn == 1:
            part = types.Part(
                function_call=types.FunctionCall(
                    id="c1",
                    name="log_search",
                    args={"query": "exception intake sample Hema", "limit": 5},
                )
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1000,
                    cached_content_token_count=0,
                    candidates_token_count=50,
                    thoughts_token_count=100,
                ),
            )
        if turn == 2:
            part = types.Part(
                function_call=types.FunctionCall(
                    id="c2",
                    name="send_slack_dm",
                    args={"user": "hema", "message": "Offline smoke test closeout."},
                )
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1500,
                    cached_content_token_count=900,
                    candidates_token_count=40,
                    thoughts_token_count=80,
                ),
            )
        part = types.Part.from_text(text="Sent closeout to Hema.")
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1700,
                cached_content_token_count=1400,
                candidates_token_count=15,
                thoughts_token_count=30,
            ),
        )

    async def run_with_real_mcp():
        params = StdioServerParameters(
            command=apps_cfg["command"],
            args=list(apps_cfg["args"]),
            env=dict(apps_cfg["env"]),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                mcp_tools = (await session.list_tools()).tools
                app_specs = [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "inputSchema": t.inputSchema or {"type": "object", "properties": {}},
                    }
                    for t in mcp_tools
                ]

                async def call_app(name: str, args: dict) -> dict:
                    return _format_mcp_result(await session.call_tool(name, arguments=args))

                agent = GeminiLogAgent(
                    log_tools,
                    config=AgentConfig(model="gemini-helium", thinking_level="high"),
                    generate_fn=fake_generate,
                )
                return await agent.run(
                    f"[{spec['narrative_anchor_date']}] {spec['test']}",
                    app_tool_specs=app_specs,
                    call_app=call_app,
                )

    result = asyncio.run(run_with_real_mcp())
    assert result.memory_tool_calls == 1
    assert result.app_tool_calls == 1

    calls_path = Path(apps_cfg["env"]["DOLPHINBENCH_LOG_PATH"])
    recorded = load_tool_calls(calls_path)
    assert len(recorded) == 1
    assert recorded[0]["tool"] == "send_slack_dm"
    assert recorded[0]["result"]["ok"] is True
    assert recorded[0]["result"]["user"] == "hema"
