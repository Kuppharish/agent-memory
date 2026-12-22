#!/usr/bin/env python3
"""Resumable DolphinBench subset runner for the SQLite + FTS5 log-based memory system.

Supports two execution backends:
  - `agy` (default): runs Antigravity CLI (`agy -p --model gemini-helium-high`) in an
    isolated per-test workspace with our read-only `memory_log` MCP server and
    DolphinBench's official `dolphin_apps` MCP server (covered by your Antigravity
    subscription; no Gemini API key needed).
  - `gemini_api`: runs our Python `GeminiLogAgent` directly against `google-genai`
    (`model="gemini-helium"`, `thinking_level="HIGH"`) using `GEMINI_API_KEY`.

Runs:
  1. Verbatim $0-cost ingestion of each persona's `life_sim.yaml` into a per-persona
     immutable SQLite + FTS5 EventLog (with SHA-256 checkpoint verification).
  2. Fresh per-test evaluation using DolphinBench's official local stdio MCP simulated
     apps (`mock_mcp`) and read-only `log_describe` / `log_search` / `log_query` tools.
  3. Official DolphinBench mechanical + semantic grading (`grade_tool_trace`).
  4. Detailed per-test audit JSON, grades, and aggregated accuracy/token/cost/latency summary.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOLPHINBENCH_DIR = REPO_ROOT / "dolphinbench"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_memory.agent import AgentConfig, DEFAULT_SYSTEM_PROMPT, GeminiLogAgent
from agent_memory.cache_builder import BuildConfig, build_tiered_cache
from agent_memory.event_log import EventLog, EventRecord
from agent_memory.pointer_cache_builder import PointerBuildConfig, build_pointer_cache
from agent_memory.pricing import estimate_cost_usd
from agent_memory.semantic_pointer_builder import (
    SemanticPointerBuildConfig,
    build_semantic_pointer_cache,
)
from agent_memory.tiered_store import TieredMemoryStore
from agent_memory.tools import LogMemoryTools, TieredMemoryTools
from benchmarks.dolphinbench_judge import configure_dolphinbench_judge, find_agy_binary

PERSONAS = ("alex", "morgan", "riley")
RAW_MEMORY_TOOL_NAMES = {"log_describe", "log_search", "log_query"}
TIERED_MEMORY_TOOL_NAMES = {
    "index_lookup",
    "index_list",
    "log_read",
    "log_describe",
    "log_search",
    "log_query",
}

TIERED_SYSTEM_PROMPT = "\n".join(
    [
        "You are a helpful personal assistant with access to the user's apps and a 3-tier memory hierarchy over their verbatim event log:",
        "- **L0 Hot Cache (below, 0 hops):** Active standing rules, preferences, profile, and key contacts verified through the latest event (`verified_through`).",
        "- **L1 High-Scent Index (1 hop via `index_lookup` / `index_list`):** Canonical entity/topic timelines and episode summaries with exact L2 `source_seqs` pointers.",
        "- **L2 Immutable Event Log (verbatim truth via `log_read`, `log_search`, `log_query`):** Every original dated user message.",
        "",
        "FAST, HIGH-ACCURACY RETRIEVAL WORKFLOW (target 1-4 memory calls total):",
        "1. **Trust L0 for standing rules & verified preferences (0 hops):** Automatically apply relevant standing rules (formatting, email CC, calendar boundaries, signatures) and verified preferences/contacts. When L0 lists multiple addresses or exact rules, call `log_read` on its cited `seq`s only if you need exact wording or to pick the exact address used in that thread.",
        "2. **Jump via L1 (1 hop):** Run 1-2 targeted `index_lookup` calls for the specific people, companies, projects, or incidents in the request to get their timeline and exact `source_seqs`.",
        "3. **Verify verbatim in L2 (1 hop):** Call `log_read(seqs=[...])` once on the key/latest `source_seqs` from L1 so every number, date, quote, address, and caveat (e.g. planned vs confirmed) is 100% faithful to the original messages.",
        "4. **STOP searching once verified:** Because L0 and L1 already index the complete log through the latest `seq`, do NOT run speculative negative-proof `log_search` or `log_query` scans (e.g., searching for unmentioned allergies, milk types, or hypothetical overrides) once L0 + L1 + `log_read` have answered the request. Only fall back to `log_search`/`log_query` if `index_lookup` returned no match or a concrete required field is still missing.",
        "5. **Act immediately:** Complete the request accurately using the `dolphin_apps` tools.",
    ]
)

POINTER_TIERED_SYSTEM_PROMPT = "\n".join(
    [
        "You are a helpful personal assistant with access to the user's apps and a pointer-first 3-tier memory system over their verbatim event log:",
        "- **L0 Hot Cache (below, 0 hops):** ONLY global unprompted standing rules (verbatim quotes + `seq` IDs) and deterministic contact frequency counts. It does NOT summarize topic-specific policies.",
        "- **L1 High-Scent Pointer Index (1 hop via `index_lookup` / `index_list`):** Exact deterministic `entity/contact/month -> source_seqs` pointer index into L2.",
        "- **L2 Immutable Event Log (verbatim truth via `log_read`, `log_search`, `log_query`):** Every original dated user message.",
        "",
        "POINTER-FIRST LOSSLESS RETRIEVAL WORKFLOW:",
        "1. **Apply L0 global standing rules automatically:** Follow any relevant global standing rule verbatim (e.g., draft formatting, external email CC using the highest-frequency address unless a thread specifies otherwise, signatures, standing calendar hold boundaries — never invent extra override categories beyond the quoted rule).",
        "2. **Jump via L1 (`index_lookup`) → ALWAYS read verbatim L2 (`log_read`):** Call `index_lookup` (1-2 targeted queries) for the people, companies, projects, or topics in the request to get their exact `source_seqs`. Then ALWAYS call `log_read(seqs=[...])` on the key and latest `source_seqs` so you read the complete, verbatim L2 messages — never rely solely on truncated L1 excerpts for multi-clause rules, caveats, approvals, or planned-vs-confirmed distinctions!",
        "3. **Targeted fallback when needed:** If `index_lookup` misses a synonym or you need to verify whether a later message updated a specific topic/rule, run 1-2 targeted `log_search` calls (`order_by=\"date_desc\"` or `\"relevance\"`) and `log_read` any relevant hits. Once you have read the relevant verbatim L2 messages, stop searching and act — do not waste turns on redundant speculative SQL scans.",
        "4. **Act accurately:** Complete the request faithfully using the `dolphin_apps` tools.",
    ]
)

SEMANTIC_POINTER_SYSTEM_PROMPT = "\n".join(
    [
        "You are a helpful personal assistant with access to the user's apps and a fast, lossless 3-tier memory hierarchy:",
        "- **L0 Hot Cache (below, 0 hops):** Verbatim global standing rules + exact contact frequency counts, verified through the latest event (`verified_through`).",
        "- **L1 Semantic Pointer Index (1 hop via `index_lookup` / `index_list`):** High-scent semantic topic/thread cards + exact contacts pointing directly to ALL linked L2 `source_seqs` (pointer-only — no paraphrased summaries).",
        "- **L2 Immutable Event Log (verbatim truth via `log_read`, `log_search`, `log_query`):** Every original dated user message.",
        "",
        "FAST LOSSLESS RETRIEVAL WORKFLOW (target 2-6 memory calls total):",
        "1. **Apply L0 global standing rules (0 hops):** Automatically follow relevant L0 rules verbatim (draft formatting, external email CC using the highest-frequency address unless a thread specifies otherwise, signatures, standing calendar hold boundaries — never invent extra override categories).",
        "2. **Jump via L1 (`index_lookup`, 1 hop):** Call `index_lookup` (1-2 targeted queries) for the topic, person, company, or incident in the request to get the exact `source_seqs` list across the full timeline.",
        "3. **Read verbatim L2 (`log_read`, 1 hop):** ALWAYS call `log_read(seqs=[...])` in a single batch on the key and latest `source_seqs` from L1 (up to 20 seqs at once!) so you have the exact verbatim wording, numbers, caveats, approvals, and planned-vs-confirmed distinctions.",
        "4. **Stop once verified:** Because L1 semantically indexes every thread through the latest `seq` and `log_read` gives you verbatim L2 truth, STOP searching and act immediately once `index_lookup` + `log_read` answer the request. Only fall back to 1-2 `log_search` calls if `index_lookup` returned no matching topic or a concrete required field is still missing — avoid broad speculative `log_query` scans.",
        "5. **Act accurately:** Complete the request using the `dolphin_apps` tools.",
    ]
)


def _ensure_dolphinbench_on_path(dolphin_root: Path) -> None:
    resolved = str(dolphin_root.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


class _StubAdapter:
    """Minimal adapter stub used solely so DolphinBench's Runner._apps() works locally."""

    def __init__(self, app_python: str) -> None:
        self.app_python = app_python

    def identity(self) -> dict[str, Any]:
        return {"harness": "agent-memory-log-sqlite-fts5"}

    def total_cost_usd(self, phase: str) -> float:
        return 0.0


def ingest_persona_log(
    persona: str,
    dolphin_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Ingest a persona's dated history verbatim into an immutable SQLite + FTS5 EventLog.

    Ingestion cost is strictly $0.00 (no write-time LLM calls or embeddings).
    """
    logs_dir = out_dir / "event_logs"
    db_path = logs_dir / f"{persona}.sqlite"
    checkpoint_path = logs_dir / f"{persona}_checkpoint.json"

    if db_path.exists() and checkpoint_path.exists():
        expected = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        EventLog(db_path, readonly=True).verify_checkpoint(expected)
        return expected

    started = time.monotonic()
    life_sim_path = dolphin_root / "registry" / "personas" / persona / "life_sim.yaml"
    life_sim = yaml.load(life_sim_path.read_text(encoding="utf-8"), Loader=yaml.CSafeLoader)

    if db_path.exists():
        db_path.unlink()
    event_log = EventLog(db_path, readonly=False)

    records: list[EventRecord] = []
    seq = 0
    for session in life_sim["sessions"]:
        session_id = str(session.get("id", ""))
        ts = str(session.get("narrative_date", ""))
        for text in session.get("messages", []):
            seq += 1
            records.append(
                EventRecord(
                    seq=seq,
                    event_type="MessageLog",
                    date=ts,
                    actor="user",
                    session_id=session_id,
                    content=str(text),
                )
            )

    event_log.append_many(records)
    event_log.optimize_fts()
    checkpoint = event_log.checkpoint()
    checkpoint["persona"] = persona
    checkpoint["ingest_ms"] = round((time.monotonic() - started) * 1000.0, 2)
    checkpoint["ingest_cost_usd"] = 0.0

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    return checkpoint


def _format_mcp_result(result: Any) -> dict[str, Any]:
    content = getattr(result, "content", None) or []
    parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(json.dumps(item, default=str))
    joined = "\n".join(parts).strip()
    is_error = bool(getattr(result, "isError", False))
    if is_error:
        return {"ok": False, "error": joined or "MCP tool returned error"}
    if joined:
        try:
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except json.JSONDecodeError:
            return {"text": joined}
    return {"ok": True}


async def _discover_mcp_tool_names(apps_cfg: dict[str, Any]) -> list[str]:
    """Quickly list tool names exposed by DolphinBench's MCP server so agy loads them eagerly."""
    params = StdioServerParameters(
        command=apps_cfg["command"],
        args=list(apps_cfg["args"]),
        env=dict(apps_cfg.get("env") or {}),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            resp = await session.list_tools()
            return [t.name for t in resp.tools]


async def _run_agent_with_mcp(
    *,
    db_path: Path,
    apps_cfg: dict[str, Any],
    dated_message: str,
    agent_config: AgentConfig,
    memory_mode: str = "raw_log",
) -> dict[str, Any]:
    """Connect to DolphinBench's local stdio MCP server and run the Gemini API log agent."""
    event_log = EventLog(db_path, readonly=True)
    if memory_mode in ("tiered_l0_l1", "pointer_l0_l1", "semantic_pointer_l0_l1"):
        log_tools: LogMemoryTools = TieredMemoryTools(event_log)
        l0_block = TieredMemoryStore(event_log).render_l0_prompt()
        base_prompt = {
            "tiered_l0_l1": TIERED_SYSTEM_PROMPT,
            "pointer_l0_l1": POINTER_TIERED_SYSTEM_PROMPT,
            "semantic_pointer_l0_l1": SEMANTIC_POINTER_SYSTEM_PROMPT,
        }[memory_mode]
        sys_prompt = f"{base_prompt}\n\n{l0_block}"
    else:
        log_tools = LogMemoryTools(event_log)
        sys_prompt = agent_config.system_prompt
    agent = GeminiLogAgent(log_tools, config=agent_config)

    params = StdioServerParameters(
        command=apps_cfg["command"],
        args=list(apps_cfg["args"]),
        env=dict(apps_cfg.get("env") or {}),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools_resp = await session.list_tools()
            app_tool_specs = [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "inputSchema": t.inputSchema or {"type": "object", "properties": {}},
                }
                for t in mcp_tools_resp.tools
            ]

            async def _call_app(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                res = await session.call_tool(name, arguments=arguments or {})
                return _format_mcp_result(res)

            run_result = await agent.run(
                dated_message,
                app_tool_specs=app_tool_specs,
                call_app=_call_app,
                system_prompt=sys_prompt,
            )
            return run_result.to_audit_dict()


def _resolve_agy_model(model: str, thinking_level: str) -> str:
    """Map (model, thinking_level) to an Antigravity CLI model identifier."""
    m = model.strip()
    level = thinking_level.strip().lower()
    if m.endswith(("-low", "-medium", "-high", "-xhigh")):
        return m
    return f"{m}-{level}"


def _run_agent_with_agy(
    *,
    db_path: Path,
    apps_cfg: dict[str, Any],
    dated_message: str,
    agent_config: AgentConfig,
    memory_mode: str = "raw_log",
    l0_prompt_block: str = "",
    timeout_seconds: int = 360,
) -> dict[str, Any]:
    """Run one DolphinBench test via headless Antigravity CLI (`agy -p`) in an isolated temp dir."""
    agy_bin = find_agy_binary()
    agy_model = _resolve_agy_model(agent_config.model, agent_config.thinking_level)

    # Discover the active DolphinBench app tools so we can mark every one eager
    # (avoids lazy file-read hops and keeps built-in file/shell tools completely unused).
    app_tool_names = asyncio.run(_discover_mcp_tool_names(apps_cfg))

    use_tiered = memory_mode in ("tiered_l0_l1", "pointer_l0_l1", "semantic_pointer_l0_l1")
    mem_tool_names = TIERED_MEMORY_TOOL_NAMES if use_tiered else RAW_MEMORY_TOOL_NAMES
    mcp_args = ["-m", "agent_memory.mcp_server", "--db", str(db_path.resolve())]
    if not use_tiered:
        mcp_args.append("--raw-only")

    mcp_config = {
        "mcpServers": {
            "memory_log": {
                "command": sys.executable,
                "args": mcp_args,
                "env": {"PYTHONPATH": str(REPO_ROOT)},
                "tools": {name: {"eager": True} for name in sorted(mem_tool_names)},
            },
            "dolphin_apps": {
                "command": apps_cfg["command"],
                "args": list(apps_cfg["args"]),
                "env": dict(apps_cfg.get("env") or {}),
                "tools": {name: {"eager": True} for name in app_tool_names},
            },
        }
    }

    if use_tiered:
        base_sys = {
            "tiered_l0_l1": TIERED_SYSTEM_PROMPT,
            "pointer_l0_l1": POINTER_TIERED_SYSTEM_PROMPT,
            "semantic_pointer_l0_l1": SEMANTIC_POINTER_SYSTEM_PROMPT,
        }[memory_mode]
        prompt = (
            f"{base_sys}\n\n"
            f"{l0_prompt_block}\n\n"
            "IMPORTANT TOOL RULES:\n"
            "- Use ONLY the `memory_log` MCP tools (`mcp_memory_log_index_lookup`, `mcp_memory_log_index_list`, "
            "`mcp_memory_log_log_read`, `mcp_memory_log_log_search`, `mcp_memory_log_log_query`, "
            "`mcp_memory_log_log_describe`) to inspect memory.\n"
            "- Use ONLY the `dolphin_apps` MCP tools (`mcp_dolphin_apps_*`) to inspect app state and take actions.\n"
            "- Do NOT run shell commands, do NOT read or write local files, and do NOT browse the web.\n\n"
            f"USER REQUEST:\n{dated_message}"
        )
    else:
        prompt = (
            f"{DEFAULT_SYSTEM_PROMPT}\n\n"
            "IMPORTANT TOOL RULES:\n"
            "- Use ONLY the `memory_log` MCP tools (`mcp_memory_log_log_search`, `mcp_memory_log_log_query`, "
            "`mcp_memory_log_log_describe`) to inspect past user messages.\n"
            "- Use ONLY the `dolphin_apps` MCP tools (`mcp_dolphin_apps_*`) to inspect app state and take actions.\n"
            "- Do NOT run shell commands, do NOT read or write local files, and do NOT browse the web.\n\n"
            f"USER REQUEST:\n{dated_message}"
        )

    started = time.monotonic()
    state_path = Path(apps_cfg["env"]["DOLPHINBENCH_STATE_PATH"])
    initial_state_bytes = state_path.read_bytes() if state_path.exists() else None
    proc: subprocess.CompletedProcess[str] | None = None
    last_err: str | None = None
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="dolphin-agy-task-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            agents_dir = tmp_path / ".agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / "mcp_config.json").write_text(
                json.dumps(mcp_config, indent=2) + "\n", encoding="utf-8"
            )

            # Reset state.json and calls.jsonl before each attempt so retries stay clean.
            if initial_state_bytes is not None:
                state_path.write_bytes(initial_state_bytes)
            calls_log = Path(apps_cfg["env"]["DOLPHINBENCH_LOG_PATH"])
            calls_log.write_text("", encoding="utf-8")

            settings = {
                "trustedWorkspaces": [str(tmp_path)],
                "allowNonWorkspaceAccess": False,
            }
            cmd = [
                agy_bin,
                "-p",
                prompt,
                "--model",
                agy_model,
                "--output-format",
                "stream-json",
                "--dangerously-skip-permissions",
                "--disable-slash-commands",
                "--settings",
                json.dumps(settings),
            ]

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_path),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                last_err = f"agy timed out after {timeout_seconds}s (attempt {attempt + 1})"
                time.sleep(min(20.0, 3.0 * (2**attempt)))
                continue

            if proc.returncode == 0 and proc.stdout.strip():
                last_err = None
                break
            last_err = f"agy exited with rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}"
        time.sleep(min(20.0, 3.0 * (2**attempt)))

    duration_ms = (time.monotonic() - started) * 1000.0
    if last_err is not None or proc is None:
        raise RuntimeError(last_err or "agy failed with no output")

    events: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    result_payload: dict[str, Any] = {}
    tool_trace: list[dict[str, Any]] = []
    memory_calls = 0
    app_calls = 0
    model_calls = 0

    for evt in events:
        etype = evt.get("event")
        if etype == "step_update":
            su = evt.get("step_update") or {}
            if su.get("state") == "DONE":
                stype = su.get("step_type")
                if stype == "agent_response":
                    model_calls += 1
                elif stype == "tool":
                    tname = str(su.get("tool_name") or "")
                    tinfo = su.get("tool_info") or {}
                    if tname.startswith("mcp_memory_log_") or tname in TIERED_MEMORY_TOOL_NAMES:
                        memory_calls += 1
                    elif tname.startswith("mcp_dolphin_apps_"):
                        app_calls += 1
                    elif tname == "call_mcp_tool":
                        params = tinfo.get("parameters") or {}
                        srv = str(params.get("ServerName") or "")
                        if srv == "memory_log":
                            memory_calls += 1
                        elif srv == "dolphin_apps":
                            app_calls += 1
                    tool_trace.append(
                        {
                            "step_index": su.get("step_index"),
                            "tool_name": tname,
                            "duration_seconds": su.get("duration_seconds"),
                            "parameters": tinfo.get("parameters"),
                            "output_preview": str(tinfo.get("output") or "")[:1500],
                            "error": tinfo.get("error"),
                        }
                    )
        elif etype == "result":
            result_payload = evt.get("result") or {}

    if result_payload.get("status") not in (None, "SUCCESS"):
        raise RuntimeError(
            f"agy status={result_payload.get('status')}: {result_payload.get('error') or ''}"
        )

    usage = result_payload.get("usage") or {}
    # In agy stream-json, `input_tokens` is uncached input and `cache_read_tokens` is cached input;
    # `output_tokens` already includes `thinking_tokens`.
    uncached_in = int(usage.get("input_tokens") or 0)
    cached_in = int(usage.get("cache_read_tokens") or 0)
    total_in = uncached_in + cached_in
    total_out = int(usage.get("output_tokens") or 0)
    thinking_tok = int(usage.get("thinking_tokens") or 0)
    visible_out = max(0, total_out - thinking_tok)

    # Compute API-equivalent USD cost at published Gemini Helium rates (for Pareto comparison;
    # actual billing under Antigravity subscription is $0 out-of-pocket API cost).
    base_model = "gemini-helium" if "helium" in agy_model else agent_config.model
    equiv = estimate_cost_usd(
        base_model,
        input_tokens=total_in,
        cached_input_tokens=cached_in,
        output_tokens=visible_out,
        thoughts_tokens=thinking_tok,
    )
    cache_hit_pct = (100.0 * cached_in / total_in) if total_in > 0 else 0.0

    return {
        "backend": "agy",
        "model": agy_model,
        "thinking_level": agent_config.thinking_level.upper(),
        "conversation_id": result_payload.get("conversation_id"),
        "reply": str(result_payload.get("response") or "").strip(),
        "duration_ms": round(
            float(result_payload.get("duration_seconds") or (duration_ms / 1000.0)) * 1000.0,
            2,
        ),
        "steps": len(tool_trace) + model_calls,
        "memory_tool_calls": memory_calls,
        "app_tool_calls": app_calls,
        "totals": {
            "input_tokens": total_in,
            "uncached_input_tokens": uncached_in,
            "cached_input_tokens": cached_in,
            "cache_hit_pct": round(cache_hit_pct, 2),
            "output_tokens": visible_out,
            "thoughts_tokens": thinking_tok,
            "billable_output_tokens": total_out,
            "model_calls": model_calls,
            "usd": round(equiv.usd, 6),
        },
        "tool_trace": tool_trace,
    }


def run_and_grade_one(
    *,
    runner: Any,
    dolphin_root: Path,
    persona: str,
    test_path: Path,
    out_dir: Path,
    agent_config: AgentConfig,
    backend: str = "agy",
    memory_mode: str = "raw_log",
    l0_prompt_block: str = "",
    skip_grading: bool = False,
) -> dict[str, Any]:
    _ensure_dolphinbench_on_path(dolphin_root)
    from graders.mechanical import grade_tool_trace, load_tool_calls
    from harness.dataset import load_test

    spec = load_test(test_path)
    tid = str(spec.get("id") or test_path.stem).zfill(3)
    audit_path = out_dir / "audit" / f"{persona}_{tid}.json"
    grade_path = out_dir / "grades" / f"{persona}_{tid}.json"
    db_path = out_dir / "event_logs" / f"{persona}.sqlite"

    prompt = (
        spec["test"]["prompt"]
        if isinstance(spec.get("test"), dict)
        else str(spec.get("test") or spec.get("prompt"))
    )
    narrative_time = str(spec.get("narrative_anchor_date") or spec.get("narrative_time") or "")
    dated_message = f"[{narrative_time}] {prompt}"

    if not audit_path.exists():
        apps_cfg = runner._apps("tests", persona, tid, spec)
        try:
            if backend == "agy":
                audit = _run_agent_with_agy(
                    db_path=db_path,
                    apps_cfg=apps_cfg,
                    dated_message=dated_message,
                    agent_config=agent_config,
                    memory_mode=memory_mode,
                    l0_prompt_block=l0_prompt_block,
                )
            else:
                audit = asyncio.run(
                    _run_agent_with_mcp(
                        db_path=db_path,
                        apps_cfg=apps_cfg,
                        dated_message=dated_message,
                        agent_config=agent_config,
                        memory_mode=memory_mode,
                    )
                )
            audit["persona"] = persona
            audit["test_id"] = tid
            audit["dated_message"] = dated_message
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            return {
                "persona": persona,
                "tid": tid,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    else:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if skip_grading:
        return {
            "persona": persona,
            "tid": tid,
            "passed": None,
            "totals": audit.get("totals", {}),
            "duration_ms": audit.get("duration_ms", 0.0),
            "memory_tool_calls": audit.get("memory_tool_calls", 0),
            "app_tool_calls": audit.get("app_tool_calls", 0),
        }

    if not grade_path.exists():
        calls_path = out_dir / "apps" / persona / tid / "calls.jsonl"
        calls = load_tool_calls(calls_path) if calls_path.exists() else []
        grade_cfg = copy.deepcopy(spec["grade"]["config"])
        grade_cfg["raise_on_judge_error"] = True
        try:
            grade = grade_tool_trace(calls, grade_cfg, test_message=prompt)
        except Exception as exc:
            return {
                "persona": persona,
                "tid": tid,
                "passed": False,
                "totals": audit.get("totals", {}),
                "duration_ms": audit.get("duration_ms", 0.0),
                "error": f"grading error ({type(exc).__name__}: {exc})",
            }
        grade_path.parent.mkdir(parents=True, exist_ok=True)
        grade_path.write_text(json.dumps(grade, indent=2) + "\n", encoding="utf-8")
    else:
        grade = json.loads(grade_path.read_text(encoding="utf-8"))

    return {
        "persona": persona,
        "tid": tid,
        "passed": bool(grade.get("passed")),
        "passed_checks": grade.get("passed_checks"),
        "total_checks": grade.get("total_checks"),
        "totals": audit.get("totals", {}),
        "duration_ms": audit.get("duration_ms", 0.0),
        "memory_tool_calls": audit.get("memory_tool_calls", 0),
        "app_tool_calls": audit.get("app_tool_calls", 0),
    }


def select_test_files(
    dolphin_root: Path,
    persona: str,
    *,
    limit: int | None = None,
    test_ids: list[str] | None = None,
) -> list[Path]:
    test_dir = dolphin_root / "tests" / persona
    all_files = sorted(test_dir.glob("[0-9][0-9][0-9].yaml"))
    if test_ids:
        wanted = {str(t).zfill(3) for t in test_ids}
        return [p for p in all_files if p.stem in wanted]
    if limit is not None:
        return all_files[:limit]
    return all_files


def main(argv: list[str] | None = None) -> int:
    load_dotenv(REPO_ROOT / ".env")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dolphinbench-dir",
        type=Path,
        default=DEFAULT_DOLPHINBENCH_DIR,
        help="Path to cloned mem0ai/dolphinbench repository.",
    )
    parser.add_argument(
        "--backend",
        choices=("agy", "gemini_api"),
        default="agy",
        help="Agent execution backend: 'agy' (Antigravity CLI subscription) or 'gemini_api' (google-genai API key).",
    )
    parser.add_argument(
        "--memory-mode",
        choices=("raw_log", "tiered_l0_l1", "pointer_l0_l1", "semantic_pointer_l0_l1"),
        default="raw_log",
        help="Memory architecture: 'raw_log', 'tiered_l0_l1', 'pointer_l0_l1', or 'semantic_pointer_l0_l1'.",
    )
    parser.add_argument("--cache-build-model", default="gemini-helium-medium")
    parser.add_argument("--cache-l1-model", default="gemini-helium-low")
    parser.add_argument("--cache-chunk-size", type=int, default=100)
    parser.add_argument("--cache-concurrency", type=int, default=6)
    parser.add_argument("--model", default="gemini-helium")
    parser.add_argument("--thinking-level", default="high")
    parser.add_argument(
        "--personas",
        nargs="+",
        default=list(PERSONAS),
        choices=PERSONAS,
    )
    parser.add_argument(
        "--limit-per-persona",
        type=int,
        default=5,
        help="Number of tests per persona to run (default: 5; use 0 for all 200).",
    )
    parser.add_argument(
        "--test-ids",
        nargs="+",
        default=None,
        help="Optional explicit 3-digit test IDs to run per persona (e.g. 001 002 005).",
    )
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--judge-backend",
        choices=("agy", "gemini", "openai", "azure"),
        default="agy",
        help="LLM judge backend for DolphinBench field_llm_judge assertions.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional judge model override.",
    )
    parser.add_argument("--judge-thinking-level", default="medium")
    parser.add_argument("--skip-grading", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "runs" / "dolphinbench_helium_high",
    )
    args = parser.parse_args(argv)

    dolphin_root = args.dolphinbench_dir.resolve()
    _ensure_dolphinbench_on_path(dolphin_root)
    from harness.runner import Runner
    from harness.submission import read_release

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    judge_info: dict[str, Any] | None = None
    if not args.skip_grading:
        judge_info = configure_dolphinbench_judge(
            backend=args.judge_backend,
            model=args.judge_model,
            thinking_level=args.judge_thinking_level,
        )

    memory_system_name = {
        "raw_log": "raw_log_sqlite_fts5",
        "tiered_l0_l1": "tiered_l0_l1_l2_sqlite_fts5",
        "pointer_l0_l1": "pointer_l0_l1_l2_sqlite_fts5",
        "semantic_pointer_l0_l1": "semantic_pointer_l0_l1_l2_sqlite_fts5",
    }[args.memory_mode]
    release = read_release(dolphin_root)
    runner = Runner(
        release,
        out_dir,
        _StubAdapter(sys.executable),
        identity={"harness": f"agent-memory-{memory_system_name}"},
        release_root=dolphin_root,
    )

    checkpoints: dict[str, Any] = {}
    cache_stats: dict[str, Any] = {}
    l0_prompts: dict[str, str] = {}
    total_ingest_cost_usd = 0.0

    for persona in args.personas:
        cp = ingest_persona_log(persona, dolphin_root, out_dir)
        checkpoints[persona] = cp
        print(
            f"[ingest] {persona}: {cp['event_count']} events "
            f"({cp['date_min']} .. {cp['date_max']}) in {cp.get('ingest_ms', 0):.0f}ms ($0.00)",
            flush=True,
        )
        if args.memory_mode == "tiered_l0_l1":
            db_path = out_dir / "event_logs" / f"{persona}.sqlite"
            cstats = build_tiered_cache(
                db_path,
                work_dir=out_dir / "cache_build" / persona,
                config=BuildConfig(
                    model=args.cache_build_model,
                    chunk_size=args.cache_chunk_size,
                    concurrency=args.cache_concurrency,
                ),
            )
            cache_stats[persona] = cstats
            total_ingest_cost_usd += float(cstats.get("build_api_equiv_usd", 0.0))
            l0_prompts[persona] = TieredMemoryStore(EventLog(db_path, readonly=True)).render_l0_prompt()
        elif args.memory_mode == "pointer_l0_l1":
            db_path = out_dir / "event_logs" / f"{persona}.sqlite"
            cstats = build_pointer_cache(
                db_path,
                work_dir=out_dir / "cache_build" / persona,
                config=PointerBuildConfig(l0_model=args.cache_build_model),
            )
            cache_stats[persona] = cstats
            total_ingest_cost_usd += float(cstats.get("build_api_equiv_usd", 0.0))
            l0_prompts[persona] = TieredMemoryStore(EventLog(db_path, readonly=True)).render_l0_prompt()
        elif args.memory_mode == "semantic_pointer_l0_l1":
            db_path = out_dir / "event_logs" / f"{persona}.sqlite"
            cstats = build_semantic_pointer_cache(
                db_path,
                work_dir=out_dir / "cache_build" / persona,
                config=SemanticPointerBuildConfig(
                    l1_model=args.cache_l1_model,
                    l0_model=args.cache_build_model,
                    chunk_size=args.cache_chunk_size if args.cache_chunk_size != 100 else 200,
                    concurrency=args.cache_concurrency,
                ),
            )
            cache_stats[persona] = cstats
            total_ingest_cost_usd += float(cstats.get("build_api_equiv_usd", 0.0))
            l0_prompts[persona] = TieredMemoryStore(EventLog(db_path, readonly=True)).render_l0_prompt()

    agent_config = AgentConfig(
        model=args.model,
        thinking_level=args.thinking_level,
    )

    limit = None if args.limit_per_persona == 0 else args.limit_per_persona
    manifest = {
        "benchmark": "dolphinbench",
        "memory_system": memory_system_name,
        "memory_mode": args.memory_mode,
        "backend": args.backend,
        "model": _resolve_agy_model(agent_config.model, agent_config.thinking_level)
        if args.backend == "agy"
        else agent_config.model,
        "thinking_level": agent_config.thinking_level.upper(),
        "judge": judge_info,
        "personas": args.personas,
        "limit_per_persona": limit,
        "test_ids": args.test_ids,
        "concurrency": args.concurrency,
        "checkpoints": checkpoints,
        "cache_stats": cache_stats,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results: list[dict[str, Any]] = []
    errors = 0

    for persona in args.personas:
        test_files = select_test_files(
            dolphin_root,
            persona,
            limit=limit,
            test_ids=args.test_ids,
        )
        print(
            f"\n[{manifest['model']} ({args.backend}, {args.memory_mode}) | {persona}] "
            f"running {len(test_files)} tests (concurrency={args.concurrency})",
            flush=True,
        )
        done = 0
        passed_persona = 0
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futures = [
                pool.submit(
                    run_and_grade_one,
                    runner=runner,
                    dolphin_root=dolphin_root,
                    persona=persona,
                    test_path=tp,
                    out_dir=out_dir,
                    agent_config=agent_config,
                    backend=args.backend,
                    memory_mode=args.memory_mode,
                    l0_prompt_block=l0_prompts.get(persona, ""),
                    skip_grading=args.skip_grading,
                )
                for tp in test_files
            ]
            for fut in as_completed(futures):
                res = fut.result()
                results.append(res)
                done += 1
                if res.get("error"):
                    errors += 1
                    status = f"ERROR: {res['error'][:160]}"
                elif res.get("passed"):
                    passed_persona += 1
                    status = "PASS"
                elif res.get("passed") is False:
                    status = f"FAIL ({res.get('passed_checks')}/{res.get('total_checks')} checks)"
                else:
                    status = "DONE (ungraded)"
                cost = res.get("totals", {}).get("usd", 0.0)
                dur_s = res.get("duration_ms", 0.0) / 1000.0
                print(
                    f"  [{persona}/{res['tid']}] {status} | "
                    f"mem_calls={res.get('memory_tool_calls', 0)} app_calls={res.get('app_tool_calls', 0)} | "
                    f"{dur_s:.1f}s | api-equiv ${cost:.4f} ({done}/{len(test_files)})",
                    flush=True,
                )
                if done % 10 == 0 or done == len(test_files):
                    usd_so_far = sum(r.get("totals", {}).get("usd", 0.0) for r in results)
                    passed_so_far = sum(1 for r in results if r.get("passed") is True)
                    progress = {
                        "persona": persona,
                        "completed": len(results),
                        "passed": passed_so_far,
                        "errors": errors,
                        "accuracy": round(passed_so_far / len(results), 4) if results else 0.0,
                        "api_equiv_usd": round(usd_so_far, 6),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                    (out_dir / "progress.json").write_text(
                        json.dumps(progress, indent=2) + "\n", encoding="utf-8"
                    )
                    print(
                        f"  --- [progress] {len(results)} done | "
                        f"passed={passed_so_far}/{len(results)} ({100.0 * passed_so_far / len(results):.1f}%) | "
                        f"errors={errors} | api-equiv=${usd_so_far:.2f}",
                        flush=True,
                    )

    total_tasks = len(results)
    total_passed = sum(1 for r in results if r.get("passed") is True)
    total_input = sum(r.get("totals", {}).get("input_tokens", 0) for r in results)
    total_cached = sum(r.get("totals", {}).get("cached_input_tokens", 0) for r in results)
    total_output = sum(r.get("totals", {}).get("output_tokens", 0) for r in results)
    total_thoughts = sum(r.get("totals", {}).get("thoughts_tokens", 0) for r in results)
    total_usd = sum(r.get("totals", {}).get("usd", 0.0) for r in results)
    durations_ms = [r["duration_ms"] for r in results if r.get("duration_ms")]
    median_ms = statistics.median(durations_ms) if durations_ms else 0.0

    by_persona: dict[str, Any] = {}
    for persona in args.personas:
        pr = [r for r in results if r["persona"] == persona]
        pp = sum(1 for r in pr if r.get("passed") is True)
        by_persona[persona] = {
            "total": len(pr),
            "passed": pp,
            "accuracy": round((pp / len(pr)), 4) if pr else 0.0,
            "api_equiv_usd": round(sum(r.get("totals", {}).get("usd", 0.0) for r in pr), 6),
        }

    summary = {
        "memory_system": memory_system_name,
        "memory_mode": args.memory_mode,
        "backend": args.backend,
        "model": manifest["model"],
        "thinking_level": agent_config.thinking_level.upper(),
        "judge": judge_info,
        "total": total_tasks,
        "passed": total_passed,
        "errors": errors,
        "accuracy": round((total_passed / total_tasks), 4) if total_tasks else 0.0,
        "ingestion_cost_usd": round(total_ingest_cost_usd, 6),
        "evaluation_api_equiv_cost_usd": round(total_usd, 6),
        "total_api_equiv_cost_usd": round(total_ingest_cost_usd + total_usd, 6),
        "avg_api_equiv_cost_per_task_usd": round((total_usd / total_tasks), 6)
        if total_tasks
        else 0.0,
        "median_latency_ms": round(median_ms, 2),
        "tokens": {
            "input": total_input,
            "cached_input": total_cached,
            "cache_hit_pct": round((100.0 * total_cached / total_input), 2) if total_input else 0.0,
            "output": total_output,
            "thoughts": total_thoughts,
        },
        "cache_stats": cache_stats,
        "by_persona": by_persona,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== DONE: {manifest['model']} ({args.backend}, {args.memory_mode}) ===\n"
        f"Score:           {total_passed}/{total_tasks} ({summary['accuracy'] * 100:.1f}%)\n"
        f"Errors:          {errors}\n"
        f"Ingest cost:     ${total_ingest_cost_usd:.4f}\n"
        f"Eval cost:       ${total_usd:.4f} (avg ${summary['avg_api_equiv_cost_per_task_usd']:.4f}/task)\n"
        f"Total API-equiv: ${total_ingest_cost_usd + total_usd:.4f} ($0 direct API billing under agy subscription)\n"
        f"Cache hit:       {summary['tokens']['cache_hit_pct']:.1f}%\n"
        f"Median latency:  {median_ms / 1000.0:.2f}s\n"
        f"Output dir:      {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
