#!/usr/bin/env python3
"""Read-only stdio MCP server exposing the EventLog (and optional L1/L0 tiered) tools.

In raw_log mode:
  - log_describe, log_search, log_query

In tiered mode (when L1/L0 tables exist in the SQLite DB and --raw-only is not set):
  - index_lookup, index_list, log_read, log_describe, log_search, log_query

Usage:
  EVENT_LOG_DB=/path/to/persona.sqlite python -m agent_memory.mcp_server
  python -m agent_memory.mcp_server --db /path/to/persona.sqlite [--raw-only]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import types as mcp_types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from agent_memory.event_log import EventLog
from agent_memory.tiered_store import TieredMemoryStore
from agent_memory.tools import LogMemoryTools, TieredMemoryTools


def build_server(db_path: Path, *, raw_only: bool = False) -> Server:
    event_log = EventLog(db_path, readonly=True)
    use_tiered = (not raw_only) and TieredMemoryStore(event_log).has_tiered_cache()
    tools: LogMemoryTools = TieredMemoryTools(event_log) if use_tiered else LogMemoryTools(event_log)
    tool_defs = tools.tool_definitions()

    server = Server("agent-memory-log")

    @server.list_tools()
    async def list_tools() -> list[mcp_types.Tool]:
        return [
            mcp_types.Tool(
                name=t["name"],
                description=t["description"],
                inputSchema=t["inputSchema"],
            )
            for t in tool_defs
        ]

    @server.call_tool()
    async def call_tool(
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> list[mcp_types.TextContent]:
        result = tools.execute(name, arguments or {})
        return [
            mcp_types.TextContent(
                type="text",
                text=json.dumps(result, ensure_ascii=False, default=str),
            )
        ]

    return server


async def _serve(db_path: Path, *, raw_only: bool = False) -> None:
    server = build_server(db_path, raw_only=raw_only)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default=os.environ.get("EVENT_LOG_DB", ""),
        help="Path to the read-only EventLog SQLite database.",
    )
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Expose only L2 raw log tools even if L0/L1 tables exist.",
    )
    args = parser.parse_args(argv)
    if not args.db:
        print("Error: --db or EVENT_LOG_DB is required", file=sys.stderr)
        return 2
    db_path = Path(args.db).resolve()
    if not db_path.is_file():
        print(f"Error: EventLog database not found: {db_path}", file=sys.stderr)
        return 2
    asyncio.run(_serve(db_path, raw_only=args.raw_only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
