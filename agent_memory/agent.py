"""Gemini Helium tool-using agent loop with closed-loop SQLite FTS5 log retrieval."""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from agent_memory.pricing import UsageTotals, estimate_cost_usd
from agent_memory.tools import LogMemoryTools

DEFAULT_MODEL = "gemini-helium"
DEFAULT_THINKING_LEVEL = "HIGH"

DEFAULT_SYSTEM_PROMPT = "\n".join(
    [
        "You are a helpful personal assistant with access to the user's apps and verbatim thread event log.",
        "All past messages from the user are stored as `MessageLog` events (`seq`, `date`, `content`) in your thread event log.",
        "Before acting on the user's request, use the memory log tools (`log_search`, `log_query`, `log_describe`) to search and read relevant past messages, preferences, contacts, dates, policies, numbers, and updates.",
        "Always check whether later messages updated or superseded earlier facts or rules (for example, by sorting by `date DESC` / `seq DESC` or inspecting surrounding sequence ranges with `log_query`), then complete the request accurately using the available app tools.",
        "Do not guess missing details when you can search or query the event log.",
    ]
)

RETRYABLE_HTTP_CODES = {408, 409, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    thinking_level: str = DEFAULT_THINKING_LEVEL
    max_output_tokens: int = 16_384
    max_steps: int = 35
    max_retries: int = 5
    retry_base_seconds: float = 2.0
    retry_max_seconds: float = 30.0
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


@dataclass
class AgentRunResult:
    model: str
    thinking_level: str
    reply: str
    duration_ms: float
    totals: UsageTotals
    messages: list[dict[str, Any]] = field(default_factory=list)
    memory_tool_calls: int = 0
    app_tool_calls: int = 0
    steps: int = 0
    hit_max_steps: bool = False

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "thinking_level": self.thinking_level,
            "reply": self.reply,
            "duration_ms": round(self.duration_ms, 2),
            "steps": self.steps,
            "hit_max_steps": self.hit_max_steps,
            "memory_tool_calls": self.memory_tool_calls,
            "app_tool_calls": self.app_tool_calls,
            "totals": self.totals.to_dict(),
            "messages": self.messages,
        }


def _clean_json_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure a tool inputSchema is a clean JSON Schema object for Gemini."""
    if not schema or not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    cleaned = dict(schema)
    cleaned.pop("$schema", None)
    if "type" not in cleaned:
        cleaned["type"] = "object"
    if cleaned.get("type") == "object" and "properties" not in cleaned:
        cleaned["properties"] = {}
    return cleaned


def _to_function_declarations(tool_specs: list[dict[str, Any]]) -> list[types.FunctionDeclaration]:
    decls: list[types.FunctionDeclaration] = []
    for spec in tool_specs:
        decls.append(
            types.FunctionDeclaration(
                name=spec["name"],
                description=spec.get("description") or "",
                parameters_json_schema=_clean_json_schema(spec.get("inputSchema")),
            )
        )
    return decls


def _extract_response_text(candidate: Any) -> str:
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    chunks: list[str] = []
    for part in parts:
        # Skip internal thought parts when collecting the visible assistant reply.
        if getattr(part, "thought", False):
            continue
        text = getattr(part, "text", None)
        if text:
            chunks.append(text)
    return "\n".join(chunks).strip()


def _extract_function_calls(candidate: Any) -> list[Any]:
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or []
    calls = []
    for part in parts:
        fc = getattr(part, "function_call", None)
        if fc is not None:
            calls.append(fc)
    return calls


def _extract_usage(response: Any) -> tuple[int, int, int, int]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0, 0
    input_tokens = int(getattr(meta, "prompt_token_count", None) or 0)
    cached_tokens = int(getattr(meta, "cached_content_token_count", None) or 0)
    output_tokens = int(getattr(meta, "candidates_token_count", None) or 0)
    thoughts_tokens = int(getattr(meta, "thoughts_token_count", None) or 0)
    return input_tokens, cached_tokens, output_tokens, thoughts_tokens


def _normalize_thinking_level(level: str) -> str:
    normalized = level.strip().upper()
    valid = {"MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"}
    if normalized not in valid:
        raise ValueError(f"Unsupported thinking_level {level!r}; expected one of {sorted(valid)}")
    return normalized


class GeminiLogAgent:
    """Multi-turn agent pairing Gemini Helium with read-only SQLite FTS5 log tools."""

    def __init__(
        self,
        log_tools: LogMemoryTools,
        *,
        config: AgentConfig | None = None,
        client: genai.Client | None = None,
        generate_fn: Callable[[list[Any], types.GenerateContentConfig], Awaitable[Any]] | None = None,
    ) -> None:
        self.log_tools = log_tools
        self.config = config or AgentConfig()
        self.thinking_level = _normalize_thinking_level(self.config.thinking_level)
        self._client = client
        self._generate_fn = generate_fn

    def _get_client(self) -> genai.Client:
        if self._client is None:
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    async def _generate_with_retry(
        self,
        contents: list[Any],
        gen_config: types.GenerateContentConfig,
    ) -> Any:
        if self._generate_fn is not None:
            return await self._generate_fn(contents, gen_config)

        client = self._get_client()
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return await asyncio.to_thread(
                    client.models.generate_content,
                    model=self.config.model,
                    contents=contents,
                    config=gen_config,
                )
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code not in RETRYABLE_HTTP_CODES or attempt >= self.config.max_retries:
                    raise
                last_exc = exc
            except (TimeoutError, ConnectionError, OSError) as exc:
                if attempt >= self.config.max_retries:
                    raise
                last_exc = exc
            delay = min(
                self.config.retry_max_seconds,
                self.config.retry_base_seconds * (2**attempt),
            )
            await asyncio.sleep(delay)
        raise RuntimeError(f"Gemini generation failed after retries: {last_exc!r}")

    async def run(
        self,
        user_message: str,
        *,
        app_tool_specs: list[dict[str, Any]] | None = None,
        call_app: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        system_prompt: str | None = None,
    ) -> AgentRunResult:
        """Run a fresh single-task conversation until the agent produces a final response."""
        started = time.monotonic()
        memory_tool_specs = self.log_tools.tool_definitions()
        memory_tool_names = self.log_tools.tool_names
        combined_specs = [*memory_tool_specs, *(app_tool_specs or [])]

        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt or self.config.system_prompt,
            max_output_tokens=self.config.max_output_tokens,
            tools=[types.Tool(function_declarations=_to_function_declarations(combined_specs))],
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
        )

        contents: list[Any] = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
        ]
        transcript: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt or self.config.system_prompt},
            {"role": "user", "content": user_message},
        ]

        totals = UsageTotals()
        memory_calls = 0
        app_calls = 0
        final_reply = ""
        steps = 0
        hit_max_steps = False

        for step in range(1, self.config.max_steps + 1):
            steps = step
            response = await self._generate_with_retry(contents, gen_config)

            in_tok, cached_tok, out_tok, thought_tok = _extract_usage(response)
            breakdown = estimate_cost_usd(
                self.config.model,
                input_tokens=in_tok,
                cached_input_tokens=cached_tok,
                output_tokens=out_tok,
                thoughts_tokens=thought_tok,
            )
            totals.add(breakdown)

            candidates = getattr(response, "candidates", None) or []
            if not candidates:
                raise RuntimeError("Gemini returned no candidates")
            candidate = candidates[0]
            model_content = getattr(candidate, "content", None)
            if model_content is not None:
                # Append the exact returned Content so thought signatures stay intact.
                contents.append(model_content)

            reply_text = _extract_response_text(candidate)
            fn_calls = _extract_function_calls(candidate)

            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": reply_text,
                "usage": {
                    "input_tokens": breakdown.input_tokens,
                    "cached_input_tokens": breakdown.cached_input_tokens,
                    "output_tokens": breakdown.output_tokens,
                    "thoughts_tokens": breakdown.thoughts_tokens,
                    "usd": round(breakdown.usd, 6),
                },
            }
            if fn_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": getattr(fc, "id", None) or f"call_{step}_{idx}",
                        "name": fc.name,
                        "arguments": dict(fc.args) if fc.args else {},
                    }
                    for idx, fc in enumerate(fn_calls)
                ]
            transcript.append(assistant_entry)

            if not fn_calls:
                final_reply = reply_text
                break

            response_parts: list[types.Part] = []
            for idx, fc in enumerate(fn_calls):
                call_id = getattr(fc, "id", None) or f"call_{step}_{idx}"
                tool_name = str(fc.name)
                tool_args = dict(fc.args) if fc.args else {}

                if tool_name in memory_tool_names:
                    memory_calls += 1
                    try:
                        tool_result = self.log_tools.execute(tool_name, tool_args)
                    except Exception as exc:
                        tool_result = {"error": f"{type(exc).__name__}: {exc}"}
                elif call_app is not None:
                    app_calls += 1
                    try:
                        tool_result = await call_app(tool_name, tool_args)
                    except Exception as exc:
                        tool_result = {"error": f"{type(exc).__name__}: {exc}"}
                else:
                    tool_result = {"error": f"Unknown tool: {tool_name}"}

                if not isinstance(tool_result, dict):
                    tool_result = {"result": tool_result}

                transcript.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": json.dumps(tool_result, ensure_ascii=False, default=str),
                    }
                )
                part_kwargs: dict[str, Any] = {
                    "name": tool_name,
                    "response": tool_result,
                }
                if getattr(fc, "id", None):
                    part_kwargs["id"] = fc.id
                response_parts.append(types.Part.from_function_response(**part_kwargs))

            contents.append(types.Content(role="user", parts=response_parts))
        else:
            hit_max_steps = True

        duration_ms = (time.monotonic() - started) * 1000.0
        return AgentRunResult(
            model=self.config.model,
            thinking_level=self.thinking_level,
            reply=final_reply,
            duration_ms=duration_ms,
            totals=totals,
            messages=transcript,
            memory_tool_calls=memory_calls,
            app_tool_calls=app_calls,
            steps=steps,
            hit_max_steps=hit_max_steps,
        )
