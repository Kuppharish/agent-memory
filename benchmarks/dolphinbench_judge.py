"""Configurable LLM judge integration for DolphinBench's official mechanical grader.

Supports:
  - "agy":    uses Antigravity CLI (`agy -p --model gemini-helium-medium --json-schema ...`)
              covered by the local Antigravity subscription (no API key needed).
  - "gemini": uses `google-genai` (e.g., `gemini-helium` with medium thinking) via GEMINI_API_KEY.
  - "openai": uses OpenAI chat completions (e.g., `gpt-5.6-sol` medium).
  - "azure":  uses DolphinBench's native Azure OpenAI deployment path.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

RETRYABLE_HTTP_CODES = {408, 409, 429, 500, 502, 503, 504}


def find_agy_binary() -> str:
    """Locate the Antigravity CLI (`agy`) binary."""
    found = shutil.which("agy")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "agy"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError(
        "Antigravity CLI (`agy`) not found on PATH or at ~/.local/bin/agy. "
        "Install it with: curl -fsSL https://antigravity.google/cli/install.sh | bash"
    )


def _detect_judge_schema(system_prompt: str) -> dict[str, Any]:
    """Return the strict JSON schema matching the DolphinBench judge prompt shape."""
    if '"results"' in system_prompt and "check_id" in system_prompt:
        return {
            "type": "object",
            "properties": {
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "check_id": {"type": "string"},
                            "passed": {"type": "boolean"},
                            "reason": {"type": "string"},
                        },
                        "required": ["check_id", "passed", "reason"],
                    },
                }
            },
            "required": ["results"],
        }
    return {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["passed", "reason"],
    }


def configure_dolphinbench_judge(
    *,
    backend: str = "agy",
    model: str | None = None,
    thinking_level: str = "MEDIUM",
) -> dict[str, Any]:
    """Patch DolphinBench's `graders.llm_judge` to use the chosen judge backend.

    Returns a JSON-serializable descriptor of the active judge configuration.
    """
    from graders import llm_judge

    backend_norm = backend.strip().lower()

    if backend_norm == "agy":
        agy_bin = find_agy_binary()
        level_lower = thinking_level.strip().lower()
        chosen_model = model or f"gemini-helium-{level_lower}"

        llm_judge.BACKEND = "openai"
        llm_judge.OPENAI_DEFAULT_MODEL = chosen_model

        def _call_agy_judge(
            system_prompt: str,
            user_prompt: str,
            config: dict,
            timeout: int = 180,
        ) -> dict:
            schema = _detect_judge_schema(system_prompt)
            combined_prompt = (
                f"{system_prompt.strip()}\n\n"
                f"Do not call any tools. Output ONLY the required JSON object.\n\n"
                f"{user_prompt.strip()}"
            )
            last_err: str | None = None
            for attempt in range(4):
                with tempfile.TemporaryDirectory(prefix="dolphin-agy-judge-") as tmp:
                    settings = {
                        "trustedWorkspaces": [tmp],
                        "allowNonWorkspaceAccess": False,
                    }
                    cmd = [
                        agy_bin,
                        "-p",
                        combined_prompt,
                        "--model",
                        chosen_model,
                        "--output-format",
                        "json",
                        "--json-schema",
                        json.dumps(schema),
                        "--disable-slash-commands",
                        "--settings",
                        json.dumps(settings),
                    ]
                    proc = subprocess.run(
                        cmd,
                        cwd=tmp,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        try:
                            envelope = json.loads(proc.stdout.strip().splitlines()[-1])
                            if isinstance(envelope.get("structured_output"), dict):
                                return envelope["structured_output"]
                            resp_text = str(envelope.get("response") or "").strip()
                            if resp_text:
                                return llm_judge._extract_json(resp_text)
                        except Exception as exc:
                            last_err = f"parse error: {exc} | stdout={proc.stdout[-400:]}"
                    else:
                        last_err = f"rc={proc.returncode} stderr={proc.stderr[-400:]}"
                time.sleep(min(15.0, 2.0 * (2**attempt)))
            raise RuntimeError(f"agy judge failed after retries: {last_err}")

        llm_judge._call_openai = _call_agy_judge
        return {
            "backend": "agy",
            "model": chosen_model,
            "thinking_level": level_lower,
        }

    if backend_norm == "azure":
        llm_judge.BACKEND = "azure"
        if model:
            llm_judge.AZURE_DEPLOYMENT = model
        return {
            "backend": "azure",
            "model": llm_judge.AZURE_DEPLOYMENT,
            "reasoning_effort": llm_judge.JUDGE_REASONING_EFFORT,
        }

    if backend_norm == "openai":
        chosen_model = model or os.environ.get("DOLPHINBENCH_JUDGE_MODEL", "gpt-5.6-sol")
        endpoint = os.environ.get(
            "DOLPHINBENCH_JUDGE_ENDPOINT",
            "https://api.openai.com/v1/chat/completions",
        )
        key_env = os.environ.get("DOLPHINBENCH_JUDGE_KEY_ENV", "OPENAI_API_KEY")
        llm_judge.BACKEND = "openai"
        llm_judge.OPENAI_DEFAULT_MODEL = chosen_model
        llm_judge.OPENAI_DEFAULT_ENDPOINT = endpoint
        llm_judge.OPENAI_API_KEY_ENV = key_env

        def _call_openai_reasoning(
            system_prompt: str,
            user_prompt: str,
            config: dict,
            timeout: int = 120,
        ) -> dict:
            mdl = config.get("judge_model", chosen_model)
            ep = config.get("judge_endpoint", endpoint)
            api_key = os.environ.get(config.get("judge_key_env", key_env), "")
            if not api_key:
                raise RuntimeError(f"Missing judge API key env var: {key_env}")
            is_reasoning = any(k in mdl for k in ("gpt-5", "gpt-6", "o1", "o3", "o4"))
            body: dict[str, Any] = {
                "model": mdl,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
            }
            if is_reasoning:
                body["max_completion_tokens"] = llm_judge.DEFAULT_MAX_TOKENS
                body["reasoning_effort"] = thinking_level.lower()
            else:
                body["temperature"] = 0.0
                body["max_tokens"] = llm_judge.DEFAULT_MAX_TOKENS

            req = urllib.request.Request(
                ep,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            started = time.monotonic()
            raw = llm_judge._urlopen_json(req, timeout, model=mdl)
            from graders.judge_recording import record_response

            record_response(
                {k: v for k, v in body.items() if k != "messages"},
                body["messages"],
                raw,
                (time.monotonic() - started) * 1000,
            )
            return llm_judge._extract_json(raw["choices"][0]["message"]["content"])

        llm_judge._call_openai = _call_openai_reasoning
        return {
            "backend": "openai",
            "model": chosen_model,
            "endpoint": endpoint,
            "reasoning_effort": thinking_level.lower(),
        }

    if backend_norm == "gemini":
        chosen_model = model or "gemini-helium"
        level_upper = thinking_level.strip().upper()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) for Gemini judge.")
        client = genai.Client(api_key=api_key)

        llm_judge.BACKEND = "openai"
        llm_judge.OPENAI_DEFAULT_MODEL = chosen_model

        def _call_gemini_judge(
            system_prompt: str,
            user_prompt: str,
            config: dict,
            timeout: int = 120,
        ) -> dict:
            mdl = config.get("judge_model", chosen_model)
            gen_cfg = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                max_output_tokens=8_192,
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_level=level_upper),
            )
            last_exc: Exception | None = None
            for attempt in range(5):
                try:
                    resp = client.models.generate_content(
                        model=mdl,
                        contents=user_prompt,
                        config=gen_cfg,
                    )
                    text = (resp.text or "").strip()
                    if not text:
                        raise RuntimeError("Gemini judge returned empty text")
                    return llm_judge._extract_json(text)
                except genai_errors.APIError as exc:
                    if getattr(exc, "code", None) not in RETRYABLE_HTTP_CODES or attempt >= 4:
                        raise
                    last_exc = exc
                except (TimeoutError, ConnectionError, OSError) as exc:
                    if attempt >= 4:
                        raise
                    last_exc = exc
                time.sleep(min(20.0, 2.0 * (2**attempt)))
            raise RuntimeError(f"Gemini judge retries exhausted: {last_exc!r}")

        llm_judge._call_openai = _call_gemini_judge
        return {
            "backend": "gemini",
            "model": chosen_model,
            "thinking_level": level_upper,
        }

    raise ValueError(f"Unsupported judge backend: {backend!r} (choose agy, gemini, openai, or azure)")
