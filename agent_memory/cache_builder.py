#!/usr/bin/env python3
"""Offline (post-ingest) builder that materializes L1 Index and L0 Hot Cache from an L2 EventLog.

100% domain-agnostic: reads ONLY the immutable `events` table in the EventLog SQLite DB,
builds chronological episode summaries + canonical entity/topic cards (L1) and a compact
pinned standing-rules/preferences/contacts cache (L0), and tracks exact build token usage
and API-equivalent USD cost.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_memory.event_log import EventLog
from agent_memory.pricing import UsageTotals, estimate_cost_usd
from agent_memory.tiered_store import L0Entry, L1Entity, L1Episode, TieredMemoryStore
from benchmarks.dolphinbench_judge import find_agy_binary

CHUNK_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "episode": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "summary": {"type": "string"},
                "topics": {"type": "array", "items": {"type": "string"}},
                "entities": {"type": "array", "items": {"type": "string"}},
                "key_seqs": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["title", "summary", "topics", "entities", "key_seqs"],
        },
        "entity_mentions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [
                            "person",
                            "company",
                            "project",
                            "system",
                            "policy",
                            "preference",
                            "place",
                            "incident",
                            "other",
                        ],
                    },
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "note": {"type": "string"},
                    "date": {"type": "string"},
                    "seqs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["name", "category", "aliases", "note", "date", "seqs"],
            },
        },
        "l0_candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["standing_rule", "preference", "profile", "contact"],
                    },
                    "cache_key": {"type": "string"},
                    "summary": {"type": "string"},
                    "scope": {"type": "string", "enum": ["standing", "one_off"]},
                    "effective_date": {"type": "string"},
                    "seqs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["section", "cache_key", "summary", "scope", "effective_date", "seqs"],
            },
        },
    },
    "required": ["episode", "entity_mentions", "l0_candidates"],
}

ALIAS_MERGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "merges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "canonical_name": {"type": "string"},
                    "variants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["canonical_name", "variants"],
            },
        }
    },
    "required": ["merges"],
}

L0_CONSOLIDATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["standing_rule", "preference", "profile", "contact"],
                    },
                    "cache_key": {"type": "string"},
                    "summary": {"type": "string"},
                    "scope": {"type": "string", "enum": ["standing"]},
                    "effective_date": {"type": "string"},
                    "source_seqs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": [
                    "section",
                    "cache_key",
                    "summary",
                    "scope",
                    "effective_date",
                    "source_seqs",
                ],
            },
        }
    },
    "required": ["entries"],
}


@dataclass
class BuildConfig:
    model: str = "gemini-helium-medium"
    chunk_size: int = 100
    concurrency: int = 6
    timeout_seconds: int = 240


def _call_agy_json(
    prompt: str,
    schema: dict[str, Any],
    *,
    model: str,
    timeout_seconds: int = 240,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Run one structured-JSON `agy -p` call in an isolated temp dir with no tools."""
    agy_bin = find_agy_binary()
    last_err: str | None = None
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="cache-build-agy-") as tmp:
            settings = {
                "trustedWorkspaces": [tmp],
                "allowNonWorkspaceAccess": False,
            }
            cmd = [
                agy_bin,
                "-p",
                prompt,
                "--model",
                model,
                "--output-format",
                "json",
                "--json-schema",
                json.dumps(schema),
                "--disable-slash-commands",
                "--settings",
                json.dumps(settings),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                last_err = f"timeout after {timeout_seconds}s (attempt {attempt + 1})"
                time.sleep(min(20.0, 3.0 * (2**attempt)))
                continue

            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    envelope = json.loads(proc.stdout.strip().splitlines()[-1])
                    parsed = envelope.get("structured_output")
                    if not isinstance(parsed, dict):
                        text = str(envelope.get("response") or "").strip()
                        parsed = json.loads(text)
                    usage = envelope.get("usage") or {}
                    return parsed, {
                        "uncached_in": int(usage.get("input_tokens") or 0),
                        "cached_in": int(usage.get("cache_read_tokens") or 0),
                        "total_out": int(usage.get("output_tokens") or 0),
                        "thinking": int(usage.get("thinking_tokens") or 0),
                    }
                except Exception as exc:
                    last_err = f"parse error: {exc} | stdout={proc.stdout[-400:]}"
            else:
                last_err = f"rc={proc.returncode} | stderr={proc.stderr[-400:]}"
        time.sleep(min(20.0, 3.0 * (2**attempt)))
    raise RuntimeError(f"agy cache-builder call failed after retries: {last_err}")


def _record_usage(totals: UsageTotals, model: str, raw_usage: dict[str, int]) -> None:
    uncached_in = raw_usage.get("uncached_in", 0)
    cached_in = raw_usage.get("cached_in", 0)
    total_in = uncached_in + cached_in
    total_out = raw_usage.get("total_out", 0)
    thinking = raw_usage.get("thinking", 0)
    visible_out = max(0, total_out - thinking)
    base_model = "gemini-helium" if "helium" in model else model
    breakdown = estimate_cost_usd(
        base_model,
        input_tokens=total_in,
        cached_input_tokens=cached_in,
        output_tokens=visible_out,
        thoughts_tokens=thinking,
    )
    totals.add(breakdown)


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _extract_chunk(
    chunk_index: int,
    rows: list[dict[str, Any]],
    work_dir: Path,
    cfg: BuildConfig,
) -> tuple[int, dict[str, Any], dict[str, int]]:
    seq_start = rows[0]["seq"]
    seq_end = rows[-1]["seq"]
    cache_file = work_dir / f"chunk_{chunk_index:03d}_{seq_start}_{seq_end}.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        return chunk_index, saved["data"], saved["usage"]

    formatted_msgs = "\n".join(
        f"[seq={r['seq']} | {r['date']}] {r['content']}" for r in rows
    )
    prompt = (
        "You are building a lossless-pointer L1 index and L0 cache candidates from a chronological "
        "slice of a user's personal & work event log.\n"
        "Do NOT call any tools. Output ONLY valid JSON matching the schema.\n\n"
        "INSTRUCTIONS:\n"
        "1. `episode`: Summarize this time window in 2-4 dense sentences covering all key work threads, "
        "incidents, decisions, and personal updates. List the key topic keywords, canonical entity names, "
        "and the most load-bearing `key_seqs`.\n"
        "2. `entity_mentions`: Extract an entry for EVERY notable person, company, customer, vendor, "
        "project, product, technical system, incident, policy, place, or recurring personal subject "
        "discussed in this chunk. Include concrete facts (numbers, dates, emails, handles, decisions, "
        "open issues, or status changes) in `note`, common `aliases` (e.g. email, nickname, repo, product), "
        "and exact `seqs`.\n"
        "3. `l0_candidates`: Extract ONLY high-value standing rules, recurring personal preferences, "
        "user profile/home/household/pet facts, or key contacts (with email/phone/Slack handle). Examples:\n"
        "   - Communication & formatting rules (e.g. 'bullets only, no preamble, max 3 lines', sign-offs, tone)\n"
        "   - Email / Slack routing & CC rules (e.g. 'always CC X on external emails')\n"
        "   - Standing calendar / offline hold policies (preserve exact override boundaries verbatim!)\n"
        "   - Recurring personal preferences (coffee spot, food/allergies, pet care, home address/lease)\n"
        "   - Contact details (name, role, company, email, phone, Slack handle)\n"
        "   CRITICAL: Set `scope` to `'standing'` ONLY for ongoing, cross-task rules/preferences. "
        "Set `scope` to `'one_off'` for temporary or single-event overrides (e.g. a specific holiday week's hold).\n"
        "4. Preserve exact `seq` integers from the `[seq=N | ...]` headers. Never invent facts or seq numbers.\n\n"
        f"EVENT LOG SLICE (seq {seq_start}..{seq_end}, {rows[0]['date'][:10]} .. {rows[-1]['date'][:10]}):\n"
        f"{formatted_msgs}"
    )

    data, usage = _call_agy_json(
        prompt,
        CHUNK_EXTRACTION_SCHEMA,
        model=cfg.model,
        timeout_seconds=cfg.timeout_seconds,
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"data": data, "usage": usage}, indent=2) + "\n", encoding="utf-8"
    )
    return chunk_index, data, usage


def _canonicalize_entity_names(
    raw_names: list[str],
    work_dir: Path,
    cfg: BuildConfig,
) -> tuple[dict[str, str], dict[str, int]]:
    """Ask the LLM once to group obvious aliases/variants among extracted L1 entity names."""
    cache_file = work_dir / "alias_merges.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        return saved["mapping"], saved["usage"]

    if len(raw_names) < 15:
        return {}, {}

    # Cap list to top 350 most frequent entities to keep prompt compact and fast.
    listed = "\n".join(f"- {n}" for n in raw_names[:350])
    prompt = (
        "You are deduplicating entity/topic names for an L1 memory index.\n"
        "Do NOT call any tools. Output ONLY valid JSON matching the schema.\n\n"
        "Given the list of entity/topic names below, group ONLY clear aliases or spelling variants "
        "that refer to the EXACT same person, company, project, pet, place, or policy "
        "(for example: 'Sarah', 'Sarah Kim', 'Sarah (Atlas)' -> canonical_name='Sarah Kim').\n"
        "Do NOT merge distinct projects, distinct people, or distinct policies.\n"
        "Only include groups with 2 or more variants.\n\n"
        f"ENTITY NAMES:\n{listed}"
    )
    data, usage = _call_agy_json(
        prompt,
        ALIAS_MERGE_SCHEMA,
        model=cfg.model,
        timeout_seconds=cfg.timeout_seconds,
    )
    mapping: dict[str, str] = {}
    for group in data.get("merges") or []:
        canon = str(group.get("canonical_name") or "").strip()
        if not canon:
            continue
        for variant in group.get("variants") or []:
            vnorm = _normalize_key(str(variant))
            if vnorm:
                mapping[vnorm] = canon

    cache_file.write_text(
        json.dumps({"mapping": mapping, "usage": usage}, indent=2) + "\n", encoding="utf-8"
    )
    return mapping, usage


def _consolidate_l0_cache(
    candidates: list[dict[str, Any]],
    *,
    max_seq: int,
    max_date: str,
    work_dir: Path,
    cfg: BuildConfig,
) -> tuple[list[L0Entry], dict[str, int]]:
    """Synthesize a compact, conflict-resolved, verbatim-bounded L0 Hot Cache."""
    cache_file = work_dir / "l0_consolidated.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        entries = [
            L0Entry(
                section=e["section"],
                cache_key=e["cache_key"],
                summary=e["summary"],
                scope=e.get("scope", "standing"),
                effective_date=e.get("effective_date", ""),
                source_seqs=e.get("source_seqs", []),
                verified_through_seq=max_seq,
            )
            for e in saved["entries"]
        ]
        return entries, saved["usage"]

    # Keep only standing candidates (plus profile/contact/preference) sorted chronologically.
    standing_only = [
        c
        for c in candidates
        if c.get("scope") == "standing"
        or c.get("section") in ("contact", "profile", "preference")
    ]
    standing_only.sort(key=lambda c: (min(c.get("seqs") or [0]), c.get("effective_date") or ""))

    lines = []
    for c in standing_only:
        seqs = c.get("seqs") or []
        lines.append(
            f"- [{c.get('section')} | scope={c.get('scope')} | date={c.get('effective_date', '')} | seqs={seqs}] "
            f"{c.get('cache_key')}: {c.get('summary')}"
        )

    prompt = (
        f"You are materializing a compact **L0 Hot Cache** (verified through seq {max_seq}, {max_date[:10]}) "
        "to be pinned in an AI personal assistant's system prompt.\n"
        "Do NOT call any tools. Output ONLY valid JSON matching the schema.\n\n"
        "GOAL: Give the assistant zero-hop access to the user's ACTIVE standing rules, recurring personal "
        "preferences, profile/household/pet details, and key contacts — without bloating the prompt.\n\n"
        "STRICT RULES:\n"
        "1. **Chronological conflict resolution:** Later events supersede earlier ones for the SAME preference, "
        "address, lease, pet care instruction, or policy. State the CURRENT active value clearly (and if helpful, "
        "briefly note what it replaced).\n"
        "2. **Never confuse one-off overrides with standing rules:** Exclude temporary/single-event holds or "
        "one-time exceptions (e.g. a specific holiday week) from `standing_rule` entries. Preserve the EXACT "
        "boundaries and override conditions of standing rules — do NOT invent extra override clauses!\n"
        "3. **Keep EVERY cross-task standing rule** (especially formatting rules like bullets/preamble/length, "
        "email CC rules, calendar hold triage rules, communication/routing rules, privacy/disclosure rules).\n"
        "4. **Keep ALL key recurring preferences & profile facts** (home address/unit/lease decision, household "
        "members, pets & care instructions, regular coffee/food/travel preferences, routines).\n"
        "5. **Keep key contacts** (name, role/org, exact email address, phone number, and/or Slack handle).\n"
        "6. Target **30–65 compact, high-signal entries** total (each summary 1–2 crisp sentences). "
        "Preserve exact `source_seqs` integers from the candidates below.\n\n"
        f"CHRONOLOGICAL L0 CANDIDATES ({len(lines)} items):\n"
        + "\n".join(lines)
    )

    data, usage = _call_agy_json(
        prompt,
        L0_CONSOLIDATION_SCHEMA,
        model=cfg.model,
        timeout_seconds=cfg.timeout_seconds,
    )
    raw_entries = data.get("entries") or []
    cache_file.write_text(
        json.dumps({"entries": raw_entries, "usage": usage}, indent=2) + "\n", encoding="utf-8"
    )
    entries = [
        L0Entry(
            section=e["section"],
            cache_key=e["cache_key"],
            summary=e["summary"],
            scope="standing",
            effective_date=e.get("effective_date", ""),
            source_seqs=[int(s) for s in (e.get("source_seqs") or [])],
            verified_through_seq=max_seq,
        )
        for e in raw_entries
    ]
    return entries, usage


def build_tiered_cache(
    db_path: str | Path,
    *,
    work_dir: str | Path | None = None,
    config: BuildConfig | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build (or verify existing) L1 Index and L0 Hot Cache directly inside `db_path`."""
    cfg = config or BuildConfig()
    db = Path(db_path).resolve()
    event_log = EventLog(db, readonly=False)
    store = TieredMemoryStore(event_log)

    cp = event_log.checkpoint()
    existing_meta = store.get_meta("build_stats")
    if (
        not force_rebuild
        and existing_meta
        and existing_meta.get("l2_sha256") == cp["sha256"]
        and store.has_tiered_cache()
    ):
        return existing_meta

    cache_work = Path(work_dir).resolve() if work_dir else (db.parent / f"{db.stem}_cache_build")
    cache_work.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    totals = UsageTotals()

    # Load all immutable L2 events chronologically.
    with event_log.connect_readonly() as conn:
        all_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT seq, date, session_id, content FROM events ORDER BY seq ASC"
            ).fetchall()
        ]
    if not all_rows:
        raise ValueError(f"EventLog {db} is empty; cannot build L0/L1 cache.")

    max_seq = int(all_rows[-1]["seq"])
    max_date = str(all_rows[-1]["date"])

    # Split into chronological chunks.
    chunks = [
        all_rows[i : i + cfg.chunk_size]
        for i in range(0, len(all_rows), cfg.chunk_size)
    ]
    print(
        f"[cache-build] Stage 1: extracting {len(chunks)} chunks "
        f"({len(all_rows)} events, chunk_size={cfg.chunk_size}, model={cfg.model}, concurrency={cfg.concurrency})",
        flush=True,
    )

    chunk_results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        futures = {
            pool.submit(_extract_chunk, idx, chunk, cache_work / "chunks", cfg): idx
            for idx, chunk in enumerate(chunks)
        }
        done = 0
        for fut in as_completed(futures):
            idx, data, usage = fut.result()
            chunk_results[idx] = data
            _record_usage(totals, cfg.model, usage)
            done += 1
            if done % 10 == 0 or done == len(chunks):
                print(
                    f"  [cache-build] chunks {done}/{len(chunks)} done | "
                    f"build api-equiv=${totals.usd:.3f}",
                    flush=True,
                )

    # Assemble L1 episodes, raw entity mentions, and L0 candidates in chronological order.
    episodes: list[L1Episode] = []
    entity_buckets: dict[str, dict[str, Any]] = {}
    all_l0_candidates: list[dict[str, Any]] = []

    for idx in range(len(chunks)):
        rows = chunks[idx]
        data = chunk_results[idx]
        ep = data.get("episode") or {}
        episodes.append(
            L1Episode(
                seq_start=int(rows[0]["seq"]),
                seq_end=int(rows[-1]["seq"]),
                date_start=str(rows[0]["date"]),
                date_end=str(rows[-1]["date"]),
                title=str(ep.get("title") or f"Events {rows[0]['seq']}..{rows[-1]['seq']}"),
                summary=str(ep.get("summary") or ""),
                topics=[str(t) for t in (ep.get("topics") or [])],
                entities=[str(e) for e in (ep.get("entities") or [])],
                key_seqs=[int(s) for s in (ep.get("key_seqs") or [])],
            )
        )

        for m in data.get("entity_mentions") or []:
            raw_name = str(m.get("name") or "").strip()
            if not raw_name:
                continue
            norm = _normalize_key(raw_name)
            if not norm:
                continue
            bucket = entity_buckets.setdefault(
                norm,
                {
                    "display_name": raw_name,
                    "categories": {},
                    "aliases": set(),
                    "timeline": [],
                    "seqs": set(),
                },
            )
            cat = str(m.get("category") or "other")
            bucket["categories"][cat] = bucket["categories"].get(cat, 0) + 1
            for a in m.get("aliases") or []:
                astr = str(a).strip()
                if astr and _normalize_key(astr) != norm:
                    bucket["aliases"].add(astr)
            m_seqs = [int(s) for s in (m.get("seqs") or [])]
            bucket["seqs"].update(m_seqs)
            bucket["timeline"].append(
                {
                    "date": str(m.get("date") or rows[0]["date"])[:10],
                    "seqs": sorted(set(m_seqs)),
                    "note": str(m.get("note") or "").strip(),
                }
            )

        for cand in data.get("l0_candidates") or []:
            all_l0_candidates.append(cand)

    # Stage 2: Canonicalize entity aliases (1 LLM call).
    sorted_by_freq = sorted(
        entity_buckets.values(),
        key=lambda b: len(b["seqs"]),
        reverse=True,
    )
    freq_names = [b["display_name"] for b in sorted_by_freq]
    print(
        f"[cache-build] Stage 2: canonicalizing {len(freq_names)} raw L1 entities...",
        flush=True,
    )
    alias_map, alias_usage = _canonicalize_entity_names(freq_names, cache_work, cfg)
    if alias_usage:
        _record_usage(totals, cfg.model, alias_usage)

    merged_entities: dict[str, dict[str, Any]] = {}
    for norm, bucket in entity_buckets.items():
        canon_display = alias_map.get(norm, bucket["display_name"])
        canon_norm = _normalize_key(canon_display) or norm
        target = merged_entities.setdefault(
            canon_norm,
            {
                "canonical_name": canon_display,
                "categories": {},
                "aliases": set(),
                "timeline": [],
                "seqs": set(),
            },
        )
        if _normalize_key(bucket["display_name"]) != canon_norm:
            target["aliases"].add(bucket["display_name"])
        target["aliases"].update(bucket["aliases"])
        for cat, cnt in bucket["categories"].items():
            target["categories"][cat] = target["categories"].get(cat, 0) + cnt
        target["timeline"].extend(bucket["timeline"])
        target["seqs"].update(bucket["seqs"])

    l1_entities: list[L1Entity] = []
    for data in merged_entities.values():
        timeline = sorted(
            data["timeline"],
            key=lambda item: (min(item["seqs"]) if item["seqs"] else 0, item["date"]),
        )
        seqs_sorted = sorted(data["seqs"])
        top_cat = max(data["categories"].items(), key=lambda kv: kv[1])[0] if data["categories"] else "other"
        first_date = timeline[0]["date"] if timeline else ""
        last_date = timeline[-1]["date"] if timeline else ""
        latest_seq = seqs_sorted[-1] if seqs_sorted else 0

        # Build concise summary highlighting earliest + latest chronological notes.
        if len(timeline) <= 3:
            summary_str = " | ".join(f"[{t['date']}] {t['note']}" for t in timeline if t["note"])
        else:
            head = f"[{timeline[0]['date']}] {timeline[0]['note']}"
            tail = " | ".join(f"[{t['date']}] {t['note']}" for t in timeline[-2:] if t["note"])
            summary_str = f"{head} ... ({len(timeline)} updates; latest:) {tail}"

        l1_entities.append(
            L1Entity(
                canonical_name=data["canonical_name"],
                category=top_cat,
                aliases=sorted(a for a in data["aliases"] if a != data["canonical_name"]),
                summary=summary_str[:1200],
                timeline=timeline,
                source_seqs=seqs_sorted,
                first_date=first_date,
                last_date=last_date,
                latest_seq=latest_seq,
                verified_through_seq=max_seq,
            )
        )

    # Stage 3: Consolidate L0 Hot Cache (1 LLM call).
    print(
        f"[cache-build] Stage 3: consolidating L0 Hot Cache from {len(all_l0_candidates)} candidates...",
        flush=True,
    )
    l0_entries, l0_usage = _consolidate_l0_cache(
        all_l0_candidates,
        max_seq=max_seq,
        max_date=max_date,
        work_dir=cache_work,
        cfg=cfg,
    )
    if l0_usage:
        _record_usage(totals, cfg.model, l0_usage)

    # Persist derived L0 + L1 views atomically inside the SQLite DB (L2 events untouched!).
    store.clear_derived_views()
    n_ep = store.write_l1_episodes(episodes)
    n_ent = store.write_l1_entities(l1_entities)
    n_l0 = store.write_l0(l0_entries)
    store.optimize_indexes()

    build_seconds = round(time.monotonic() - started, 2)
    stats = {
        "l2_sha256": cp["sha256"],
        "l2_event_count": cp["event_count"],
        "verified_through_seq": max_seq,
        "build_model": cfg.model,
        "chunk_size": cfg.chunk_size,
        "l1_episodes": n_ep,
        "l1_entities": n_ent,
        "l0_entries": n_l0,
        "build_seconds": build_seconds,
        "build_tokens": totals.to_dict(),
        "build_api_equiv_usd": round(totals.usd, 6),
    }
    store.set_meta("build_stats", stats)
    print(
        f"[cache-build] DONE in {build_seconds:.1f}s | L0={n_l0} entries | "
        f"L1={n_ent} entities, {n_ep} episodes | build api-equiv=${totals.usd:.4f}",
        flush=True,
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Path to EventLog SQLite DB.")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--model", default="gemini-helium-medium")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    stats = build_tiered_cache(
        args.db,
        work_dir=args.work_dir,
        config=BuildConfig(
            model=args.model,
            chunk_size=args.chunk_size,
            concurrency=args.concurrency,
        ),
        force_rebuild=args.force,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
