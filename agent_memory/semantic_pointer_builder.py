#!/usr/bin/env python3
"""Hybrid Cache Builder: Option A Verbatim L0 (~$0.16) + Lightweight Semantic L1 Pointers (~$1-$1.50).

Combines the exact strengths of Sweep 2 (semantic 1-hop L1 recall -> 6-8 mem calls, ~40s median)
and Sweep 3 / Option A (lean verbatim L0 + deterministic contacts -> 97.0% accuracy, zero
paraphrasing regressions):
  1. L0 Hot Cache:
     - Reuses Option A's 1-call verbatim global standing rules (~15 rules) + deterministic
       contact frequency table (exact mention counts, never hallucinating 'legacy').
  2. L1 High-Scent Semantic Pointer Index:
     - Deterministic contact & technical-ID cards ($0, complete exact seq pointers).
     - Lightweight semantic topic/thread pointer extraction via `gemini-helium-low` over
       200-event chunks (~17 calls): emits ONLY compact `{topic, category, keywords, seqs}`
       pointers and 1-line episode titles — ZERO prose summaries!
     - 1 lightweight `gemini-helium-low` topic-title alias merge pass + deterministic seq merge.
     - Every L1 card explicitly points to exact L2 `source_seqs` so the agent calls
       `log_read(seqs=[...])` to read lossless verbatim messages in 1 hop.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_memory.cache_builder import ALIAS_MERGE_SCHEMA, _call_agy_json, _normalize_key, _record_usage
from agent_memory.event_log import EventLog
from agent_memory.pointer_cache_builder import (
    PointerBuildConfig,
    _build_deterministic_l1,
    _clean_excerpt,
    _extract_verbatim_l0,
    select_standing_rule_candidates,
)
from agent_memory.pricing import UsageTotals
from agent_memory.tiered_store import L1Entity, L1Episode, TieredMemoryStore

SEMANTIC_POINTER_CHUNK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "episode_title": {"type": "string"},
        "episode_keywords": {"type": "array", "items": {"type": "string"}},
        "episode_key_seqs": {"type": "array", "items": {"type": "integer"}},
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": [
                            "person",
                            "company",
                            "project",
                            "policy",
                            "preference",
                            "incident",
                            "household",
                            "other",
                        ],
                    },
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "seqs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["topic", "category", "keywords", "seqs"],
            },
        },
    },
    "required": ["episode_title", "episode_keywords", "episode_key_seqs", "topics"],
}


@dataclass
class SemanticPointerBuildConfig:
    l1_model: str = "gemini-helium-low"
    l0_model: str = "gemini-helium-medium"
    chunk_size: int = 200
    concurrency: int = 6
    max_l0_candidates: int = 220
    timeout_seconds: int = 240


def _extract_semantic_pointers_chunk(
    chunk_idx: int,
    rows: list[dict[str, Any]],
    work_dir: Path,
    cfg: SemanticPointerBuildConfig,
) -> tuple[int, dict[str, Any], dict[str, int]]:
    seq_start = int(rows[0]["seq"])
    seq_end = int(rows[-1]["seq"])
    cache_file = work_dir / f"sp_chunk_{chunk_idx:03d}_{seq_start}_{seq_end}.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        return chunk_idx, saved["data"], saved["usage"]

    formatted = "\n".join(
        f"[seq={r['seq']} | {str(r['date'])[:10]}] {_clean_excerpt(str(r['content']), 500)}"
        for r in rows
    )
    prompt = (
        "You are building a **compact, pointer-only L1 semantic index** over a chronological slice "
        "of a user's event log.\n"
        "Do NOT call any tools. Output ONLY compact valid JSON matching the schema.\n\n"
        "RULES (KEEP OUTPUT SHORT AND HIGH-SCENT — NO PROSE SUMMARIES!):\n"
        "1. `episode_title`: One concise title naming the 4-6 biggest threads/events in this time window.\n"
        "2. `episode_keywords`: 10-16 distinctive topic/concept keywords from this window.\n"
        "3. `episode_key_seqs`: The 10-15 most load-bearing `seq` integers.\n"
        "4. `topics`: Extract a compact pointer entry for EVERY distinct recurring thread, project, "
        "customer, vendor, incident, policy, hiring search, household/pet care rule, or decision in this slice.\n"
        "   - `topic`: Clear canonical topic/thread name (2-6 words, e.g. 'Head of Customer Growth hiring', "
        "'Cohort reporting cadence', 'Pinecone header signature', 'Kibo walk & treat rules').\n"
        "   - `keywords`: 4-8 high-scent synonyms, related concepts, people, products, or identifiers "
        "a future query might use to find this thread.\n"
        "   - `seqs`: Exact `seq` integers from `[seq=N | ...]` that discuss this topic.\n"
        "   - DO NOT write sentences or summaries — pointers and keywords ONLY!\n\n"
        f"SLICE (seq {seq_start}..{seq_end}, {str(rows[0]['date'])[:10]} .. {str(rows[-1]['date'])[:10]}):\n"
        f"{formatted}"
    )

    data, usage = _call_agy_json(
        prompt,
        SEMANTIC_POINTER_CHUNK_SCHEMA,
        model=cfg.l1_model,
        timeout_seconds=cfg.timeout_seconds,
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"data": data, "usage": usage}, indent=2) + "\n", encoding="utf-8"
    )
    return chunk_idx, data, usage


def _merge_semantic_topic_names(
    topic_names: list[str],
    work_dir: Path,
    cfg: SemanticPointerBuildConfig,
) -> tuple[dict[str, str], dict[str, int]]:
    cache_file = work_dir / "sp_alias_merges.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        return saved["mapping"], saved["usage"]

    if len(topic_names) < 15:
        return {}, {}

    listed = "\n".join(f"- {t}" for t in topic_names[:400])
    prompt = (
        "You are merging duplicate or synonymous topic labels for a pointer-only L1 memory index.\n"
        "Do NOT call any tools. Output ONLY valid JSON matching the schema.\n\n"
        "Group topic labels below ONLY when they refer to the EXACT same ongoing thread, person, "
        "company, pet, household item, or policy across different time windows "
        "(e.g., 'Kibo walking instructions', 'Kibo hot-day walk rules', 'Kibo care & ramp' -> 'Kibo care & walking rules').\n"
        "Do NOT merge unrelated topics. Only include groups with >= 2 variants.\n\n"
        f"TOPIC LABELS:\n{listed}"
    )
    data, usage = _call_agy_json(
        prompt,
        ALIAS_MERGE_SCHEMA,
        model=cfg.l1_model,
        timeout_seconds=cfg.timeout_seconds,
    )
    mapping: dict[str, str] = {}
    for g in data.get("merges") or []:
        canon = str(g.get("canonical_name") or "").strip()
        if not canon:
            continue
        for v in g.get("variants") or []:
            vn = _normalize_key(str(v))
            if vn:
                mapping[vn] = canon

    cache_file.write_text(
        json.dumps({"mapping": mapping, "usage": usage}, indent=2) + "\n", encoding="utf-8"
    )
    return mapping, usage


def merge_semantic_pointer_chunks(
    *,
    chunks: list[list[dict[str, Any]]],
    chunk_results: dict[int, dict[str, Any]],
    seq_to_row: dict[int, dict[str, Any]],
    alias_map: dict[str, str],
    max_seq: int,
) -> tuple[list[L1Entity], list[L1Episode]]:
    """Deterministically combine chunk pointer outputs into lossless L1 entities and episodes."""
    episodes: list[L1Episode] = []
    buckets: dict[str, dict[str, Any]] = {}

    for idx, rows in enumerate(chunks):
        data = chunk_results[idx]
        valid_seqs = {int(r["seq"]) for r in rows}
        ep_key_seqs = sorted(s for s in (int(x) for x in (data.get("episode_key_seqs") or [])) if s in valid_seqs)
        if not ep_key_seqs:
            ep_key_seqs = [int(rows[0]["seq"]), int(rows[-1]["seq"])]

        ep_topics = [str(t.get("topic") or "").strip() for t in (data.get("topics") or []) if t.get("topic")]
        episodes.append(
            L1Episode(
                seq_start=int(rows[0]["seq"]),
                seq_end=int(rows[-1]["seq"]),
                date_start=str(rows[0]["date"]),
                date_end=str(rows[-1]["date"]),
                title=str(data.get("episode_title") or f"Events {rows[0]['seq']}..{rows[-1]['seq']}"),
                summary=(
                    f"Threads: {', '.join(ep_topics[:10])}. "
                    f"Call log_read(seqs=...) for verbatim messages."
                ),
                topics=[str(k) for k in (data.get("episode_keywords") or [])],
                entities=ep_topics[:15],
                key_seqs=ep_key_seqs,
            )
        )

        for item in data.get("topics") or []:
            raw_topic = str(item.get("topic") or "").strip()
            if not raw_topic:
                continue
            raw_norm = _normalize_key(raw_topic)
            if not raw_norm:
                continue
            canon = alias_map.get(raw_norm, raw_topic)
            canon_norm = _normalize_key(canon) or raw_norm
            b = buckets.setdefault(
                canon_norm,
                {
                    "canonical_name": canon,
                    "categories": Counter(),
                    "keywords": set(),
                    "variants": set(),
                    "seqs": set(),
                },
            )
            b["categories"][str(item.get("category") or "other")] += 1
            if raw_topic.lower() != canon.lower():
                b["variants"].add(raw_topic)
            for kw in item.get("keywords") or []:
                kws = str(kw).strip()
                if kws:
                    b["keywords"].add(kws)
            for s in item.get("seqs") or []:
                try:
                    si = int(s)
                except (TypeError, ValueError):
                    continue
                if si in seq_to_row:
                    b["seqs"].add(si)

    entities: list[L1Entity] = []
    for b in buckets.values():
        seqs_sorted = sorted(b["seqs"])
        if not seqs_sorted:
            continue
        dates = [str(seq_to_row[s]["date"])[:10] for s in seqs_sorted]
        first_d, last_d = dates[0], dates[-1]
        top_cat = b["categories"].most_common(1)[0][0] if b["categories"] else "other"

        # Compact pointer-only timeline: first 2 + latest 8 seqs with ultra-short raw header scent
        if len(seqs_sorted) <= 10:
            picked = seqs_sorted
        else:
            picked = seqs_sorted[:2] + seqs_sorted[-8:]
        timeline = [
            {
                "date": str(seq_to_row[s]["date"])[:10],
                "seqs": [s],
                "note": _clean_excerpt(str(seq_to_row[s]["content"]), 95),
            }
            for s in picked
        ]
        aliases = sorted((b["variants"] | b["keywords"]) - {b["canonical_name"]})[:24]
        summary = (
            f"Pointer card ({len(seqs_sorted)} linked events, {first_d}..{last_d}; latest seq={seqs_sorted[-1]}). "
            f"Keywords: {', '.join(aliases[:10])}. Use log_read(seqs=...) for full verbatim text."
        )
        entities.append(
            L1Entity(
                canonical_name=b["canonical_name"],
                category=top_cat,
                aliases=aliases,
                summary=summary[:700],
                timeline=timeline,
                source_seqs=seqs_sorted,
                first_date=first_d,
                last_date=last_d,
                latest_seq=seqs_sorted[-1],
                verified_through_seq=max_seq,
            )
        )

    return entities, episodes


def build_semantic_pointer_cache(
    db_path: str | Path,
    *,
    work_dir: str | Path | None = None,
    config: SemanticPointerBuildConfig | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build Hybrid Option A Verbatim L0 + Lightweight Semantic L1 Pointer Index inside `db_path`."""
    cfg = config or SemanticPointerBuildConfig()
    db = Path(db_path).resolve()
    event_log = EventLog(db, readonly=False)
    store = TieredMemoryStore(event_log)

    cp = event_log.checkpoint()
    existing_meta = store.get_meta("build_stats")
    if (
        not force_rebuild
        and existing_meta
        and existing_meta.get("builder") == "semantic_pointer_l0_l1"
        and existing_meta.get("l2_sha256") == cp["sha256"]
        and store.has_tiered_cache()
    ):
        return existing_meta

    cache_work = (
        Path(work_dir).resolve() if work_dir else (db.parent / f"{db.stem}_semantic_pointer_build")
    )
    cache_work.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    totals = UsageTotals()

    with event_log.connect_readonly() as conn:
        all_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT seq, date, session_id, content FROM events ORDER BY seq ASC"
            ).fetchall()
        ]
    if not all_rows:
        raise ValueError(f"EventLog {db} is empty.")

    seq_to_row = {int(r["seq"]): r for r in all_rows}
    max_seq = int(all_rows[-1]["seq"])
    max_date = str(all_rows[-1]["date"])

    # 1. Deterministic contacts & technical IDs ($0, <300ms)
    det_entities, _, l0_contacts = _build_deterministic_l1(
        all_rows, max_seq=max_seq, cfg=PointerBuildConfig(max_l1_entities=120)
    )
    det_contacts_and_ids = [e for e in det_entities if e.category in ("contact", "identifier")]

    # 2. Lightweight semantic pointer extraction over 200-event chunks (gemini-helium-low)
    chunks = [all_rows[i : i + cfg.chunk_size] for i in range(0, len(all_rows), cfg.chunk_size)]
    print(
        f"[sp-build] Stage 1: semantic pointers for {len(chunks)} chunks "
        f"({len(all_rows)} events, chunk_size={cfg.chunk_size}, model={cfg.l1_model}, concurrency={cfg.concurrency})",
        flush=True,
    )
    chunk_results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        futures = {
            pool.submit(_extract_semantic_pointers_chunk, idx, chunk, cache_work / "chunks", cfg): idx
            for idx, chunk in enumerate(chunks)
        }
        done = 0
        for fut in as_completed(futures):
            idx, data, usage = fut.result()
            chunk_results[idx] = data
            _record_usage(totals, cfg.l1_model, usage)
            done += 1
            if done % 5 == 0 or done == len(chunks):
                print(
                    f"  [sp-build] chunks {done}/{len(chunks)} done | api-equiv=${totals.usd:.3f}",
                    flush=True,
                )

    # 3. Lightweight alias merge on extracted semantic topic titles (1 call, gemini-helium-low)
    topic_freq: Counter[str] = Counter()
    for idx in range(len(chunks)):
        for item in chunk_results[idx].get("topics") or []:
            t = str(item.get("topic") or "").strip()
            if t:
                topic_freq[t] += max(1, len(item.get("seqs") or []))
    unique_topics = [t for t, _ in topic_freq.most_common(400)]
    print(f"[sp-build] Stage 2: merging aliases across {len(unique_topics)} semantic topic labels...", flush=True)
    alias_map, alias_usage = _merge_semantic_topic_names(unique_topics, cache_work, cfg)
    if alias_usage:
        _record_usage(totals, cfg.l1_model, alias_usage)

    sem_entities, sem_episodes = merge_semantic_pointer_chunks(
        chunks=chunks,
        chunk_results=chunk_results,
        seq_to_row=seq_to_row,
        alias_map=alias_map,
        max_seq=max_seq,
    )

    # Combine semantic topic cards + deterministic contacts/identifiers (avoid name collisions)
    seen_names = {e.canonical_name.lower() for e in sem_entities}
    combined_l1 = list(sem_entities)
    for det in det_contacts_and_ids:
        if det.canonical_name.lower() not in seen_names:
            seen_names.add(det.canonical_name.lower())
            combined_l1.append(det)

    # 4. Option A verbatim L0 standing rules (1 call, gemini-helium-medium) + deterministic contact table
    candidates = select_standing_rule_candidates(all_rows, max_candidates=cfg.max_l0_candidates)
    print(
        f"[sp-build] Stage 3: extracting lean verbatim L0 from {len(candidates)} candidates ({cfg.l0_model})...",
        flush=True,
    )
    l0_rules, l0_usage = _extract_verbatim_l0(
        candidates,
        max_seq=max_seq,
        max_date=max_date,
        work_dir=cache_work,
        cfg=PointerBuildConfig(l0_model=cfg.l0_model, timeout_seconds=cfg.timeout_seconds),
    )
    if l0_usage:
        _record_usage(totals, cfg.l0_model, l0_usage)

    all_l0 = [*l0_rules, *l0_contacts]

    store.clear_derived_views()
    n_ep = store.write_l1_episodes(sem_episodes)
    n_ent = store.write_l1_entities(combined_l1)
    n_l0 = store.write_l0(all_l0)
    store.optimize_indexes()

    build_seconds = round(time.monotonic() - started, 2)
    stats = {
        "builder": "semantic_pointer_l0_l1",
        "l2_sha256": cp["sha256"],
        "l2_event_count": cp["event_count"],
        "verified_through_seq": max_seq,
        "l1_model": cfg.l1_model,
        "l0_model": cfg.l0_model,
        "chunk_size": cfg.chunk_size,
        "l1_episodes": n_ep,
        "l1_entities": n_ent,
        "l1_semantic_topics": len(sem_entities),
        "l1_det_contacts_ids": len(combined_l1) - len(sem_entities),
        "l0_entries": n_l0,
        "build_seconds": build_seconds,
        "build_tokens": totals.to_dict(),
        "build_api_equiv_usd": round(totals.usd, 6),
    }
    store.set_meta("build_stats", stats)
    print(
        f"[sp-build] DONE in {build_seconds:.1f}s | L0={n_l0} entries | "
        f"L1={len(sem_entities)} semantic topics + {len(combined_l1) - len(sem_entities)} det contacts/IDs, "
        f"{n_ep} episodes | build api-equiv=${totals.usd:.4f}",
        flush=True,
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--l1-model", default="gemini-helium-low")
    parser.add_argument("--l0-model", default="gemini-helium-medium")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    stats = build_semantic_pointer_cache(
        args.db,
        work_dir=args.work_dir,
        config=SemanticPointerBuildConfig(
            l1_model=args.l1_model,
            l0_model=args.l0_model,
            chunk_size=args.chunk_size,
            concurrency=args.concurrency,
        ),
        force_rebuild=args.force,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
