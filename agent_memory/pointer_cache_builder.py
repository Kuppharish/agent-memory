#!/usr/bin/env python3
"""Option A Cache Builder: Deterministic L1 Pointer Index ($0) + Verbatim Pointer-First L0 (~$0.30).

Key differences from v1 (`cache_builder.py`):
  1. L1 is built 100% deterministically in Python ($0, <1s):
     - Exact contact registry (emails, phones, @handles, #channels) with exact mention counts
       and date spans — never hallucinating or demoting high-frequency addresses.
     - Exact proper-noun / identifier / entity -> `source_seqs` inverted index with verbatim
       chronological excerpts (lossless pointers, never lossy paraphrases).
     - Monthly chronological episode summaries with distinctive TF-IDF keywords & top entities.
  2. L0 uses a single filtered LLM call (~$0.25-$0.40) over standing-rule candidate messages
     to pin ONLY unprompted global standing rules using VERBATIM quotes + `source_seqs`,
     plus a deterministic top-contacts table with exact frequency counts.
     Topic-specific multi-clause rules stay in L1/L2 so the agent reads verbatim L2 messages.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_memory.cache_builder import _call_agy_json, _record_usage
from agent_memory.event_log import EventLog
from agent_memory.pricing import UsageTotals
from agent_memory.tiered_store import L0Entry, L1Entity, L1Episode, TieredMemoryStore

VERBATIM_L0_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["standing_rule", "preference", "profile"],
                    },
                    "cache_key": {"type": "string"},
                    "verbatim_rule": {"type": "string"},
                    "scope": {"type": "string", "enum": ["standing"]},
                    "effective_date": {"type": "string"},
                    "source_seqs": {"type": "array", "items": {"type": "integer"}},
                },
                "required": [
                    "section",
                    "cache_key",
                    "verbatim_rule",
                    "scope",
                    "effective_date",
                    "source_seqs",
                ],
            },
        }
    },
    "required": ["entries"],
}

# Domain-agnostic regex patterns for deterministic L1 extraction.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}|\+\d{10,15}")
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9._%+-])(?:@[a-z][a-z0-9_-]{1,24}|#[a-z][a-z0-9_-]{1,30})\b")
_TECH_ID_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:-[A-Z][a-z0-9]+){1,4}|[a-z][a-z0-9]+-[a-z0-9]+(?:-[a-z0-9]+)?|API\s+v\d+|Unit\s+\d+[A-Z]?)\b"
)
_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z0-9]{2,}){0,2})\b"
)
_WORD_RE = re.compile(r"[a-z][a-z0-9_-]{2,}")

# Common English sentence starters / calendar / generic header words excluded as standalone proper nouns.
_STOP_PROPER = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where", "What", "Which",
    "While", "With", "From", "Subject", "Date", "Sent", "Note", "Notes", "Update", "Updates",
    "Just", "Still", "Also", "Then", "After", "Before", "About", "Please", "Thanks", "Thank",
    "Hello", "Hey", "Good", "Morning", "Evening", "Afternoon", "Today", "Tomorrow", "Yesterday",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep",
    "Sept", "Oct", "Nov", "Dec", "Pacific", "Eastern", "Central", "Mountain",
    "Email", "Slack", "Discord", "Calendar", "Draft", "Status", "Summary", "Action", "Items",
    "Follow", "Quick", "Short", "Long", "Next", "Last", "First", "Second", "Third",
    "Keep", "Send", "Make", "Take", "Give", "Leave", "Check", "Move", "Skip", "Stop", "Start",
    "Sure", "Okay", "Yeah", "Yes", "Not", "None", "All", "One", "Two", "Three", "Four", "Five",
    "Need", "Want", "Going", "Looks", "Sounds", "Feels", "Seems", "Should", "Would", "Could",
    "Will", "Can", "May", "Might", "Must", "Have", "Has", "Had", "Was", "Were", "Are", "Been",
    "Being", "Doing", "Done", "Got", "Getting", "Let", "Lets", "Put", "Putting", "See", "Saw",
    "Ask", "Asked", "Tell", "Told", "Say", "Said", "Use", "Using", "Used", "Try", "Trying",
    "Work", "Working", "Week", "Month", "Year", "Time", "Day", "Night", "Home", "Team",
    "Really", "Actually", "Basically", "Probably", "Maybe", "Still", "Already", "Never", "Always",
    "Because", "Since", "Until", "Unless", "Although", "Though", "However", "Instead", "Otherwise",
    "Meanwhile", "Anyway", "Overall", "Mostly", "Part", "Point", "Thing", "Stuff", "Issue",
    "Question", "Answer", "Review", "Meeting", "Call", "Chat", "Thread", "Message", "Reply",
    "Forward", "Forwarded", "Original", "Copy", "Link", "File", "Doc", "Docs", "Page", "Slide",
    "Plan", "Scope", "Owner", "Lane", "Group", "List", "Item", "Line", "Lines", "Read", "Write",
    "Open", "Closed", "Current", "Recent", "Earlier", "Later", "New", "Old", "Same", "Other",
    "Both", "Each", "Every", "Some", "Any", "More", "Most", "Less", "Only", "Even", "Back",
    "Down", "Over", "Under", "Into", "Onto", "From", "Near", "Next", "Past", "Full", "Half",
    "Internal", "External", "Customer", "Customers", "Client", "Vendor", "Partner", "Board",
    "Investor", "Investors", "Founder", "Manager", "Managers", "Support", "Product", "Engineering",
    "Sales", "Legal", "Finance", "Marketing", "Security", "Privacy", "Billing", "Pricing",
    "Growth", "Enterprise", "Quarterly", "Weekly", "Monthly", "Daily", "Annual", "Routine",
}

_STOP_WORDS = {
    "the", "and", "for", "that", "with", "this", "from", "have", "are", "was", "were", "not",
    "but", "you", "your", "our", "they", "their", "them", "she", "her", "his", "him", "its",
    "about", "just", "like", "what", "when", "where", "which", "will", "would", "could", "should",
    "can", "out", "into", "over", "after", "before", "still", "also", "more", "some", "any",
    "all", "one", "two", "get", "got", "been", "being", "than", "then", "there", "here", "only",
    "very", "much", "back", "down", "now", "well", "way", "even", "new", "want", "need", "know",
    "think", "make", "take", "keep", "going", "don", "didn", "doesn", "isn", "aren", "won",
    "really", "actually", "today", "tomorrow", "yesterday", "week", "day", "time", "good",
    "thanks", "thank", "please", "let", "see", "look", "looks", "sent", "subject", "date",
    "pdt", "pst", "est", "edt", "utc", "http", "https", "com", "org", "net", "example",
}

# General, domain-agnostic standing-rule signals for L0 pre-filtering.
_STRONG_RULE_PATTERNS = [
    re.compile(r"\b(?:going forward|from now on|in the future|future drafts?|by default|default to)\b", re.I),
    re.compile(r"\b(?:standing rule|standing policy|standing preference|rule of thumb)\b", re.I),
    re.compile(r"\b(?:always|never)\s+(?:cc|use|include|omit|avoid|keep|put|route|send|book|schedule|ask|start|end)\b", re.I),
    re.compile(r"\b(?:just cc|cc\s+[A-Z][a-z]+|outside email|external email|sign[- ]?off|signature)\b", re.I),
    re.compile(r"\b(?:bullets? only|no preamble|no outro|no emoji|cap each bullet|lines? max|words? max)\b", re.I),
    re.compile(r"\b(?:protected\s+(?:household|block|time|window|hold)|offline\s+(?:household|block|time)|route around|override only|unless there'?s a real)\b", re.I),
    re.compile(r"\b(?:primary platform|instead of slack|replacing slack|switching to discord|moved to discord)\b", re.I),
    re.compile(r"\b(?:buffer before|deep focus|no vendor calls|free of vendor|keep fridays?|avoid scheduling before)\b", re.I),
    re.compile(r"\b(?:status updates? book|design reviews? book|retros? book|all[- ]hands|friday wrap)\b", re.I),
    re.compile(r"\b(?:if i'?m out early|my usual|usual spot|moved into|signed the lease|renew(?:ing|ed)? the lease|moving out)\b", re.I),
]

_MEDIUM_RULE_PATTERNS = [
    re.compile(r"\b(?:prefer|preference|always|never|policy|rule|cadence|format|template)\b", re.I),
    re.compile(r"\b(?:calendar|meeting|schedule|hold|invite|email|draft|wrap|tone)\b", re.I),
]


@dataclass
class PointerBuildConfig:
    l0_model: str = "gemini-helium-medium"
    max_l0_candidates: int = 220
    timeout_seconds: int = 240
    min_entity_mentions: int = 2
    max_l1_entities: int = 450


def _clean_excerpt(text: str, max_chars: int = 180) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rstrip() + "…"


def _extract_contact_name_near(text: str, email: str) -> str | None:
    """Detect `First Last <email>` patterns right before an email address."""
    pat = re.compile(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\s*<" + re.escape(email) + r">",
    )
    m = pat.search(text)
    if m:
        name = m.group(1).strip()
        if name not in _STOP_PROPER:
            return name
    return None


def _build_deterministic_l1(
    all_rows: list[dict[str, Any]],
    *,
    max_seq: int,
    cfg: PointerBuildConfig,
) -> tuple[list[L1Entity], list[L1Episode], list[L0Entry]]:
    """Build lossless L1 entity/contact pointer cards + monthly episodes + deterministic L0 contact table."""
    # 1. Track contacts (emails, phones, handles) with exact mention counts & nearby names.
    contact_seqs: dict[str, list[int]] = defaultdict(list)
    contact_dates: dict[str, list[str]] = defaultdict(list)
    contact_names: dict[str, Counter[str]] = defaultdict(Counter)
    contact_excerpts: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    contact_kind: dict[str, str] = {}

    # 2. Track proper nouns & technical identifiers.
    entity_seqs: dict[str, list[int]] = defaultdict(list)
    entity_display: dict[str, Counter[str]] = defaultdict(Counter)
    entity_excerpts: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    entity_cat: dict[str, str] = {}

    # 3. Track monthly buckets for episodes & TF-IDF keywords.
    month_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    month_tf: dict[str, Counter[str]] = defaultdict(Counter)
    doc_freq: Counter[str] = Counter()

    for r in all_rows:
        seq = int(r["seq"])
        date = str(r["date"])
        ym = date[:7] if len(date) >= 7 else "unknown"
        content = str(r["content"])
        month_rows[ym].append(r)

        # Month TF-IDF tokens
        words_in_msg = {
            w for w in _WORD_RE.findall(content.lower()) if w not in _STOP_WORDS and len(w) <= 28
        }
        for w in words_in_msg:
            month_tf[ym][w] += 1

        excerpt = _clean_excerpt(content, 170)

        # Contacts: emails
        seen_emails = set()
        for em in _EMAIL_RE.findall(content):
            em_l = em.lower()
            if em_l in seen_emails:
                continue
            seen_emails.add(em_l)
            contact_seqs[em_l].append(seq)
            contact_dates[em_l].append(date[:10])
            contact_kind[em_l] = "email"
            contact_excerpts[em_l].append((seq, date[:10], excerpt))
            near = _extract_contact_name_near(content, em)
            if near:
                contact_names[em_l][near] += 1

        # Contacts: phones
        seen_phones = set()
        for ph in _PHONE_RE.findall(content):
            digits = re.sub(r"\D", "", ph)
            if len(digits) < 10:
                continue
            canon_ph = f"+{digits}" if ph.startswith("+") else ph.strip()
            if canon_ph in seen_phones:
                continue
            seen_phones.add(canon_ph)
            contact_seqs[canon_ph].append(seq)
            contact_dates[canon_ph].append(date[:10])
            contact_kind[canon_ph] = "phone"
            contact_excerpts[canon_ph].append((seq, date[:10], excerpt))

        # Contacts: @handles and #channels
        seen_handles = set()
        for h in _HANDLE_RE.findall(content):
            hl = h.lower()
            if hl in seen_handles:
                continue
            seen_handles.add(hl)
            contact_seqs[hl].append(seq)
            contact_dates[hl].append(date[:10])
            contact_kind[hl] = "channel" if hl.startswith("#") else "handle"
            contact_excerpts[hl].append((seq, date[:10], excerpt))

        # Technical identifiers (hyphenated services/headers, API v2, Unit 3B)
        seen_ent_in_msg: set[str] = set()
        for tid in _TECH_ID_RE.findall(content):
            norm = tid.lower()
            if norm in seen_ent_in_msg or len(norm) < 4:
                continue
            seen_ent_in_msg.add(norm)
            entity_seqs[norm].append(seq)
            entity_display[norm][tid] += 1
            entity_cat[norm] = "identifier"
            entity_excerpts[norm].append((seq, date[:10], excerpt))

        # Proper nouns & multi-word capitalized entities
        for m in _PROPER_PHRASE_RE.finditer(content):
            phrase = m.group(1).strip()
            parts = phrase.split()
            # Filter out pure stopwords
            if all(p in _STOP_PROPER for p in parts):
                continue
            # Single-word proper nouns right at start of a line/sentence are noisy unless mid-sentence
            start_idx = m.start()
            at_sentence_start = start_idx == 0 or content[max(0, start_idx - 2) : start_idx] in (
                ". ", "\n", "! ", "? ", "- ", ": "
            )
            if len(parts) == 1 and parts[0] in _STOP_PROPER:
                continue
            if len(parts) == 1 and at_sentence_start:
                # Still record only if already seen mid-sentence or skip sentence-initial noise
                continue
            norm = phrase.lower()
            if norm in seen_ent_in_msg:
                continue
            seen_ent_in_msg.add(norm)
            entity_seqs[norm].append(seq)
            entity_display[norm][phrase] += 1
            entity_cat.setdefault(norm, "entity")
            entity_excerpts[norm].append((seq, date[:10], excerpt))

    # Build L1 contact entity cards (100% lossless frequency & seq pointers).
    l1_entities: list[L1Entity] = []
    used_canon: set[str] = set()

    for addr, seqs in sorted(contact_seqs.items(), key=lambda kv: len(kv[1]), reverse=True):
        dates = contact_dates[addr]
        excerpts = contact_excerpts[addr]
        top_names = [n for n, _ in contact_names[addr].most_common(3)]
        canon = addr
        if canon.lower() in used_canon:
            continue
        used_canon.add(canon.lower())

        # Pick chronological sample timeline (first + up to 6 spread + latest 5)
        sampled = _sample_timeline(excerpts, max_items=12)
        name_hint = f" ({', '.join(top_names)})" if top_names else ""
        summary = (
            f"{contact_kind[addr]}{name_hint} · {len(seqs)} mentions ({dates[0]}..{dates[-1]}). "
            f"Latest [seq={seqs[-1]}]: {excerpts[-1][2]}"
        )
        l1_entities.append(
            L1Entity(
                canonical_name=canon,
                category="contact",
                aliases=top_names,
                summary=summary[:800],
                timeline=[{"date": d, "seqs": [s], "note": ex} for s, d, ex in sampled],
                source_seqs=seqs,
                first_date=dates[0],
                last_date=dates[-1],
                latest_seq=seqs[-1],
                verified_through_seq=max_seq,
            )
        )

    # Build L1 proper-noun & identifier entity cards (top N by mention frequency).
    ranked_entities = [
        (norm, seqs)
        for norm, seqs in entity_seqs.items()
        if len(seqs) >= cfg.min_entity_mentions or entity_cat.get(norm) == "identifier"
    ]
    ranked_entities.sort(key=lambda kv: (len(kv[1]), kv[1][-1]), reverse=True)

    for norm, seqs in ranked_entities[: cfg.max_l1_entities]:
        canon = entity_display[norm].most_common(1)[0][0]
        if canon.lower() in used_canon:
            continue
        used_canon.add(canon.lower())
        excerpts = entity_excerpts[norm]
        sampled = _sample_timeline(excerpts, max_items=12)
        first_d = excerpts[0][1]
        last_d = excerpts[-1][1]
        summary = (
            f"{len(seqs)} mentions ({first_d}..{last_d}). "
            f"Earliest [seq={seqs[0]}]: {excerpts[0][2]} | "
            f"Latest [seq={seqs[-1]}]: {excerpts[-1][2]}"
        )
        variants = [v for v, _ in entity_display[norm].most_common(5) if v != canon]
        l1_entities.append(
            L1Entity(
                canonical_name=canon,
                category=entity_cat.get(norm, "entity"),
                aliases=variants,
                summary=summary[:900],
                timeline=[{"date": d, "seqs": [s], "note": ex} for s, d, ex in sampled],
                source_seqs=seqs,
                first_date=first_d,
                last_date=last_d,
                latest_seq=seqs[-1],
                verified_through_seq=max_seq,
            )
        )

    # Build deterministic monthly L1 episodes with TF-IDF keywords.
    for ym, tf in month_tf.items():
        for w in tf:
            doc_freq[w] += 1
    n_months = max(1, len(month_rows))

    l1_episodes: list[L1Episode] = []
    for ym in sorted(month_rows.keys()):
        rows = month_rows[ym]
        tf = month_tf[ym]
        scored_terms = sorted(
            tf.items(),
            key=lambda kv: kv[1] * math.log((n_months + 1) / (doc_freq[kv[0]] + 1)),
            reverse=True,
        )
        top_topics = [w for w, _ in scored_terms[:12]]

        # Top entities mentioned in this month
        month_seq_set = {int(r["seq"]) for r in rows}
        top_ents = [
            e.canonical_name
            for e in l1_entities
            if any(s in month_seq_set for s in e.source_seqs)
        ][:12]

        # Key seqs: sample evenly across the month + longest messages
        key_seqs = sorted(
            {
                int(rows[0]["seq"]),
                int(rows[-1]["seq"]),
                *[int(r["seq"]) for r in sorted(rows, key=lambda x: len(str(x["content"])), reverse=True)[:8]],
            }
        )
        l1_episodes.append(
            L1Episode(
                seq_start=int(rows[0]["seq"]),
                seq_end=int(rows[-1]["seq"]),
                date_start=str(rows[0]["date"]),
                date_end=str(rows[-1]["date"]),
                title=f"{ym} ({len(rows)} messages)",
                summary=f"Top distinctive terms: {', '.join(top_topics[:8])}. Active entities: {', '.join(top_ents[:8])}.",
                topics=top_topics,
                entities=top_ents,
                key_seqs=key_seqs,
            )
        )

    # Build deterministic L0 contact directory grouped by person/domain with exact frequency counts!
    # Never invents 'legacy' labels — reports exact mention count & date span.
    l0_contacts: list[L0Entry] = []
    top_emails = [
        (addr, contact_seqs[addr], contact_dates[addr], contact_names[addr])
        for addr in contact_seqs
        if contact_kind[addr] == "email"
    ]
    top_emails.sort(key=lambda x: len(x[1]), reverse=True)

    # Group emails by local-part or associated person name if multiple addresses exist for same person
    email_lines: list[str] = []
    for addr, seqs, dates, names in top_emails[:24]:
        who = names.most_common(1)[0][0] if names else ""
        label = f"{who} <{addr}>" if who else addr
        email_lines.append(f"{label} ({len(seqs)}x, {dates[0]}..{dates[-1]})")

    if email_lines:
        l0_contacts.append(
            L0Entry(
                section="contact",
                cache_key="verified_emails_by_frequency",
                summary=(
                    "Exact email frequencies across the full log (prefer the highest-frequency address for external threads unless a thread specifies otherwise): "
                    + "; ".join(email_lines)
                ),
                scope="standing",
                effective_date="",
                source_seqs=[s for _, seqs, _, _ in top_emails[:10] for s in seqs[:1]],
                verified_through_seq=max_seq,
            )
        )

    top_phones = [
        (ph, contact_seqs[ph], contact_dates[ph], contact_excerpts[ph][-1][2])
        for ph in contact_seqs
        if contact_kind[ph] == "phone"
    ]
    top_phones.sort(key=lambda x: len(x[1]), reverse=True)
    if top_phones:
        phone_parts = [f"{ph} ({len(seqs)}x, latest seq={seqs[-1]})" for ph, seqs, _, _ in top_phones[:10]]
        l0_contacts.append(
            L0Entry(
                section="contact",
                cache_key="verified_phone_numbers",
                summary="Phone numbers seen in log: " + "; ".join(phone_parts),
                scope="standing",
                effective_date="",
                source_seqs=[seqs[-1] for _, seqs, _, _ in top_phones[:10]],
                verified_through_seq=max_seq,
            )
        )

    return l1_entities, l1_episodes, l0_contacts


def _sample_timeline(
    excerpts: list[tuple[int, str, str]],
    *,
    max_items: int = 12,
) -> list[tuple[int, str, str]]:
    if len(excerpts) <= max_items:
        return excerpts
    # Keep first 2, latest 6, and evenly spaced middle items.
    head = excerpts[:2]
    tail = excerpts[-6:]
    middle = excerpts[2:-6]
    need = max_items - len(head) - len(tail)
    if need <= 0 or not middle:
        return head + tail
    step = max(1, len(middle) / need)
    picked = [middle[int(i * step)] for i in range(need) if int(i * step) < len(middle)]
    return head + picked + tail


def select_standing_rule_candidates(
    all_rows: list[dict[str, Any]],
    *,
    max_candidates: int = 220,
) -> list[dict[str, Any]]:
    """Domain-agnostic lexical pre-filter selecting messages likely to state global standing rules."""
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in all_rows:
        content = str(r["content"])
        strong_hits = sum(1 for p in _STRONG_RULE_PATTERNS if p.search(content))
        med_hits = sum(1 for p in _MEDIUM_RULE_PATTERNS if p.search(content))
        if strong_hits == 0 and med_hits < 2:
            continue
        # Favor concise user-authored directives over huge forwarded email chains
        length = len(content)
        len_bonus = 1.5 if length <= 450 else (0.5 if length <= 1200 else -0.5)
        is_forwarded = 1 if ("From:" in content and "Subject:" in content) else 0
        score = strong_hits * 4.0 + med_hits * 0.8 + len_bonus - is_forwarded * 1.5
        if score >= 3.0:
            scored.append((score, r))

    scored.sort(key=lambda x: (-x[0], int(x[1]["seq"])))
    top = [r for _, r in scored[:max_candidates]]
    top.sort(key=lambda r: int(r["seq"]))
    return top


def _extract_verbatim_l0(
    candidates: list[dict[str, Any]],
    *,
    max_seq: int,
    max_date: str,
    work_dir: Path,
    cfg: PointerBuildConfig,
) -> tuple[list[L0Entry], dict[str, int]]:
    """Run 1 single LLM call over filtered candidates to extract ONLY global standing rules verbatim."""
    cache_file = work_dir / "l0_verbatim.json"
    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        entries = [
            L0Entry(
                section=e["section"],
                cache_key=e["cache_key"],
                summary=e["verbatim_rule"],
                scope="standing",
                effective_date=e.get("effective_date", ""),
                source_seqs=[int(s) for s in (e.get("source_seqs") or [])],
                verified_through_seq=max_seq,
            )
            for e in saved["entries"]
        ]
        return entries, saved["usage"]

    formatted = "\n".join(
        f"[seq={r['seq']} | {str(r['date'])[:10]}] {_clean_excerpt(str(r['content']), 600)}"
        for r in candidates
    )
    prompt = (
        f"You are extracting a **LEAN, VERBATIM, POINTER-FIRST L0 Hot Cache** (verified through seq {max_seq}, {max_date[:10]}) "
        "from pre-filtered candidate messages in a user's event log.\n"
        "Do NOT call any tools. Output ONLY valid JSON matching the schema.\n\n"
        "CRITICAL DESIGN PHILOSOPHY (READ CAREFULLY):\n"
        "The agent already has an exact L1 index + verbatim L2 log (`log_read`) for topic-specific facts.\n"
        "L0 must ONLY hold **unprompted global standing rules** — rules that apply across tasks EVEN WHEN "
        "the user's task prompt never mentions them!\n\n"
        "WHAT TO INCLUDE (target 12–22 ultra-crisp entries):\n"
        "1. **Global writing / draft formatting rules** (e.g., bullets only, no preamble, max lines per bullet, no emoji, wrap formats).\n"
        "2. **Global email / Slack / Discord routing & CC rules** (e.g., always CC X on outside emails, exact email signatures, primary comms platform).\n"
        "3. **Global calendar / scheduling / protected-block rules** (e.g., descriptive titles, keep event_id on move, buffers, standing offline household holds, anniversary protection).\n"
        "4. **Basic top-level user profile / recurring personal defaults** (e.g., home city/apartment, household members, usual early coffee spot).\n\n"
        "STRICT EXCLUSIONS & VERBATIM RULES:\n"
        "- **DO NOT include narrow topic-specific or multi-clause domain policies** (e.g., pet care / dog-walking / vet instructions, specific customer/vendor/project copy rules, cohort chart caveats, hiring/HR rules, or one-off holiday-week holds). Those MUST be read verbatim from L2 via L1 pointers!\n"
        "- **NEVER merge a one-off holiday/single-week override into a standing calendar rule.** Preserve the EXACT override boundary from the standing rule message — do NOT invent or blend extra override clauses!\n"
        "- **Use VERBATIM QUOTES** for key phrases and boundaries (e.g., '\"Just bullets. No preamble. cap each bullet at 3 lines max\"') and cite exact `source_seqs`.\n"
        "- **Do NOT mark any frequently-used email address as 'legacy'** unless a message explicitly says it was shut down or replaced.\n\n"
        f"FILTERED CANDIDATE MESSAGES ({len(candidates)} messages):\n{formatted}"
    )

    data, usage = _call_agy_json(
        prompt,
        VERBATIM_L0_SCHEMA,
        model=cfg.l0_model,
        timeout_seconds=cfg.timeout_seconds,
    )
    raw_entries = data.get("entries") or []
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"entries": raw_entries, "usage": usage}, indent=2) + "\n", encoding="utf-8"
    )
    entries = [
        L0Entry(
            section=e["section"],
            cache_key=e["cache_key"],
            summary=e["verbatim_rule"],
            scope="standing",
            effective_date=e.get("effective_date", ""),
            source_seqs=[int(s) for s in (e.get("source_seqs") or [])],
            verified_through_seq=max_seq,
        )
        for e in raw_entries
    ]
    return entries, usage


def build_pointer_cache(
    db_path: str | Path,
    *,
    work_dir: str | Path | None = None,
    config: PointerBuildConfig | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build Option A (Deterministic L1 + Verbatim Pointer-First L0) inside `db_path`."""
    cfg = config or PointerBuildConfig()
    db = Path(db_path).resolve()
    event_log = EventLog(db, readonly=False)
    store = TieredMemoryStore(event_log)

    cp = event_log.checkpoint()
    existing_meta = store.get_meta("build_stats")
    if (
        not force_rebuild
        and existing_meta
        and existing_meta.get("builder") == "pointer_l0_l1"
        and existing_meta.get("l2_sha256") == cp["sha256"]
        and store.has_tiered_cache()
    ):
        return existing_meta

    cache_work = Path(work_dir).resolve() if work_dir else (db.parent / f"{db.stem}_pointer_build")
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

    max_seq = int(all_rows[-1]["seq"])
    max_date = str(all_rows[-1]["date"])

    t_l1 = time.monotonic()
    l1_entities, l1_episodes, l0_contacts = _build_deterministic_l1(
        all_rows, max_seq=max_seq, cfg=cfg
    )
    l1_ms = (time.monotonic() - t_l1) * 1000.0
    print(
        f"[pointer-build] L1 deterministic build: {len(l1_entities)} entities/contacts, "
        f"{len(l1_episodes)} monthly episodes in {l1_ms:.0f}ms ($0.00)",
        flush=True,
    )

    candidates = select_standing_rule_candidates(all_rows, max_candidates=cfg.max_l0_candidates)
    print(
        f"[pointer-build] L0 pre-filter selected {len(candidates)}/{len(all_rows)} candidate messages; "
        f"calling {cfg.l0_model} (1 call)...",
        flush=True,
    )
    l0_rules, l0_usage = _extract_verbatim_l0(
        candidates,
        max_seq=max_seq,
        max_date=max_date,
        work_dir=cache_work,
        cfg=cfg,
    )
    if l0_usage:
        _record_usage(totals, cfg.l0_model, l0_usage)

    all_l0 = [*l0_rules, *l0_contacts]

    store.clear_derived_views()
    n_ep = store.write_l1_episodes(l1_episodes)
    n_ent = store.write_l1_entities(l1_entities)
    n_l0 = store.write_l0(all_l0)
    store.optimize_indexes()

    build_seconds = round(time.monotonic() - started, 2)
    stats = {
        "builder": "pointer_l0_l1",
        "l2_sha256": cp["sha256"],
        "l2_event_count": cp["event_count"],
        "verified_through_seq": max_seq,
        "build_model": cfg.l0_model,
        "l0_candidates_filtered": len(candidates),
        "l1_episodes": n_ep,
        "l1_entities": n_ent,
        "l0_entries": n_l0,
        "l1_deterministic_ms": round(l1_ms, 1),
        "build_seconds": build_seconds,
        "build_tokens": totals.to_dict(),
        "build_api_equiv_usd": round(totals.usd, 6),
    }
    store.set_meta("build_stats", stats)
    print(
        f"[pointer-build] DONE in {build_seconds:.1f}s | L0={n_l0} entries ({len(l0_rules)} verbatim rules + {len(l0_contacts)} contact tables) | "
        f"L1={n_ent} entities, {n_ep} episodes | build api-equiv=${totals.usd:.4f}",
        flush=True,
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--model", default="gemini-helium-medium")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    stats = build_pointer_cache(
        args.db,
        work_dir=args.work_dir,
        config=PointerBuildConfig(l0_model=args.model),
        force_rebuild=args.force,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
