"""Unit tests for Option A deterministic L1 builder and standing-rule pre-filter."""

from __future__ import annotations

from agent_memory.pointer_cache_builder import (
    PointerBuildConfig,
    _build_deterministic_l1,
    select_standing_rule_candidates,
)


def test_deterministic_l1_preserves_exact_contact_frequencies_and_seqs() -> None:
    rows = [
        {
            "seq": 1,
            "date": "2023-04-06T10:00:00-07:00",
            "content": "For outside email, just cc Sarah Kim <sarah@atlas-test.com>. Easier if she sees the thread.",
        },
        {
            "seq": 2,
            "date": "2023-04-20T10:00:00-07:00",
            "content": "IMP-A draft is too long. Just bullets. No preamble. cap each bullet at 3 lines max. going forward do them like that.",
        },
        {
            "seq": 3,
            "date": "2024-05-01T11:00:00-07:00",
            "content": "From: Kara <kara@kestrel-test.com>\nCc: Sarah Kim <sarah@atlas-test.com>\nReviewing Mercury page draft for Evergreen Bank.",
        },
        {
            "seq": 4,
            "date": "2024-05-02T11:00:00-07:00",
            "content": "Evergreen Bank wants API v2 documentation updated; loop in Sarah Kim <sarah@atlas-test.com>.",
        },
        {
            "seq": 5,
            "date": "2026-05-19T08:00:00-07:00",
            "content": "Internal dry run invite: sarah@scaffold.dev.",
        },
    ]

    l1_entities, l1_episodes, l0_contacts = _build_deterministic_l1(
        rows, max_seq=5, cfg=PointerBuildConfig(min_entity_mentions=2)
    )
    by_name = {e.canonical_name: e for e in l1_entities}

    # Exact contact frequencies & seq pointers — no hallucinated 'legacy' overwrite!
    assert "sarah@atlas-test.com" in by_name
    assert by_name["sarah@atlas-test.com"].source_seqs == [1, 3, 4]
    assert "sarah@scaffold.dev" in by_name
    assert by_name["sarah@scaffold.dev"].source_seqs == [5]
    assert "Evergreen Bank" in by_name
    assert by_name["Evergreen Bank"].source_seqs == [3, 4]
    assert "API v2" in by_name
    assert by_name["API v2"].source_seqs == [4]

    # Monthly episodes created deterministically
    assert len(l1_episodes) == 3

    # L0 contact table ranks sarah@atlas-test.com (3x) ahead of sarah@scaffold.dev (1x)
    assert len(l0_contacts) == 1
    assert "sarah@atlas-test.com> (3x" in l0_contacts[0].summary
    assert l0_contacts[0].summary.index("sarah@atlas-test.com") < l0_contacts[0].summary.index("sarah@scaffold.dev")

    # Pre-filter catches both standing-rule messages (seq 1 & seq 2)
    cands = select_standing_rule_candidates(rows)
    cand_seqs = [c["seq"] for c in cands]
    assert 1 in cand_seqs
    assert 2 in cand_seqs


def test_semantic_pointer_chunk_merge_preserves_keywords_and_seqs() -> None:
    from agent_memory.semantic_pointer_builder import merge_semantic_pointer_chunks

    rows_c0 = [
        {"seq": 10, "date": "2024-04-01T10:00:00Z", "content": "Put Head of Customer Growth search on hold."},
        {"seq": 11, "date": "2024-04-02T10:00:00Z", "content": "Quarterly cohorts only for board chart."},
    ]
    rows_c1 = [
        {"seq": 20, "date": "2026-09-14T10:00:00Z", "content": "Reopening customer-growth search with HR and Devon."},
    ]
    chunks = [rows_c0, rows_c1]
    chunk_results = {
        0: {
            "episode_title": "Hiring hold & cohort cadence",
            "episode_keywords": ["hiring", "cohort", "board"],
            "episode_key_seqs": [10, 11],
            "topics": [
                {
                    "topic": "Customer Growth hiring hold",
                    "category": "project",
                    "keywords": ["hiring", "search", "customer-growth"],
                    "seqs": [10],
                }
            ],
        },
        1: {
            "episode_title": "Customer-growth search reopened",
            "episode_keywords": ["reopening", "HR", "Devon"],
            "episode_key_seqs": [20],
            "topics": [
                {
                    "topic": "Customer Growth search reopened",
                    "category": "project",
                    "keywords": ["HR", "Devon", "role description"],
                    "seqs": [20, 9999],  # invalid seq 9999 must be filtered out
                }
            ],
        },
    }
    alias_map = {
        "customer growth hiring hold": "Head of Customer Growth hiring",
        "customer growth search reopened": "Head of Customer Growth hiring",
    }
    seq_to_row = {r["seq"]: r for r in rows_c0 + rows_c1}

    entities, episodes = merge_semantic_pointer_chunks(
        chunks=chunks,
        chunk_results=chunk_results,
        seq_to_row=seq_to_row,
        alias_map=alias_map,
        max_seq=20,
    )
    assert len(episodes) == 2
    assert len(entities) == 1
    e = entities[0]
    assert e.canonical_name == "Head of Customer Growth hiring"
    assert e.source_seqs == [10, 20]
    assert "HR" in e.aliases and "customer-growth" in e.aliases
    assert "log_read" in e.summary

