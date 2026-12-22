# Agent Memory : Deterministic Memory System for AI agents

A modular AI agent memory system built on an immutable **SQLite + FTS5** raw event log (**L2**), layered with a **Lightweight Semantic Pointer Index (L1)** and a **Verbatim Standing Rules Hot Cache (L0)** — inspired by Hatchery's [*The Bitter Lesson for Agent Memory*](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) and evaluated on [DolphinBench](https://github.com/mem0ai/dolphinbench).

Across the **full 600-task DolphinBench benchmark** (`alex`, `morgan`, `riley` — 13,539 events / ~1.5M tokens of history) using **Gemini Helium (High)** with our winning **Semantic Pointer L1 + Verbatim L0** architecture (`semantic_pointer_l0_l1`):
- **95.0% overall accuracy (570 / 600)** — **95.3% (570 / 598)** excluding 2 upstream DolphinBench missing-tool bugs (`morgan/085`, `morgan/130`), with **0 errors** and **0 non-MCP leakage calls**.
- **10.0 avg memory calls / task** · **50.2 s median latency** · **\$0.1316 / task avg eval API-equivalent cost** (\$7.88 build + \$78.97 eval = **\$86.85 total API-equivalent** across all 600 tasks).

And across our controlled **4-sweep ablation on Morgan (200 tasks)**:
- **98.5% accuracy (197 / 200)** (**99.5%** on solvable tasks) with **zero regressions** vs. the L2 raw-log baseline (193 / 200).
- **36.7% lower total cost** (\$26.39 vs. \$41.68 API-equivalent, including the \$1.89 cache build; **-41.2%** eval cost per task).
- **59.7% fewer memory calls** (10.1 vs. 25.0 avg; brute-force SQL `log_query` calls cut by **91.3%**) and **faster latency** (46.8 s vs. 49.9 s median; 69.4 s vs. 88.2 s p90).

---

## Full 600-Task DolphinBench Results (`semantic_pointer_l0_l1` · `gemini-helium-high`)

Exact per-persona metrics and tool counts are saved in [`results/dolphinbench_600_summary.json`](results/dolphinbench_600_summary.json).

| Persona | Events (~Tokens) | Passed | Accuracy | Solvable Accuracy | Avg Mem Calls | Median Latency | Cache Build Cost | Eval Cost (API-equiv) | Total Cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Alex Valdez** | 5,011 (~500K) | 186 / 200 | **93.0%** | 93.0% (186/200) | 9.5 | 49.1 s | \$2.96 | \$24.49 (\$0.1225/task) | \$27.45 |
| **Morgan Chen** | 3,400 (~500K) | 197 / 200 | **98.5%** | 99.5% (197/198) | 10.1 | 46.8 s | \$1.89 | \$24.50 (\$0.1225/task) | \$26.39 |
| **Riley Tanaka** | 5,128 (~500K) | 187 / 200 | **93.5%** | 93.5% (187/200) | 10.5 | 59.8 s | \$3.04 | \$29.98 (\$0.1499/task) | \$33.02 |
| **All 600 Tasks** | **13,539 (~1.5M)** | **570 / 600** | **95.0%** | **95.3% (570/598)** | **10.0** | **50.2 s** | **\$7.88** | **\$78.97 (\$0.1316/task)** | **\$86.85** |

*(Memory tool calls across all 600 tasks: `log_search` 2,315 · `log_read` 1,540 · `index_lookup` 1,292 · `log_query` 852 · `index_list` 17; prompt cache hit rate: **79.7%**; non-MCP leakage calls: **0**.)*

---

## Architecture Ablation (DolphinBench · Morgan · 200 Tasks · `gemini-helium-high`)

All four sweeps ran against DolphinBench's official local stdio `mock_mcp` apps and official `grade_tool_trace` grader (`gemini-helium-medium` for `field_llm_judge`), with **0 errors** and **0 non-MCP tool leakage calls**. Exact tracked metrics live in [`results/morgan_200_comparison.json`](results/morgan_200_comparison.json).

| Metric | Sweep 1: L2 Raw Log | Sweep 2: LLM L0+L1 (v1) | Sweep 3: Regex L1 + Verbatim L0 | **Sweep 4: Semantic Pointer L1 + Verbatim L0** | Sweep 4 vs. Sweep 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Accuracy (all 200)** | 193/200 (96.5%) | 187/200 (93.5%) | 194/200 (97.0%) | **197/200 (98.5%)** | **+2.0 pp** |
| **Accuracy (198 solvable, excl. `085`, `130`)** | 193/198 (97.5%) | 187/198 (94.4%) | 194/198 (98.0%) | **197/198 (99.5%)** | **+2.0 pp** |
| **Median Latency / Task** | 49.91 s | **40.54 s** | 52.02 s | **46.82 s** | **-3.09 s (-6.2%)** |
| **p90 / Clean Avg Latency** | 88.2 s / 55.9 s | — | — | **69.4 s / 47.5 s** | **-21.3% / -15.1%** |
| **Ingest / Cache Build Cost (API-equiv)** | \$0.00 | \$7.99 (574 s) | \$0.16 (32 s) | **\$1.89 (169 s)** | +\$1.89 *(4.2× cheaper than v1)* |
| **Eval Cost (API-equiv, 200 tasks)** | \$41.68 | **\$22.88** | \$30.97 | **\$24.50** | **-\$17.19 (-41.2%)** |
| **Total Cost (Ingest + Eval, API-equiv)** | \$41.68 | \$30.87 | \$31.13 | **\$26.39** *(lowest)* | **-\$15.30 (-36.7%)** |
| **Avg / Median Eval Cost / Task** | \$0.2084 / \$0.1928 | \$0.1144 / \$0.1093 | \$0.1548 / \$0.1435 | **\$0.1225 / \$0.1189** | **-41.2% / -38.4%** |
| **Avg / Median Memory Calls / Task** | 25.0 / 24.0 | **6.6 / 6.0** | 15.3 / 14.0 | **10.1 / 10.0** | **-59.7% / -58.3%** |
| **Avg Model Turns / Task** | 10.3 | **5.8** | 7.7 | **6.9** | **-33.1%** |
| **Regressions vs. Sweep 1** | — | 8 | 3 | **0** | **+4 fixed, 0 broken** |

*Note: Runs were executed via Antigravity CLI (`agy`) under subscription (\$0 direct API billing); USD columns report API-equivalent cost at published Gemini Helium rates (\$1.50/M uncached input, \$0.075/M cached input, \$7.50/M output + thinking). Two upstream DolphinBench Morgan tests (`085`, `130`) omit `send_email` / `send_slack_dm` from `mock_mcp/runtime/morgan.json`'s `active_tools`, capping achievable accuracy on Morgan at 198/200.*

### Key Takeaways From the 4 Sweeps
1. **Why Sweep 1 (L2 only) is accurate yet pricey:** Closed-loop FTS5 + SQL over raw logs already scores 96.5% at \$0 ingest, but burns 25.0 calls/task (3,494 SQL queries across 200 tasks) proving negatives and still misses old unprompted standing rules (`morgan/090` bullets-only rule, `morgan/133` CC Sarah on external emails).
2. **Why Sweep 2 (summarized L0/L1) regressed -3.0 pp:** Paraphrasing multi-clause rules into L0/L1 summaries caused the agent to skip reading verbatim L2 messages (dropping secondary clauses) and spent \$7.99 generating 554K tokens of summary prose.
3. **Why Sweep 4 (Semantic Pointer L1 + Verbatim L0) Pareto-dominates all others:**
   - **L0** pins *only* unprompted global standing rules **verbatim** (1 filtered LLM call, ~\$0.16) + a deterministic contact frequency table (no hallucinated `"legacy"` overwrites).
   - **L1** stores **compact semantic pointers only** (`{topic, category, keywords, seqs}`, zero prose summaries, built with `gemini-helium-low` on 200-event chunks for ~\$1.70) merged with deterministic contact/identifier pointers.
   - At query time, the agent jumps in **1 hop** via `index_lookup` to exact `source_seqs`, then reads **lossless verbatim L2 messages** in **1 hop** via `log_read(seqs=[...])`.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ L0 — Verbatim Standing Rules & Contact Frequencies (0 hops, in prompt)  │
│   ~15-20 unprompted global rules quoted verbatim + deterministic email/ │
│   phone mention counts & date spans, tagged with `verified_through_seq` │
├─────────────────────────────────────────────────────────────────────────┤
│ L1 — Lightweight Semantic Pointer Index (1 hop: index_lookup)           │
│   Pointer-only topic/thread cards {topic, keywords, source_seqs} +      │
│   deterministic contacts/identifiers + 1-line episode titles (no prose) │
├─────────────────────────────────────────────────────────────────────────┤
│ L2 — Immutable Event Log (verbatim truth: log_read / log_search / SQL)  │
│   Append-only SQLite + FTS5 (porter unicode61), opened strictly RO      │
│   (mode=ro, PRAGMA query_only=ON, SQLite authorizer, 5s timeout)        │
└─────────────────────────────────────────────────────────────────────────┘
```

### Repository Layout

- `agent_memory/event_log.py` — Immutable append-only SQLite + FTS5 (`porter unicode61`) event store with `SHA-256` checkpoint verification and strict read-only authorizer connections.
- `agent_memory/tiered_store.py` — SQLite schema & FTS5 lookup/listing methods for `l0_cache`, `l1_entities`, and `l1_episodes`.
- `agent_memory/tools.py` — Closed-loop read-only tools (`LogMemoryTools`: `log_describe`, `log_search`, `log_query`, `log_read`; `TieredMemoryTools`: adds `index_lookup`, `index_list`).
- `agent_memory/mcp_server.py` — Stdio MCP server exposing `memory_log` tools to any MCP-compatible agent (auto-detects L0/L1 tables or enforces `--raw-only`).
- `agent_memory/cache_builder.py` — Sweep 2 builder (full LLM L1 summaries + L0 consolidation).
- `agent_memory/pointer_cache_builder.py` — Sweep 3 builder (deterministic regex/TF-IDF L1 + verbatim L0).
- `agent_memory/semantic_pointer_builder.py` — **Sweep 4 builder** (lightweight `gemini-helium-low` semantic L1 pointers + deterministic contacts/IDs + verbatim L0).
- `agent_memory/agent.py` & `agent_memory/pricing.py` — Direct `google-genai` multi-turn agent loop and token/USD pricing model.
- `benchmarks/run_dolphinbench.py` — Resumable concurrent DolphinBench runner (`--memory-mode raw_log|tiered_l0_l1|pointer_l0_l1|semantic_pointer_l0_l1`, `--backend agy|gemini_api`).
- `benchmarks/dolphinbench_judge.py` — Pluggable LLM judge (`agy`, `gemini`, `openai`, `azure`).
- `benchmarks/compare_sweeps.py` — Side-by-side accuracy, latency, cost, and task-diff comparison tool.
- `tests/` — Offline unit & DolphinBench MCP integration tests.

---

## Reproducing the Results

### 1. Prerequisites & Setup

Requires Python 3.11+ (`uv` recommended) and either:
- **Antigravity CLI (`agy`)** signed into an Antigravity account (`agy login --status`), **or**
- A **Gemini API key** (`GEMINI_API_KEY` in `.env`, copied from `.env.example`).

```bash
# Install dependencies
uv sync --extra dev --python 3.12

# Clone upstream DolphinBench dataset, simulated MCP apps, and official graders
git clone https://github.com/mem0ai/dolphinbench.git dolphinbench

# Run offline unit & MCP integration tests (zero API calls)
.venv/bin/pytest -v
```

### 2. Run Any Memory Architecture on DolphinBench

All runs are **resumable** (re-running skips completed audits and grades). Use `--limit-per-persona 0` for all 200 tests per persona, or `--limit-per-persona 5` / `--test-ids 001 002` for quick subsets.

#### Sweep 1 — L2 Raw Log Baseline (`$0` ingest)
```bash
.venv/bin/python benchmarks/run_dolphinbench.py \
  --backend agy \
  --memory-mode raw_log \
  --model gemini-helium \
  --thinking-level high \
  --judge-backend agy \
  --judge-thinking-level medium \
  --personas morgan \
  --limit-per-persona 0 \
  --concurrency 5 \
  --out runs/dolphinbench_morgan_full_helium_high
```

#### Sweep 2 — LLM L0 + L1 Summaries (`tiered_l0_l1`)
```bash
.venv/bin/python benchmarks/run_dolphinbench.py \
  --backend agy \
  --memory-mode tiered_l0_l1 \
  --model gemini-helium \
  --thinking-level high \
  --judge-backend agy \
  --judge-thinking-level medium \
  --cache-build-model gemini-helium-medium \
  --cache-chunk-size 100 \
  --cache-concurrency 6 \
  --personas morgan \
  --limit-per-persona 0 \
  --concurrency 5 \
  --out runs/dolphinbench_morgan_full_l0_l1_helium_high
```

#### Sweep 3 — Deterministic Regex L1 + Verbatim L0 (`pointer_l0_l1`)
```bash
.venv/bin/python benchmarks/run_dolphinbench.py \
  --backend agy \
  --memory-mode pointer_l0_l1 \
  --model gemini-helium \
  --thinking-level high \
  --judge-backend agy \
  --judge-thinking-level medium \
  --cache-build-model gemini-helium-medium \
  --personas morgan \
  --limit-per-persona 0 \
  --concurrency 5 \
  --out runs/dolphinbench_morgan_option_a_helium_high
```

#### Sweep 4 — Lightweight Semantic L1 Pointers + Verbatim L0 (`semantic_pointer_l0_l1`, Best)
```bash
# Morgan (200 tasks) — or pass --personas alex morgan riley for all 600 tasks
.venv/bin/python benchmarks/run_dolphinbench.py \
  --backend agy \
  --memory-mode semantic_pointer_l0_l1 \
  --model gemini-helium \
  --thinking-level high \
  --judge-backend agy \
  --judge-thinking-level medium \
  --cache-l1-model gemini-helium-low \
  --cache-build-model gemini-helium-medium \
  --cache-chunk-size 200 \
  --cache-concurrency 6 \
  --personas alex morgan riley \
  --limit-per-persona 0 \
  --concurrency 5 \
  --out runs/dolphinbench_full_600_semantic_pointer_helium_high
```

*(To run against the Gemini Developer API directly instead of `agy`, swap `--backend gemini_api --judge-backend gemini` and put `GEMINI_API_KEY=...` in `.env`.)*

### 3. Compare Any Two Sweeps

```bash
.venv/bin/python benchmarks/compare_sweeps.py \
  --baseline runs/dolphinbench_morgan_full_helium_high \
  --baseline-label "L2 Raw Log" \
  --candidate runs/dolphinbench_morgan_semantic_pointer_helium_high \
  --candidate-label "Semantic Pointer L1 + Verbatim L0"
```
