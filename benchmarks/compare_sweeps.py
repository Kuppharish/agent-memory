#!/usr/bin/env python3
"""Track and compare DolphinBench benchmark sweeps across memory architectures.

Computes exact metrics from saved `summary.json`, `audit/*.json`, and `grades/*.json`:
  - Accuracy (overall + per-check + task-by-task gained/lost diff)
  - Median & p90 task latency (filtering wall-clock sleep anomalies separately too)
  - Ingestion / cache-build cost, eval cost, and total API-equivalent USD cost
  - Memory tool calls, model turns, and token / prompt-cache efficiency
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def summarize_run(run_dir: Path, label: str | None = None) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    audit_paths = sorted(glob.glob(str(run_dir / "audit" / "*.json")))
    grade_paths = sorted(glob.glob(str(run_dir / "grades" / "*.json")))

    audits: dict[str, dict[str, Any]] = {}
    for ap in audit_paths:
        key = Path(ap).stem
        audits[key] = json.loads(Path(ap).read_text(encoding="utf-8"))

    grades: dict[str, dict[str, Any]] = {}
    for gp in grade_paths:
        key = Path(gp).stem
        grades[key] = json.loads(Path(gp).read_text(encoding="utf-8"))

    passed_ids = sorted(k for k, g in grades.items() if g.get("passed") is True)
    failed_ids = sorted(k for k, g in grades.items() if g.get("passed") is not True)

    durs_s = [float(a.get("duration_ms", 0.0)) / 1000.0 for a in audits.values() if a.get("duration_ms")]
    clean_durs_s = [d for d in durs_s if d < 600.0]  # exclude laptop-sleep wall-clock spikes
    costs = [float(a.get("totals", {}).get("usd", 0.0)) for a in audits.values()]
    mem_calls = [int(a.get("memory_tool_calls", 0)) for a in audits.values()]
    app_calls = [int(a.get("app_tool_calls", 0)) for a in audits.values()]
    model_calls = [int(a.get("totals", {}).get("model_calls", 0)) for a in audits.values()]

    total_in = sum(int(a.get("totals", {}).get("input_tokens", 0)) for a in audits.values())
    total_cached = sum(int(a.get("totals", {}).get("cached_input_tokens", 0)) for a in audits.values())
    total_out = sum(int(a.get("totals", {}).get("output_tokens", 0)) for a in audits.values())
    total_thoughts = sum(int(a.get("totals", {}).get("thoughts_tokens", 0)) for a in audits.values())

    ingest_cost = float(summary.get("ingestion_cost_usd", 0.0))
    eval_cost = sum(costs)
    total_cost = ingest_cost + eval_cost

    def _pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, int(q * len(s)))
        return s[idx]

    total_tasks = len(grades) or len(audits)
    accuracy = (len(passed_ids) / total_tasks) if total_tasks else 0.0

    return {
        "label": label or run_dir.name,
        "run_dir": str(run_dir),
        "memory_system": summary.get("memory_system", "unknown"),
        "model": summary.get("model", "unknown"),
        "total_tasks": total_tasks,
        "passed": len(passed_ids),
        "failed": len(failed_ids),
        "accuracy": round(accuracy, 4),
        "failed_ids": failed_ids,
        "median_latency_s": round(statistics.median(durs_s), 2) if durs_s else 0.0,
        "p90_latency_s": round(_pct(durs_s, 0.90), 2),
        "clean_avg_latency_s": round(statistics.mean(clean_durs_s), 2) if clean_durs_s else 0.0,
        "ingestion_cost_usd": round(ingest_cost, 4),
        "eval_cost_usd": round(eval_cost, 4),
        "total_cost_usd": round(total_cost, 4),
        "avg_eval_cost_per_task_usd": round(eval_cost / total_tasks, 5) if total_tasks else 0.0,
        "median_eval_cost_per_task_usd": round(statistics.median(costs), 5) if costs else 0.0,
        "avg_total_cost_per_task_usd": round(total_cost / total_tasks, 5) if total_tasks else 0.0,
        "avg_memory_calls": round(statistics.mean(mem_calls), 2) if mem_calls else 0.0,
        "median_memory_calls": round(statistics.median(mem_calls), 2) if mem_calls else 0.0,
        "total_memory_calls": sum(mem_calls),
        "avg_app_calls": round(statistics.mean(app_calls), 2) if app_calls else 0.0,
        "avg_model_turns": round(statistics.mean(model_calls), 2) if model_calls else 0.0,
        "tokens": {
            "input": total_in,
            "cached_input": total_cached,
            "cache_hit_pct": round(100.0 * total_cached / total_in, 2) if total_in else 0.0,
            "output": total_out,
            "thoughts": total_thoughts,
        },
    }


def format_comparison_markdown(baseline: dict[str, Any], candidate: dict[str, Any]) -> str:
    def _delta(new: float, old: float, *, fmt: str = "+.2f", pct: bool = True) -> str:
        diff = new - old
        if pct and old != 0:
            ratio = 100.0 * diff / old
            return f"{diff:{fmt}} ({ratio:+.1f}%)"
        return f"{diff:{fmt}}"

    base_failed = set(baseline["failed_ids"])
    cand_failed = set(candidate["failed_ids"])
    newly_fixed = sorted(base_failed - cand_failed)
    newly_broken = sorted(cand_failed - base_failed)
    still_failed = sorted(base_failed & cand_failed)

    lines = [
        f"## Sweep Comparison: `{baseline['label']}` vs `{candidate['label']}`",
        "",
        f"| Metric | {baseline['label']} | {candidate['label']} | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| **Accuracy** | {baseline['passed']}/{baseline['total_tasks']} ({baseline['accuracy']*100:.1f}%) | {candidate['passed']}/{candidate['total_tasks']} ({candidate['accuracy']*100:.1f}%) | {(candidate['accuracy']-baseline['accuracy'])*100:+.1f} pp |",
        f"| **Median Latency** | {baseline['median_latency_s']:.2f} s | {candidate['median_latency_s']:.2f} s | {_delta(candidate['median_latency_s'], baseline['median_latency_s'])} s |",
        f"| **Ingest / Cache Build Cost** | ${baseline['ingestion_cost_usd']:.2f} | ${candidate['ingestion_cost_usd']:.2f} | {_delta(candidate['ingestion_cost_usd'], baseline['ingestion_cost_usd'], pct=False)} |",
        f"| **Eval Cost (API-equiv)** | ${baseline['eval_cost_usd']:.2f} | ${candidate['eval_cost_usd']:.2f} | {_delta(candidate['eval_cost_usd'], baseline['eval_cost_usd'])} |",
        f"| **Total Cost (Ingest + Eval)** | ${baseline['total_cost_usd']:.2f} | ${candidate['total_cost_usd']:.2f} | {_delta(candidate['total_cost_usd'], baseline['total_cost_usd'])} |",
        f"| **Avg Eval Cost / Task** | ${baseline['avg_eval_cost_per_task_usd']:.4f} | ${candidate['avg_eval_cost_per_task_usd']:.4f} | {_delta(candidate['avg_eval_cost_per_task_usd'], baseline['avg_eval_cost_per_task_usd'], fmt='+.4f')} |",
        f"| **Median Eval Cost / Task** | ${baseline['median_eval_cost_per_task_usd']:.4f} | ${candidate['median_eval_cost_per_task_usd']:.4f} | {_delta(candidate['median_eval_cost_per_task_usd'], baseline['median_eval_cost_per_task_usd'], fmt='+.4f')} |",
        f"| **Avg Memory Calls / Task** | {baseline['avg_memory_calls']:.1f} | {candidate['avg_memory_calls']:.1f} | {_delta(candidate['avg_memory_calls'], baseline['avg_memory_calls'], fmt='+.1f')} |",
        f"| **Median Memory Calls / Task** | {baseline['median_memory_calls']:.1f} | {candidate['median_memory_calls']:.1f} | {_delta(candidate['median_memory_calls'], baseline['median_memory_calls'], fmt='+.1f')} |",
        f"| **Avg Model Turns / Task** | {baseline['avg_model_turns']:.1f} | {candidate['avg_model_turns']:.1f} | {_delta(candidate['avg_model_turns'], baseline['avg_model_turns'], fmt='+.1f')} |",
        f"| **Prompt Cache Hit %** | {baseline['tokens']['cache_hit_pct']:.1f}% | {candidate['tokens']['cache_hit_pct']:.1f}% | {candidate['tokens']['cache_hit_pct']-baseline['tokens']['cache_hit_pct']:+.1f} pp |",
        "",
        f"- **Newly fixed ({len(newly_fixed)}):** {', '.join(newly_fixed) or 'none'}",
        f"- **Newly broken ({len(newly_broken)}):** {', '.join(newly_broken) or 'none'}",
        f"- **Failed in both ({len(still_failed)}):** {', '.join(still_failed) or 'none'}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-label", default="L2 Raw Log")
    parser.add_argument("--candidate", type=Path, default=None)
    parser.add_argument("--candidate-label", default="L0 + L1 + L2")
    parser.add_argument(
        "--record-out",
        type=Path,
        default=REPO_ROOT / "runs" / "experiments_tracker.json",
    )
    args = parser.parse_args(argv)

    base = summarize_run(args.baseline, label=args.baseline_label)
    records = {"baseline": base}

    if args.candidate is not None:
        cand = summarize_run(args.candidate, label=args.candidate_label)
        records["candidate"] = cand
        print(format_comparison_markdown(base, cand))
    else:
        print(json.dumps(base, indent=2))

    args.record_out.parent.mkdir(parents=True, exist_ok=True)
    args.record_out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
