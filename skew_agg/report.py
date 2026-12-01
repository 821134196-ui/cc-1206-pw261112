"""Text/CSV reporting: per-worker bytes, slowest time, correctness checks."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from .aggregates import AggFn
from .engine import RunResult
from .workload import Workload

STRATEGIES = ("baseline", "salt", "repartition")
STRATEGY_LABEL = {
    "baseline": "original (hash)",
    "salt": "temporary salting",
    "repartition": "repartition",
}


def results_equal(got: dict, expected: dict,
                  rel_tol: float = 1e-9, abs_tol: float = 1e-7) -> bool:
    if set(got) != set(expected):
        return False
    for key in got:
        a, b = got[key], expected[key]
        if isinstance(a, float) or isinstance(b, float):
            if not math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol):
                return False
        elif a != b:
            return False
    return True


def byte_balance(run_result: RunResult) -> float:
    """max/avg bytes across workers; 1.0 means perfectly balanced."""
    per = run_result.bytes_per_worker
    return max(per) / (sum(per) / len(per))


def _bar(width: int) -> str:
    return "█" * width


def worker_byte_lines(run_result: RunResult, bar_width: int = 24) -> list[str]:
    per = run_result.bytes_per_worker
    peak = max(per) or 1
    lines = []
    for stats in run_result.workers:
        filled = round(bar_width * stats.total_bytes / peak)
        lines.append(
            f"  w{stats.worker_id}: {stats.total_bytes:>10,} B "
            f"(in {stats.input_bytes:>9,} + shuffle {stats.shuffle_bytes:>7,}) "
            f"{_bar(filled)}"
        )
    return lines


def describe_plans(run_result: RunResult) -> list[str]:
    lines = []
    for key, plan in sorted(run_result.plans.items()):
        if not plan.hot:
            continue
        if plan.split:
            lines.append(
                f"  hot key {key!r}: SPLIT via {plan.action} into "
                f"{len(plan.shard_workers)} shards -> final worker "
                f"w{plan.final_worker}"
            )
        else:
            reason = "aggregate not mergeable" if not plan.mergeable else "baseline"
            lines.append(
                f"  hot key {key!r}: KEPT WHOLE on w{plan.final_worker} "
                f"({reason})"
            )
    return lines


def write_summary_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "workload", "aggregate", "strategy", "correct",
        "makespan", "prescan_time", "stage1_duration", "stage2_duration",
        "slowest_worker_time", "max_worker_bytes", "min_worker_bytes",
        "balance_max_over_avg", "total_shuffle_bytes", "split_keys",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def csv_row(workload: Workload, agg: AggFn, run_result: RunResult,
            expected: dict) -> dict:
    per = run_result.bytes_per_worker
    slow = run_result.slowest_worker
    return {
        "workload": workload.name,
        "aggregate": agg.name,
        "strategy": run_result.strategy,
        "correct": results_equal(run_result.results, expected),
        "makespan": round(run_result.makespan, 2),
        "prescan_time": round(run_result.prescan_time, 2),
        "stage1_duration": round(run_result.stage1_duration, 2),
        "stage2_duration": round(run_result.stage2_duration, 2),
        "slowest_worker_time": round(slow.total_time, 2),
        "max_worker_bytes": max(per),
        "min_worker_bytes": min(per),
        "balance_max_over_avg": round(byte_balance(run_result), 3),
        "total_shuffle_bytes": sum(w.shuffle_bytes for w in run_result.workers),
        "split_keys": "|".join(run_result.split_keys),
    }
