"""Run the skew-mutation / out-of-order experiment matrix.

Compares the three strategies on correctness, per-worker delivered bytes and
simulated slowest time, for mergeable aggregates (hot key may be split) and
non-mergeable aggregates (hot key must stay whole).

Usage:
    python -m experiments.run_experiments [--workers 4] [--records 80000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skew_agg.aggregates import get_aggregate, reference_result
from skew_agg.engine import run
from skew_agg.report import (
    STRATEGIES,
    STRATEGY_LABEL,
    byte_balance,
    csv_row,
    describe_plans,
    results_equal,
    worker_byte_lines,
    write_summary_csv,
)
from skew_agg.workload import build_workload

# (workload kind, aggregate under test)
SCENARIOS = [
    ("uniform", "sum"),
    ("skew", "sum"),
    ("skew", "avg"),
    ("skew", "median"),       # non-mergeable: hot key cannot be split
    ("skew", "first_value"),  # non-mergeable + order-sensitive
    ("skew_mutate", "sum"),
    ("out_of_order", "sum"),
    ("out_of_order", "last_value"),
]


def _heading(text: str) -> str:
    return "\n" + "=" * 78 + f"\n{text}\n" + "=" * 78


def run_scenario(kind: str, agg_name: str, num_workers: int,
                 n_records: int, rows: list[dict]) -> None:
    agg = get_aggregate(agg_name)
    workload = build_workload(kind, n_records=n_records)
    expected = reference_result(workload.records, agg)

    print(_heading(
        f"workload={workload.name} ({workload.description}) | "
        f"agg={agg.name} [mergeable={agg.mergeable}] | "
        f"workers={num_workers} | rows={n_records:,}"
    ))
    print("top key counts:",
          dict(workload.key_counts.most_common(4)))

    all_runs = {}
    for strategy in STRATEGIES:
        result = run(strategy, workload.records, agg, num_workers)
        all_runs[strategy] = result
        correct = results_equal(result.results, expected)
        rows.append(csv_row(workload, agg, result, expected))

        print(f"\n--- strategy: {STRATEGY_LABEL[strategy]} ({strategy}) ---")
        print(f"correct vs single-thread reference : {correct}")
        print(f"makespan (cost units)               : {result.makespan:,.1f}")
        print(f"  pre-scan {result.prescan_time:,.1f} | "
              f"stage1 {result.stage1_duration:,.1f} | "
              f"stage2 {result.stage2_duration:,.1f}")
        slow = result.slowest_worker
        print(f"slowest worker                      : w{slow.worker_id} "
              f"({slow.total_time:,.1f} units, {slow.total_bytes:,} B)")
        print(f"byte balance max/avg                 : {byte_balance(result):.3f}x")
        for line in worker_byte_lines(result):
            print(line)
        for line in describe_plans(result):
            print(line)

    # speedup summary against baseline
    base = all_runs["baseline"].makespan
    print("\nspeedup vs baseline:")
    for strategy in STRATEGIES:
        ms = all_runs[strategy].makespan
        print(f"  {strategy:<12} makespan {ms:>10,.1f}  "
              f"speedup {base / ms:>5.2f}x")

    # epoch view for the mutating workload: which worker absorbs the hot key
    if workload.name == "skew_mutate":
        print("\nepoch view (bytes delivered per worker, per epoch):")
        for epoch, (start, end) in enumerate(workload.epochs):
            slice_ = workload.records[start:end]
            print(f"  epoch {epoch} rows {start}..{end}:")
            for strategy in STRATEGIES:
                r = run(strategy, slice_, agg, num_workers)
                per = ", ".join(f"w{i}={b:,}B"
                                for i, b in enumerate(r.bytes_per_worker))
                print(f"    {strategy:<12} {per}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--records", type=int, default=80_000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "results" / "summary.csv",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for kind, agg_name in SCENARIOS:
        run_scenario(kind, agg_name, args.workers, args.records, rows)

    write_summary_csv(rows, args.out)
    print(_heading(f"wrote {len(rows)} rows to {args.out}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
