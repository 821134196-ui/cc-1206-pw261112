"""Parallel-aggregation simulation engine.

It executes the aggregate arithmetic for real (so every strategy's output is
verifiable against single-threaded ground truth) and accounts, per worker:
  - input bytes from the stream,
  - shuffle bytes from stage-1 partial states,
  - CPU cost and the resulting stage wall time under the cost model.

Strategies:
  baseline    : one-stage hash partitioning; a hot key's whole load hits one
                worker and stalls the pipeline
  salt        : two stages; mergeable hot keys are temporarily salted into
                fixed shards, partially aggregated, then merged on the final
                owner (the pre-scan + extra shuffle are priced in)
  repartition : two stages; the pre-scan histogram drives an exactly balanced
                W-way split of mergeable hot keys, keeping the engine's hash
                ownership and shrinking the partial-state shuffle
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .aggregates import AggFn
from .planner import KeyPlan, greedy_hot_assignments, make_plans
from .record import (
    BARRIER_COST,
    CPU_RECORD_COST,
    NET_BYTE_COST,
    PRESCAN_RECORD_COST,
    RECORD_BYTES,
    Record,
)


@dataclass
class WorkerStats:
    worker_id: int
    input_bytes: int = 0
    shuffle_bytes: int = 0
    input_records: int = 0
    partial_states: int = 0
    stage1_time: float = 0.0
    stage2_time: float = 0.0

    @property
    def total_bytes(self) -> int:
        return self.input_bytes + self.shuffle_bytes

    @property
    def total_time(self) -> float:
        return self.stage1_time + self.stage2_time


@dataclass
class RunResult:
    strategy: str
    makespan: float
    prescan_time: float
    stage1_duration: float
    stage2_duration: float
    workers: list[WorkerStats]
    results: dict
    plans: dict[str, KeyPlan]
    split_keys: list[str] = field(default_factory=list)

    @property
    def bytes_per_worker(self) -> list[int]:
        return [w.total_bytes for w in self.workers]

    @property
    def slowest_worker(self) -> WorkerStats:
        return max(self.workers, key=lambda w: w.total_time)


def run(strategy: str, records: list[Record], agg: AggFn,
        num_workers: int, skew_factor: float = 1.1) -> RunResult:
    counts = Counter(r.key for r in records)
    plans = make_plans(strategy, counts, agg, num_workers, skew_factor)
    workers = [WorkerStats(worker_id=i) for i in range(num_workers)]

    # repartition uses the pre-scan histogram for a load-aware assignment;
    # salt keeps its blind fixed-modulo sharding
    greedy = (greedy_hot_assignments(records, plans, num_workers)
              if strategy == "repartition" else None)
    greedy_cursor: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------ #
    # optional pre-scan: the skew-aware strategies pay a counting pass
    # ------------------------------------------------------------------ #
    prescan_time = 0.0
    if strategy in ("salt", "repartition"):
        per_worker, rem = divmod(len(records), num_workers)
        longest_prescan = per_worker + (1 if rem else 0)
        prescan_time = (
            longest_prescan * (PRESCAN_RECORD_COST + RECORD_BYTES * NET_BYTE_COST)
            + BARRIER_COST
        )

    # ------------------------------------------------------------------ #
    # stage 1: local aggregation
    # ------------------------------------------------------------------ #
    # states keyed by (owner_key, shard_id); shard_id == -1 means "whole key"
    states: dict[tuple[str, int], object] = {}

    for rec in records:
        plan = plans[rec.key]
        if plan.action in ("hash", "whole_hot"):
            worker = plan.final_worker
            state_key = (rec.key, -1)
        elif plan.action == "salt":
            shard_id = rec.seq % len(plan.shard_workers)
            worker = plan.shard_workers[shard_id]
            state_key = (rec.key, shard_id)
        else:  # repartition: pre-scan-driven, load-aware shard placement
            cursor = greedy_cursor[rec.key]
            worker = greedy[rec.key][cursor]
            greedy_cursor[rec.key] = cursor + 1
            shard_id = worker
            state_key = (rec.key, shard_id)

        state = states.get(state_key)
        if state is None:
            state = agg.seed()
        states[state_key] = agg.add(state, rec)

        stats = workers[worker]
        stats.input_bytes += RECORD_BYTES
        stats.input_records += 1
        stats.stage1_time += CPU_RECORD_COST + RECORD_BYTES * NET_BYTE_COST

    stage1_duration = prescan_time + max(w.stage1_time for w in workers) + BARRIER_COST

    # ------------------------------------------------------------------ #
    # stage 2: shuffle partial states to the final owner and merge
    # ------------------------------------------------------------------ #
    merged: dict[str, object] = {}
    two_phase = strategy in ("salt", "repartition")
    for (owner_key, shard_id), partial in states.items():
        plan = plans[owner_key]
        owner = plan.final_worker
        local_finalize = plan.action in ("hash", "whole_hot")
        # Two-phase strategies physically shuffle only *split* partial
        # states; whole/hash keys (including non-mergeable hot keys that
        # cannot be split) finalize in place on their owning worker.
        if two_phase and not local_finalize:
            payload = agg.state_size(partial)
            workers[owner].shuffle_bytes += payload
            workers[owner].partial_states += 1
            workers[owner].stage2_time += payload * NET_BYTE_COST

        current = merged.get(owner_key)
        if current is None:
            merged[owner_key] = partial
        else:
            merged[owner_key] = agg.merge(current, partial)
            if two_phase and not local_finalize:
                # one combine per additional partial state
                workers[owner].stage2_time += CPU_RECORD_COST

    stage2_duration = (
        max((w.stage2_time for w in workers), default=0.0) + BARRIER_COST
        if two_phase
        else 0.0
    )

    results = {key: agg.finalize(state) for key, state in merged.items()}
    makespan = stage1_duration + stage2_duration
    split_keys = sorted(k for k, p in plans.items() if p.split)

    return RunResult(
        strategy=strategy,
        makespan=makespan,
        prescan_time=prescan_time,
        stage1_duration=stage1_duration,
        stage2_duration=stage2_duration,
        workers=workers,
        results=results,
        plans=plans,
        split_keys=split_keys,
    )
