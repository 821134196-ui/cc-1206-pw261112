"""Skew detection and per-key execution plans.

The planner encodes the central rule of the task:

    if the key is hot AND the aggregate is mergeable  -> split the key
    if the key is hot but the aggregate is NOT        -> keep it whole on one
                                                         worker (semantics)
    cold keys                                          -> default hash route

Three strategies differ only in *how* a splittable hot key is cut:
  baseline    : never split; the hot key lands on its hash worker
  salt        : fixed temporary salting into SALTS_PER_WORKER * W shards,
                each shard emits a partial state that a stage-2 final worker
                merges (extra shuffle of partial states)
  repartition : pre-scan measures the key histogram once, then the hot key is
                cut into exactly W balanced shards whose final owner still
                follows the engine's hash route, so only W partial states move
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .aggregates import AggFn
from .record import route_worker

SALTS_PER_WORKER = 2


@dataclass(frozen=True)
class KeyPlan:
    key: str
    hot: bool
    mergeable: bool
    action: str  # "hash" | "whole_hot" | "salt" | "repartition"
    shard_workers: tuple[int, ...] = field(default_factory=tuple)
    final_worker: int = -1

    @property
    def split(self) -> bool:
        return self.action in ("salt", "repartition")


def detect_hot_keys(counts: dict[str, int], num_workers: int,
                    skew_factor: float) -> set[str]:
    """A key is hot when its row count exceeds the per-worker fair share by
    skew_factor (default 1.2x)."""
    total = sum(counts.values())
    if total == 0:
        return set()
    threshold = (total / num_workers) * skew_factor
    return {key for key, n in counts.items() if n > threshold}


def _balanced_counts(total: int, parts: int) -> list[int]:
    base, rem = divmod(total, parts)
    return [base + (1 if i < rem else 0) for i in range(parts)]


def make_plans(strategy: str, counts: dict[str, int], agg: AggFn,
               num_workers: int, skew_factor: float = 1.1) -> dict[str, KeyPlan]:
    if strategy not in ("baseline", "salt", "repartition"):
        raise ValueError(f"unknown strategy: {strategy!r}")

    hot_keys = (detect_hot_keys(counts, num_workers, skew_factor)
                if strategy != "baseline" else set())
    plans: dict[str, KeyPlan] = {}

    for key in counts:
        owner = route_worker(key, num_workers)
        if key not in hot_keys:
            plans[key] = KeyPlan(key, False, agg.mergeable, "hash",
                                 final_worker=owner)
            continue

        if not agg.mergeable:
            # Cannot split without breaking semantics: preserve the aggregate
            # by routing every row of this key to its single hash owner.
            plans[key] = KeyPlan(key, True, False, "whole_hot",
                                 final_worker=owner)
            continue

        if strategy == "salt":
            n_shards = SALTS_PER_WORKER * num_workers
            shards = tuple(i % num_workers for i in range(n_shards))
            plans[key] = KeyPlan(key, True, True, "salt",
                                 shard_workers=shards, final_worker=owner)
        else:  # repartition: exactly W balanced shards
            shards = tuple(range(num_workers))
            plans[key] = KeyPlan(key, True, True, "repartition",
                                 shard_workers=shards, final_worker=owner)

    return plans


def hot_key_row_share(plan: KeyPlan, key_count: int) -> list[int]:
    """Rows of one key assigned to each shard worker (balanced split)."""
    if not plan.split:
        return [key_count]
    return _balanced_counts(key_count, len(plan.shard_workers))


def greedy_hot_assignments(records, plans: dict[str, KeyPlan],
                           num_workers: int) -> dict[str, list[int]]:
    """Load-aware shard assignment for the repartition strategy.

    The pre-scan histogram lets us place every hot-key row on the currently
    least-loaded worker, compensating for cold-key hash noise. Returns, for
    each split hot key, the per-row worker target in arrival order.
    """
    # baseline load each worker already carries from whole/hash keys
    load = [0] * num_workers
    hot_counts = Counter(r.key for r in records
                         if plans[r.key].action == "repartition")
    for rec in records:
        plan = plans[rec.key]
        if plan.action != "repartition":
            load[plan.final_worker] += 1

    assignments: dict[str, list[int]] = {}
    for key, total in hot_counts.items():
        targets: list[int] = []
        for _ in range(total):
            worker = min(range(num_workers), key=lambda w: load[w])
            targets.append(worker)
            load[worker] += 1
        assignments[key] = targets
    return assignments
