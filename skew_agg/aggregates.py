"""Aggregate functions and the mergeability classification that decides
whether a hot key may be split across workers.

Mergeability (the exact rule used by the planner):

  An aggregate is *mergeable* iff it admits a bounded-size, associative
  partial state: shard workers can each produce a fixed-size partial state
  whose pairwise combination yields the exact full-key result
  (combine(combine(a, b), c) == combine(a, combine(b, c))).

  - sum / count / min / max / avg : mergeable.  Exact partial states exist
    (avg keeps (sum, count); min/max are associative).  Hot keys can be split.
  - median / first_value / last_value : *not* mergeable under this rule.
    median needs the full multiset (an exact bounded, associative combine of
    two groups' medians does not exist); first/last_value need a single
    global arrival order, which independent shards cannot combine without
    retaining every row.  Such keys must stay on one worker to preserve
    semantics -- exactly the "cannot split" path the task asks for.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .record import Record


class MergeNotSupported(Exception):
    """Raised when an aggregate refuses to combine two partial states."""


@dataclass(frozen=True)
class AggFn:
    name: str
    # Mergeable == hot key may be salted / repartitioned.
    mergeable: bool
    seed: Callable[[], Any]
    add: Callable[[Any, Record], Any]
    merge: Callable[[Any, Any], Any]
    finalize: Callable[[Any], Any]
    # Size (bytes) of a serialized partial state. Bounded for mergeable
    # aggregates; non-mergeable states retain all values and grow with rows.
    state_size: Callable[[Any], int]

    def __str__(self) -> str:  # pragma: no cover - trivial
        tag = "mergeable" if self.mergeable else "NON-mergeable"
        return f"{self.name}({tag})"


# --------------------------------------------------------------------------- #
# mergeable aggregates
# --------------------------------------------------------------------------- #
def _sum_state_size(_: Any) -> int:
    return 8


def _count_state_size(_: Any) -> int:
    return 8


def _minmax_state_size(_: Any) -> int:
    return 8


def _avg_state_size(_: Any) -> int:
    return 16


def _avg_merge(a: list, b: list) -> list:
    return [a[0] + b[0], a[1] + b[1]]


def _avg_finalize(state: list) -> float:
    return state[0] / state[1]


# --------------------------------------------------------------------------- #
# non-mergeable aggregates (bounded associative combine does not exist)
# --------------------------------------------------------------------------- #
def _list_state_size(state: list) -> int:
    # value(8) + sequence number(8) per retained row
    return 16 * len(state)


def _median_merge(a: list, b: list) -> list:
    raise MergeNotSupported(
        "median: two groups' value lists cannot be combined into a bounded "
        "partial state; exact median requires all rows on one worker"
    )


def _median_finalize(state: list) -> float:
    return statistics.median(v for v, _ in state)


def _first_merge(a: list, b: list) -> list:
    raise MergeNotSupported(
        "first_value: shards each have their own local arrival order; a "
        "global-first cannot be combined from bounded shard states"
    )


def _first_finalize(state: list) -> float:
    # state holds (value, seq); earliest sequence wins
    return min(state, key=lambda item: item[1])[0]


def _last_merge(a: list, b: list) -> list:
    raise MergeNotSupported(
        "last_value: shards each have their own local arrival order; a "
        "global-last cannot be combined from bounded shard states"
    )


def _last_finalize(state: list) -> float:
    return max(state, key=lambda item: item[1])[0]


def _build() -> dict[str, AggFn]:
    return {
        "sum": AggFn(
            name="sum", mergeable=True,
            seed=lambda: 0.0,
            add=lambda s, r: s + r.value,
            merge=lambda a, b: a + b,
            finalize=lambda s: s,
            state_size=_sum_state_size,
        ),
        "count": AggFn(
            name="count", mergeable=True,
            seed=lambda: 0,
            add=lambda s, r: s + 1,
            merge=lambda a, b: a + b,
            finalize=lambda s: s,
            state_size=_count_state_size,
        ),
        "min": AggFn(
            name="min", mergeable=True,
            seed=lambda: float("inf"),
            add=lambda s, r: min(s, r.value),
            merge=lambda a, b: min(a, b),
            finalize=lambda s: s,
            state_size=_minmax_state_size,
        ),
        "max": AggFn(
            name="max", mergeable=True,
            seed=lambda: float("-inf"),
            add=lambda s, r: max(s, r.value),
            merge=lambda a, b: max(a, b),
            finalize=lambda s: s,
            state_size=_minmax_state_size,
        ),
        "avg": AggFn(
            name="avg", mergeable=True,
            seed=lambda: [0.0, 0],
            add=lambda s, r: [s[0] + r.value, s[1] + 1],
            merge=_avg_merge,
            finalize=_avg_finalize,
            state_size=_avg_state_size,
        ),
        "median": AggFn(
            name="median", mergeable=False,
            seed=list,
            add=lambda s, r: s + [(r.value, r.seq)],
            merge=_median_merge,
            finalize=_median_finalize,
            state_size=_list_state_size,
        ),
        "first_value": AggFn(
            name="first_value", mergeable=False,
            seed=list,
            add=lambda s, r: s + [(r.value, r.seq)],
            merge=_first_merge,
            finalize=_first_finalize,
            state_size=_list_state_size,
        ),
        "last_value": AggFn(
            name="last_value", mergeable=False,
            seed=list,
            add=lambda s, r: s + [(r.value, r.seq)],
            merge=_last_merge,
            finalize=_last_finalize,
            state_size=_list_state_size,
        ),
    }


AGGREGATES: dict[str, AggFn] = _build()


def get_aggregate(name: str) -> AggFn:
    try:
        return AGGREGATES[name]
    except KeyError as exc:  # pragma: no cover - user-facing guard
        raise ValueError(
            f"unknown aggregate {name!r}; choose from {sorted(AGGREGATES)}"
        ) from exc


def reference_result(records: Iterable[Record], agg: AggFn) -> dict[str, Any]:
    """Single-threaded ground truth: every key aggregated on one thread in
    original arrival order."""
    states: dict[str, Any] = {}
    for rec in records:
        state = states.get(rec.key)
        if state is None:
            state = agg.seed()
        states[rec.key] = agg.add(state, rec)
    return {key: agg.finalize(state) for key, state in states.items()}
