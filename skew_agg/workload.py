"""Deterministic workloads: uniform, skew mutation, and out-of-order input."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from .record import Record


@dataclass(frozen=True)
class Workload:
    name: str
    description: str
    records: list[Record]
    # Epoch boundaries as half-open slices; a skew mutation flips the hot key
    # between epochs. A single-epoch workload has one (0, n) slice.
    epochs: list[tuple[int, int]]

    def epoch_records(self, index: int) -> list[Record]:
        start, end = self.epochs[index]
        return self.records[start:end]

    @property
    def key_counts(self) -> Counter:
        return Counter(r.key for r in self.records)


def _values(rng: random.Random, n: int) -> list[float]:
    return [rng.random() * 1000.0 for _ in range(n)]


def _make_records(keys: list[str], values: list[float], seqs: list[int]) -> list[Record]:
    return [Record(key=k, value=v, seq=s) for k, v, s in zip(keys, values, seqs)]


def _uniform_keys(rng: random.Random, n: int, key_universe: list[str]) -> list[str]:
    return [rng.choice(key_universe) for _ in range(n)]


def _skewed_epoch_keys(
    rng: random.Random, n: int, key_universe: list[str], hot_key: str, hot_frac: float
) -> list[str]:
    keys: list[str] = []
    cold = [k for k in key_universe if k != hot_key]
    n_hot = round(n * hot_frac)
    keys.extend(hot_key for _ in range(n_hot))
    keys.extend(rng.choice(cold) for _ in range(n - n_hot))
    rng.shuffle(keys)
    return keys


def build_workload(
    kind: str,
    n_records: int = 80_000,
    n_keys: int = 100,
    seed: int = 42,
) -> Workload:
    """Return a deterministic workload.

    kind:
      uniform      - even key distribution, no skew
      skew         - one permanent hot key (~60% of traffic)
      skew_mutate  - hot key flips from hot_a to hot_b at the epoch boundary
      out_of_order - skewed stream whose arrival order is scrambled
    """
    rng = random.Random(seed)
    key_universe = [f"k_{i:03d}" for i in range(n_keys)]
    hot_a, hot_b = "hot_a", "hot_b"
    universe_hot = key_universe + [hot_a, hot_b]
    seqs = list(range(n_records))

    if kind == "uniform":
        keys = _uniform_keys(rng, n_records, key_universe)
        vals = _values(rng, n_records)
        return Workload(kind, "uniform key distribution, no skew",
                        _make_records(keys, vals, seqs), [(0, n_records)])

    if kind == "skew":
        keys = _skewed_epoch_keys(rng, n_records, universe_hot, hot_a, 0.60)
        vals = _values(rng, n_records)
        return Workload(kind, "single permanent hot key (~60% of rows)",
                        _make_records(keys, vals, seqs), [(0, n_records)])

    if kind == "skew_mutate":
        half = n_records // 2
        keys_1 = _skewed_epoch_keys(rng, half, universe_hot, hot_a, 0.60)
        keys_2 = _skewed_epoch_keys(
            rng, n_records - half, universe_hot, hot_b, 0.60
        )
        keys = keys_1 + keys_2
        vals = _values(rng, n_records)
        return Workload(
            kind,
            "hot key mutates at the midpoint: hot_a -> hot_b",
            _make_records(keys, vals, seqs),
            [(0, half), (half, n_records)],
        )

    if kind == "out_of_order":
        keys = _skewed_epoch_keys(rng, n_records, universe_hot, hot_a, 0.60)
        vals = _values(rng, n_records)
        records = _make_records(keys, vals, seqs)
        # Scramble arrival order; seq keeps the original event ordering so
        # order-sensitive aggregates can be checked against shuffled arrival.
        rng.shuffle(records)
        return Workload(
            kind,
            "skewed input with scrambled arrival (out-of-order) rows",
            records,
            [(0, n_records)],
        )

    raise ValueError(f"unknown workload kind: {kind!r}")
