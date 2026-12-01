"""Input record, deterministic hashing, and the simulation cost model.

The simulation is *deterministic*: aggregate math is executed for real so
semantic correctness is testable, while wall time is represented by a cost
model driven by the bytes each worker actually receives.

Time model (abstract cost units; the scale is arbitrary, only ratios matter):
  - every input record processed costs CPU_RECORD_COST,
  - every received byte (input records or shuffled partial states) costs
    NET_BYTE_COST,
  - a pre-scan pass (used by the skew-aware strategies) costs half-rate CPU
    per record, since it only updates counters,
  - barriers (end of each stage) add a fixed sync cost paid once per stage.

A pipeline stage's duration is the max over workers of that worker's load;
the full makespan is the sum of stage durations.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

# ---- cost-model constants --------------------------------------------------
KEY_BYTES = 12          # serialized key width (e.g. "hot_a" padded class)
VALUE_BYTES = 8         # numeric value width
SEQ_BYTES = 8           # sequence/timestamp width
RECORD_BYTES = KEY_BYTES + VALUE_BYTES + SEQ_BYTES

CPU_RECORD_COST = 1.0          # cost to fold one record into an aggregate
PRESCAN_RECORD_COST = 0.5      # cost to count one record in a pre-scan
NET_BYTE_COST = 0.02           # network/deserialization cost per byte
BARRIER_COST = 200.0           # stage-barrier sync, paid once per stage


@dataclass(frozen=True)
class Record:
    key: str
    value: float
    seq: int  # global arrival order; used by first/last_value

    @property
    def size(self) -> int:
        return RECORD_BYTES


def stable_hash(text: str) -> int:
    """Deterministic 128-bit hash, independent of PYTHONHASHSEED."""
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest, 16)


def route_worker(key: str, num_workers: int) -> int:
    """Engine's default key -> worker assignment (hash partitioning)."""
    return stable_hash(key) % num_workers
