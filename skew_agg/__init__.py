"""Parallel aggregation under key skew: mergeability-aware hot-key splitting."""
from .aggregates import AGGREGATES, get_aggregate, reference_result
from .engine import RunResult, WorkerStats, run
from .planner import detect_hot_keys, make_plans
from .record import RECORD_BYTES, Record
from .workload import Workload, build_workload

__all__ = [
    "AGGREGATES",
    "get_aggregate",
    "reference_result",
    "run",
    "RunResult",
    "WorkerStats",
    "make_plans",
    "detect_hot_keys",
    "Record",
    "RECORD_BYTES",
    "Workload",
    "build_workload",
]
