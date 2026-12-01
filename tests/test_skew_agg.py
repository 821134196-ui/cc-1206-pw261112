"""Correctness and accounting tests for the skew-aware aggregation engine."""
import math
import unittest

from skew_agg.aggregates import (
    MergeNotSupported,
    get_aggregate,
    reference_result,
)
from skew_agg.engine import run
from skew_agg.planner import detect_hot_keys, make_plans
from skew_agg.record import RECORD_BYTES, Record
from skew_agg.workload import build_workload

W = 4
N = 20_000
STRATEGIES = ("baseline", "salt", "repartition")


def _all_equal_to_reference(kind, agg_name):
    agg = get_aggregate(agg_name)
    wl = build_workload(kind, n_records=N)
    expected = reference_result(wl.records, agg)
    out = {}
    for strategy in STRATEGIES:
        res = run(strategy, wl.records, agg, W)
        out[strategy] = res
        assert res.results.keys() == expected.keys()
        for key in expected:
            a, b = res.results[key], expected[key]
            if isinstance(a, float):
                # sharded sums change floating-point accumulation order
                assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7), (
                    strategy, key, a, b)
            else:
                assert a == b, (strategy, key, a, b)
    return out


class TestAggregateMergeability(unittest.TestCase):
    def test_mergeable_flags(self):
        for name in ("sum", "count", "min", "max", "avg"):
            self.assertTrue(get_aggregate(name).mergeable, name)
        for name in ("median", "first_value", "last_value"):
            self.assertFalse(get_aggregate(name).mergeable, name)

    def test_non_mergeable_refuses_combine(self):
        for name in ("median", "first_value", "last_value"):
            agg = get_aggregate(name)
            with self.assertRaises(MergeNotSupported):
                agg.merge(agg.seed(), agg.seed())

    def test_mergeable_partials_are_associative(self):
        agg = get_aggregate("sum")
        r = [Record("k", float(i), i) for i in range(1, 7)]
        left = agg.add(agg.add(agg.seed(), r[0]), r[1])
        right = agg.add(agg.add(agg.seed(), r[2]), r[3])
        rest = agg.add(agg.add(agg.seed(), r[4]), r[5])
        a = agg.merge(agg.merge(left, right), rest)
        b = agg.merge(left, agg.merge(right, rest))
        self.assertEqual(agg.finalize(a), agg.finalize(b))
        self.assertEqual(agg.finalize(a), 21.0)


class TestCorrectnessAcrossStrategies(unittest.TestCase):
    def test_mergeable_skew_all_strategies_match_reference(self):
        for kind in ("uniform", "skew", "skew_mutate", "out_of_order"):
            with self.subTest(kind=kind):
                _all_equal_to_reference(kind, "sum")

    def test_avg_and_extremes(self):
        for name in ("avg", "min", "max", "count"):
            with self.subTest(agg=name):
                _all_equal_to_reference("skew", name)

    def test_non_mergeable_median_preserved(self):
        out = _all_equal_to_reference("skew", "median")
        # planner must refuse to split the hot key on every strategy
        for strategy, res in out.items():
            self.assertEqual(res.split_keys, [], strategy)
            hot_plan = res.plans["hot_a"]
            if strategy == "baseline":
                # baseline performs no skew detection at all
                self.assertEqual(hot_plan.action, "hash")
            else:
                self.assertTrue(hot_plan.hot)
                self.assertEqual(hot_plan.action, "whole_hot")

    def test_out_of_order_first_value_preserves_arrival_order(self):
        # out-of-order workload keeps seq = original event order; first_value
        # must return the globally earliest event regardless of scramble
        agg = get_aggregate("first_value")
        wl = build_workload("out_of_order", n_records=N)
        expected = reference_result(wl.records, agg)
        for strategy in STRATEGIES:
            res = run(strategy, wl.records, agg, W)
            self.assertEqual(res.results, expected, strategy)
            self.assertEqual(res.split_keys, [])

    def test_out_of_order_last_value(self):
        agg = get_aggregate("last_value")
        wl = build_workload("out_of_order", n_records=N)
        expected = reference_result(wl.records, agg)
        for strategy in STRATEGIES:
            res = run(strategy, wl.records, agg, W)
            self.assertEqual(res.results, expected, strategy)


class TestPlanner(unittest.TestCase):
    def test_detect_hot_keys(self):
        counts = {"hot": 10_000, **{f"c{i}": 50 for i in range(100)}}
        hot = detect_hot_keys(counts, W, skew_factor=1.5)
        self.assertEqual(hot, {"hot"})

    def test_mergeable_hot_key_is_split(self):
        agg = get_aggregate("sum")
        counts = {"hot": 10_000, "cold": 10}
        salt = make_plans("salt", counts, agg, W)
        self.assertEqual(salt["hot"].action, "salt")
        self.assertEqual(len(salt["hot"].shard_workers), 2 * W)
        rep = make_plans("repartition", counts, agg, W)
        self.assertEqual(rep["hot"].action, "repartition")
        self.assertEqual(len(rep["hot"].shard_workers), W)

    def test_non_mergeable_hot_key_kept_whole_even_in_skew_strategies(self):
        agg = get_aggregate("median")
        counts = {"hot": 10_000, "cold": 10}
        for strategy in ("salt", "repartition"):
            plans = make_plans(strategy, counts, agg, W)
            self.assertEqual(plans["hot"].action, "whole_hot")
            self.assertFalse(plans["hot"].split)

    def test_baseline_never_splits(self):
        agg = get_aggregate("sum")
        counts = {"hot": 10_000}
        plans = make_plans("baseline", counts, agg, W)
        self.assertEqual(plans["hot"].action, "hash")


class TestByteAccounting(unittest.TestCase):
    def test_input_bytes_conserved(self):
        wl = build_workload("skew", n_records=N)
        agg = get_aggregate("sum")
        for strategy in STRATEGIES:
            res = run(strategy, wl.records, agg, W)
            total_in = sum(w.input_bytes for w in res.workers)
            self.assertEqual(total_in, N * RECORD_BYTES, strategy)
            self.assertEqual(
                sum(w.input_records for w in res.workers), N, strategy
            )

    def test_baseline_has_no_shuffle(self):
        wl = build_workload("skew", n_records=N)
        res = run("baseline", wl.records, get_aggregate("sum"), W)
        self.assertEqual(sum(w.shuffle_bytes for w in res.workers), 0)
        self.assertEqual(res.stage2_duration, 0.0)

    def test_skewed_baseline_imbalanced_splitting_rebalances(self):
        wl = build_workload("skew", n_records=N)
        agg = get_aggregate("sum")
        base = run("baseline", wl.records, agg, W)
        salt = run("salt", wl.records, agg, W)
        rep = run("repartition", wl.records, agg, W)

        def input_imbalance(res):
            per = [w.input_bytes for w in res.workers]
            return max(per) / (sum(per) / len(per))

        self.assertGreater(input_imbalance(base), 2.0)
        # splitting strictly improves input balance; repartition is tightest
        self.assertLess(input_imbalance(salt), input_imbalance(base))
        self.assertLess(input_imbalance(rep), input_imbalance(salt))

    def test_non_mergeable_hot_key_stays_imbalanced(self):
        wl = build_workload("skew", n_records=N)
        agg = get_aggregate("median")
        for strategy in STRATEGIES:
            res = run(strategy, wl.records, agg, W)
            hot_owner = res.plans["hot_a"].final_worker
            hot_rows = sum(
                w.input_records for w in res.workers
                if w.worker_id == hot_owner
            )
            # the hot worker absorbs essentially all ~60% hot rows
            self.assertGreater(hot_rows, int(0.55 * N), strategy)


class TestSkewMutation(unittest.TestCase):
    def test_mutation_correctness_and_epoch_migration(self):
        agg = get_aggregate("sum")
        wl = build_workload("skew_mutate", n_records=N)
        expected = reference_result(wl.records, agg)
        for strategy in STRATEGIES:
            res = run(strategy, wl.records, agg, W)
            for key, val in expected.items():
                self.assertTrue(
                    math.isclose(res.results[key], val, rel_tol=1e-9,
                                 abs_tol=1e-7)
                )
        # epoch 0 hot key hot_a, epoch 1 hot key hot_b
        e0, e1 = wl.epoch_records(0), wl.epoch_records(1)
        r0 = run("repartition", e0, agg, W)
        r1 = run("repartition", e1, agg, W)
        self.assertEqual(r0.split_keys, ["hot_a"])
        self.assertEqual(r1.split_keys, ["hot_b"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
