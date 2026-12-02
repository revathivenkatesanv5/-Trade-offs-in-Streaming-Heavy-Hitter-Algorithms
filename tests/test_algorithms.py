"""Unit tests: every algorithm is checked against exact counting and its theoretical guarantee.

Run from the project folder:   python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms import (CountMin, ExactCounter, MisraGries, SpaceSaving,  # noqa: E402
                        budget_from_eps, make_algorithm)
from data_utils import zipf_stream  # noqa: E402
from evaluation.metrics import evaluate, precision_recall_f1  # noqa: E402


def small_stream(alpha=1.1, n=20_000, universe=2_000, seed=1):
    return zipf_stream(n, alpha, universe, seed).tolist()


class TestMisraGries(unittest.TestCase):
    def test_bound_and_no_overestimate(self):
        stream = small_stream()
        truth = Counter(stream)
        for k in (10, 50, 200):
            alg = MisraGries(k)
            for x in stream:
                alg.update(x)
            self.assertLessEqual(len(alg.counts), k - 1)
            for item, f in truth.items():
                err = f - alg.estimate(item)
                self.assertGreaterEqual(err, 0)                      # never overestimates
                self.assertLessEqual(err, len(stream) / k)           # error <= N/k

    def test_frequent_items_are_kept(self):
        stream = [1] * 600 + list(range(100, 400)) + [1] * 100
        alg = MisraGries(10)
        for x in stream:
            alg.update(x)
        self.assertIn(1, alg.counts)


class TestSpaceSaving(unittest.TestCase):
    def test_bound_and_no_underestimate_of_monitored(self):
        stream = small_stream()
        truth = Counter(stream)
        n = len(stream)
        for k in (10, 50, 200):
            alg = SpaceSaving(k)
            for x in stream:
                alg.update(x)
            self.assertEqual(len(alg.counts), k)
            self.assertEqual(sum(alg.counts.values()), n)           # counters always sum to N
            for item, est in alg.counts.items():
                self.assertGreaterEqual(est, truth[item])           # monitored: overestimate
                self.assertLessEqual(est - truth[item], n / k)
            for item, f in truth.items():                           # heavy items are monitored
                if f > n / k:
                    self.assertIn(item, alg.counts)

    def test_heap_has_one_entry_per_monitored_item(self):
        alg = SpaceSaving(20)
        for x in small_stream():
            alg.update(x)
        self.assertEqual(sorted(i for _, i in alg.heap), sorted(alg.counts))
        self.assertTrue(all(s <= alg.counts[i] for s, i in alg.heap))


class TestCountMin(unittest.TestCase):
    def test_never_underestimates_and_error_bound(self):
        stream = small_stream()
        truth = Counter(stream)
        n = len(stream)
        eps, delta = 0.01, 0.01
        alg = CountMin.from_eps_delta(eps, delta, seed=3, track=False)
        for x in stream:
            alg.update(x)
        over = [alg.estimate(i) - f for i, f in truth.items()]
        self.assertGreaterEqual(min(over), 0)
        self.assertLess(np.mean(np.array(over) > eps * n), 0.05)  # far below delta in practice

    def test_conservative_update_is_never_worse(self):
        stream = small_stream()
        truth = Counter(stream)
        std = CountMin(200, 4, seed=5, track=False)
        cu = CountMin(200, 4, seed=5, conservative=True, track=False)
        for x in stream:
            std.update(x)
            cu.update(x)
        for item, f in truth.items():
            self.assertGreaterEqual(cu.estimate(item), f)
            self.assertLessEqual(cu.estimate(item), std.estimate(item))

    def test_hash_parameters_valid(self):
        alg = CountMin(100, 5, seed=1)
        for a, b in alg.ab:
            self.assertTrue(1 <= a < (1 << 61) - 1)
            self.assertTrue(0 <= b < (1 << 61) - 1)

    def test_heavy_hitter_candidates(self):
        stream = small_stream()
        alg = CountMin.from_eps_delta(0.002, 0.01, seed=2, phi=0.01)
        for x in stream:
            alg.update(x)
        truth = Counter(stream)
        true_hh = {i for i, f in truth.items() if f >= 0.01 * len(stream)}
        self.assertTrue(true_hh <= set(alg.heavy_hitters(0.01)))   # full recall (never underestimates)
        self.assertLessEqual(len(alg.cand), alg.cap)


class TestFactoryAndMetrics(unittest.TestCase):
    def test_equal_memory_budget(self):
        budget = budget_from_eps(0.001)
        for name in ("MG", "SS", "CM", "CM-CU"):
            alg = make_algorithm(name, budget=budget)
            self.assertLessEqual(alg.memory_bytes(), budget)
            self.assertGreater(alg.memory_bytes(), budget * 0.99)

    def test_exact_counter_and_evaluate(self):
        stream = zipf_stream(30_000, 1.2, 3_000, 4)
        counts = np.bincount(stream)
        alg = ExactCounter()
        for x in stream.tolist():
            alg.update(x)
        m, diff = evaluate(alg, counts, 0.005, np.random.default_rng(0))
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["recall"], 1.0)
        self.assertEqual(int(np.abs(diff).max()), 0)

    def test_precision_recall(self):
        self.assertEqual(precision_recall_f1({1, 2}, {2, 3})[:2], (0.5, 0.5))
        self.assertEqual(precision_recall_f1(set(), set()), (1.0, 1.0, 1.0))

    def test_zipf_is_reproducible(self):
        a = zipf_stream(1000, 1.0, 100, 7)
        b = zipf_stream(1000, 1.0, 100, 7)
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
