"""Check the restart scheduler and evaluation ledger."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _restart
from aohsa.arms._state import Counters


class TestRoughRestarts(unittest.TestCase):
    def state(self, n=24, size=30, rounds=1000):
        seen = []

        def fn(x):
            seen.append(x.copy())
            return np.dot(x, x)

        s = Search(fn, n, [(0.0, 1.0)] * n, size * rounds, 10)
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s, Counters(), seen

    def check_cost(self, s, c, seen):
        self.assertEqual(s.ne, len(seen))
        self.assertEqual(sum(s.counts.values()), s.ne)
        self.assertEqual(sum(s.arm_counts), s.counts.get("population", 0))
        self.assertEqual(sum(s.starts), sum(s.arm_counts))
        self.assertEqual(len(s.round_best), s.ne // s.population.size)
        self.assertEqual(c.visits[1], len(s.starts))
        self.assertEqual(c.visits[1], c.resets[1])
        x = np.asarray(seen)
        self.assertTrue(np.all((x >= 0) & (x <= 1)))
        self.assertAlmostEqual(s.best, np.min(np.sum(x * x, axis=1)), places=10)

    def test_scale_invariant_voting(self):
        g = np.ones((3, 10))
        matrices = np.zeros((3, 10, 10))
        matrices[0] = np.eye(10)
        self.assertFalse(_restart.irregular(matrices, g, 0.1))
        matrices[2] = np.eye(10)
        for factor in (1e-9, 1.0, 1e7):
            self.assertTrue(_restart.irregular(matrices * factor, g * factor, 0.1))
        self.assertFalse(_restart.irregular(matrices, g, 0.001))
        self.assertFalse(_restart.irregular(matrices * 0, g * 0, 1.0))

    def test_no_cost_when_ineligible(self):
        s, c, x = self.state(n=10)
        h = SimpleNamespace(s=s, counters=c, irregular=False)
        _restart.after_fit(h)
        self.assertEqual(s.ne, 30)
        h.irregular = True
        with s.allowance(90):
            _restart.after_fit(h)
        self.assertEqual(s.ne, 30)
        self.check_cost(s, c, x)

    def test_rejected_probe_counts(self):
        s, c, x = self.state(n=10)
        _restart.after_fit(SimpleNamespace(s=s, counters=c, irregular=True))
        self.assertFalse(s.rough_search)
        self.assertEqual(s.counts["roughness"], 5)
        self.check_cost(s, c, x)

    def test_short_and_long_reserve(self):
        for size, rounds in ((30, 1000), (100, 3000)):
            s, c, x = self.state(size=size, rounds=rounds)
            with s.allowance(5600), s.stage("model"), s.numerics():
                _restart.launch(s, c)
                self.assertGreaterEqual(
                    s.remaining, int(5600 * (0.06 if size == 30 else 0.10))
                )
            self.assertGreater(sum(s.arm_counts), 0)
            self.check_cost(s, c, x)

    def test_empty_and_partial_visit(self):
        s, c, x = self.state()
        _restart._visit(s, c, 29, 0.12, 0.78)
        self.assertEqual(30, s.ne)
        _restart._visit(s, c, 79, 0.12, 0.78)
        self.assertEqual(109, s.ne)
        self.assertEqual(s.population.size, 30)
        self.check_cost(s, c, x)

    def test_compact_admission(self):
        s, c, x = self.state(n=10)
        with patch.object(_restart, "rough", return_value=True), s.allowance(4200):
            _restart.after_fit(SimpleNamespace(s=s, counters=c, irregular=True))
            self.assertGreaterEqual(s.remaining, 420)
        self.assertEqual(s.best, np.min(s.population.costs))
        self.assertGreater(c.visits[1], 0)
        self.check_cost(s, c, x)
