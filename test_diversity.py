"""Budget and routing checks for the two independent restart strategies."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _escape, _groups, _restart
from aohsa.arms._covariance import Covariance
from aohsa.arms._state import Counters


class TestDiversity(unittest.TestCase):
    def state(self, fn, n=30, size=30, turns=1000):
        s = Search(fn, n, [(0.0, 1.0)] * n, size * turns, 112)
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s, Counters()

    def assert_ledger(self, s):
        self.assertEqual(sum(s.counts.values()), s.ne)
        self.assertEqual(sum(s.starts), sum(s.arm_counts))
        self.assertEqual(sum(s.starts), s.counts.get("population", 0))
        self.assertEqual(len(s.round_best), s.ne // s.population.size)
        self.assertLessEqual(s.ne, s.budget)

    def test_radial_center_retained(self):
        s, c = self.state(lambda x: np.linalg.norm(x - 0.5))
        self.assertEqual(_groups._probe(s), 10)
        self.assertTrue(s.spread_restarts)
        self.assertTrue(s.radial_probe)
        with s.stage("model"):
            s.attempt(5300, _restart.launch, c)
        self.assertEqual(s.best, 0.0)
        self.assertTrue(np.all(s.x == 0.5))
        self.assert_ledger(s)

    def test_avoid_radial_scan_on_asymmetric_well(self):
        s, c = self.state(lambda x: np.linalg.norm(x - 0.5) + 0.1 * (x[0] - 0.5))
        _groups._probe(s)
        self.assertTrue(s.spread_restarts)
        self.assertFalse(s.radial_probe)
        with patch.object(_escape, "_shells") as check, s.stage("model"):
            s.attempt(4400, _restart.launch, c)
            check.assert_not_called()
        self.assertGreater(c.resets[1], 0)
        self.assert_ledger(s)

    def test_farthest_candidate(self):
        s, _ = self.state(lambda x: x @ x)
        p = np.random.default_rng()
        p.bit_generator.state = s.rng.bit_generator.state
        history = [np.full(s.n, x) for x in (0.15, 0.33, 0.75)]
        choices = p.uniform(0.08, 0.92, (10, s.n))
        selected = max(
            choices, key=lambda a: min(np.linalg.norm(a - b) for b in history + [s.x])
        )
        np.testing.assert_array_equal(_escape._distant(s, history), selected)

    def test_small_visit_budget(self):
        s, c = self.state(lambda x: x @ x)
        for op in (_restart.retry, _escape.disperse):
            with s.stage("model"):
                s.attempt(
                    19 * s.population.size,
                    op,
                    c,
                    *([170] if op is _restart.retry else []),
                )
            self.assertEqual(s.ne, 30)
        self.assert_ledger(s)

    def test_retry_does_not_use_fast_learning(self):
        s, c = self.state(lambda x: x @ x, size=100, turns=3000)
        with patch.object(Covariance, "accelerate") as fast, s.stage("model"):
            s.attempt(4900, _restart.retry, c, 170)
            fast.assert_not_called()
        self.assertEqual(c.visits[1], 1)
        self.assertEqual(s.ne, 5000)
        self.assert_ledger(s)

    def test_retry_only_after_unconfirmed_extended_measurement(self):
        for calls, active, expected in [
            (4, False, 0),
            (5, False, 0),
            (9, False, 1),
            (10, True, 0),
        ]:
            s, c = self.state(lambda x: x @ x)
            with s.stage("population"):
                s.batch(np.ones((300, s.n)))
                s.starts.append(300)
                s.arm_counts[0] += 300
            with s.stage("roughness"):
                s.batch(np.ones((calls, s.n)))
                s.rough_search = active
            with (
                patch.object(_restart, "retry") as retry,
                patch.object(_restart, "launch"),
                patch.object(_groups.Hunt, "run"),
                patch.object(_groups, "_finish"),
            ):
                _groups._run(s, c, explore=True)
                self.assertEqual(retry.call_count, expected)
            self.assert_ledger(s)

    def test_reserve_and_dimensional_minimum(self):
        for n, size, turns, expected in [
            (30, 30, 1000, 170),
            (50, 30, 1000, 170),
            (100, 30, 1000, 0),
            (100, 100, 3000, 300),
        ]:
            s, c = self.state(lambda x: x @ x, n, size, turns)
            s.ne = s.budget // 4
            s.counts["roughness"] = 9
            seen = []

            def record(state, counters, batches, seen=seen):
                self.assertGreaterEqual(
                    state.remaining, state.population.size * batches
                )
                self.assertGreaterEqual(
                    state.budget - state.ne - state.remaining,
                    2 * state.n * (state.n + 1),
                )
                seen.append(batches)

            with (
                patch.object(_restart, "retry", record),
                patch.object(_groups.Hunt, "run"),
                patch.object(_groups, "_finish"),
            ):
                _groups._run(s, c, explore=True)
            self.assertEqual(seen, [expected] if expected else [])
