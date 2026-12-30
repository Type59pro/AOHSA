"""Check early rejection, exact cost reuse and restart centers."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _groups, _multiscale, _restart
from aohsa.arms._covariance import Covariance
from aohsa.arms._state import Counters


class TestTransfer(unittest.TestCase):
    def new(self, objective, n=30):
        s = Search(objective, n, [(0.0, 1.0)] * n, 30000, 93)
        with s.stage("initialization"):
            s.population = Population(s, 30)
        s.round_best = [s.best]
        return s

    def test_threshold_and_ledger(self):
        for d, cost in [(23, 5), (24, 4), (50, 4)]:
            s = self.new(lambda v: v @ v, d)
            self.assertEqual(_groups._probe(s), cost)
            self.assertFalse(s.rough_search)
            self.assertFalse(s.spread_restarts)
            self.assertEqual(s.ne, sum(s.counts.values()))
            self.assertEqual(s.ne, 30 + cost)

    def test_center_is_fixed_before_better_neighbor(self):
        s = self.new(lambda v: v[0])
        center, value = s.x.copy(), s.best
        direction = np.arange(-2, 3)[:, None] * np.ones((1, s.n))
        with s.stage("roughness"):
            data = _multiscale._difference(s, center, direction, 1e-7, center=value)
        self.assertLess(s.best, value)
        self.assertLess(data[0], 1e-14)
        self.assertEqual(s.counts["roughness"], 4)
        self.assertEqual(s.ne, sum(s.counts.values()))

    def test_cross_direction_and_clipping(self):
        for boundary, expected in [(False, 9), (True, 10)]:
            s = self.new(lambda v: v[0])
            if boundary:
                s.test(np.zeros(s.n))
            saved = s.batch
            seen = []

            def sample(points, seen=seen, saved=saved):
                seen.extend(points)
                if np.all(abs(points - 0.5) < 1e-4):
                    t = (points[:, 0] - 0.5) / (1e-5 * np.cos(0.53))
                    saved(points)
                    return t + 3e-4 * abs(t)
                return saved(points)

            s.batch = sample
            self.assertEqual(_groups._probe(s), expected)
            self.assertFalse(s.rough_search)
            self.assertEqual(len(seen), expected)
            self.assertTrue(np.all((np.array(seen) >= 0) & (np.array(seen) <= 1)))

    def test_only_spread_while_center_survives(self):
        s = self.new(lambda v: abs(v[0] - 0.5))
        self.assertEqual(_groups._probe(s), 10)
        self.assertTrue(s.spread_restarts)
        self.assertEqual(s.best, 0.0)
        result = []

        def capture(arm, state, _):
            result.append(arm.center.copy())

        with patch.object(Covariance, "__call__", capture):
            _restart._visit(s, Counters(), 300, 0.12, 0.75)
            self.assertTrue(np.all(s.x == 0.5))
            self.assertFalse(np.all(result[0] == 0.5))
            s.x = np.full(s.n, 0.33)
            _restart._visit(s, Counters(), 300, 0.12, 0.75)
            np.testing.assert_array_equal(result[1], s.x)

    def test_nonfinite_prefix(self):
        s = self.new(lambda v: np.nan)
        self.assertEqual(_groups._probe(s), 4)
        self.assertFalse(s.rough_search)
        self.assertFalse(s.spread_restarts)

    def test_steep_slope_does_not_hide_a_changing_curvature(self):
        # Almost linear to the first four points. The next one exposes a jump.
        calls = []
        s = self.new(lambda v: v[0])
        fn = s.batch

        def sample(points):
            start = len(calls)
            calls.extend(points)
            fn(points)
            if start < 5:
                return np.array([0.0, 1.0, 2.0, 3.0000005, 4.15])[start:len(calls)]
            return np.array([0.0, 1.0, 2.0, 1.0, 0.0])

        s.batch = sample
        self.assertEqual(_groups._probe(s), 10)
        self.assertTrue(s.rough_search)
        self.assertEqual(s.ne, sum(s.counts.values()))
