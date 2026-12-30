"""Check diagnostic budgets, gate fallback and accelerated covariance restarts."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _groups, _multiscale
from aohsa.arms._covariance import Covariance
from aohsa.arms._state import Counters


class TestDirections(unittest.TestCase):
    def new(self, n=30, size=30, rounds=3000):
        s = Search(lambda x: x @ x, n, [(0.0, 1.0)] * n, size * rounds, 107)
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s, Counters()

    def test_confirm_only_with_irregular_second_direction(self):
        s, _ = self.new(n=10)
        x = s.x.copy()

        def sample(points):
            z = np.arange(-2.0, 3.0)
            if np.allclose(points[2], 0.5):
                return z + 0.0003 * abs(z)
            np.testing.assert_allclose(points[2], x)
            self.assertTrue(np.all((points >= 0) & (points <= 1)))
            return abs(z)

        s.batch = sample
        self.assertTrue(_multiscale.rough(s))
        s.batch = lambda u: sample(u) if np.allclose(u[2], 0.5) else np.arange(5.0)
        self.assertFalse(_multiscale.rough(s))

    def test_nonfinite_rejects(self):
        s, _ = self.new()
        s.batch = lambda points: np.full(len(points), np.inf)
        self.assertFalse(_multiscale.rough(s))

    def test_scanning_does_not_split_parent_admission(self):
        s, c = self.new()

        # Exercise the full allowance deterministically without early stagnation.
        def run(arm, search):
            search.batch(np.full((search.remaining, search.n), 0.55))

        with (
            patch.object(Covariance, "resume", run),
            patch.object(s.population, "admit", wraps=s.population.admit) as admit,
        ):
            arm = _groups._opening(s, c)
            _groups._opening(s, c, False, arm)
            self.assertEqual(admit.call_count, 2)
        self.assertEqual(s.counts["roughness"], 4)
        self.assertEqual(c.visits[1], 2)
        self.assertEqual(c.opening, int(0.24 * (s.budget - 30) / 30) * 30)
        self.assertEqual(s.ne, sum(s.counts.values()))
        self.assertEqual(sum(s.starts), s.counts["population"])
        self.assertEqual(s.ne // 30, len(s.round_best))

    def test_accepted_probe_returns_opening_budget(self):
        s, c = self.new()

        def probe(t):
            t.batch(np.full((10, t.n), 0.5))
            return True

        def run(arm, search):
            search.batch(np.full((search.remaining, search.n), 0.55))

        with (
            patch.object(_multiscale, "rough", probe),
            patch.object(Covariance, "resume", run),
        ):
            arm = _groups._opening(s, c)
            _groups._opening(s, c, False, arm)
        self.assertTrue(s.rough_search)
        self.assertEqual(c.opening, int(0.02 * (s.budget - 30) / 30) * 30)
        self.assertEqual(s.ne, sum(s.counts.values()))
        self.assertEqual(s.counts["roughness"], 10)

    def test_restore_sampling_spectrum(self):
        s, _ = self.new()
        arm = Covariance()
        arm._initialize(s)
        arm.accelerate(1000)
        self.assertLessEqual(arm.cm, 0.26)
        arm.matrix[0, 0] = -2.0
        start = s.ne
        s.attempt(1, arm, None)
        self.assertEqual(s.ne - start, 1)
        self.assertGreater(np.linalg.eigvalsh(arm.matrix)[0], 0.0)
        self.assertTrue(np.all(np.isfinite(arm.matrix)))
