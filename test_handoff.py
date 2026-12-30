"""Tests for the local budget reserve and feasible finite differences."""

import unittest

import numpy as np

from aohsa import _local
from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _chords, _groups, _hunt
from aohsa.arms._state import Counters


class HandoffTests(unittest.TestCase):
    def state(self, n, fn, cap=30000):
        self.calls = []

        def objective(x):
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            self.calls.append(x)
            return fn(x)

        return Search(objective, n, (np.zeros(n), np.ones(n)), cap, 23)

    def test_mixed_gradient(self):
        w = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        s = self.state(6, lambda p: np.sum(w * (p - 0.36) ** 2))
        x = np.array([0.0, 1.0, 0.85, 0.13, 0.9999999, 1e-6])
        value = s.test(x)
        slope, metric = _local._local_gradient(s, x, value, 2e-8, True, 0.001)
        np.testing.assert_allclose(slope, 2 * w * (x - 0.36), atol=1.0e-9)
        np.testing.assert_allclose(np.diag(metric), 0.5 / w, rtol=2.0e-7)
        self.assertEqual(s.ne, 13)
        self.assertEqual(len(self.calls), s.ne)

    def test_release_uses_age_and_margin(self):
        locked = np.array([True, True, True, False])
        age = np.array([0, 6, 0, 0])
        scale = np.array([1.0, 2.0, 0.4, 0.0])
        _local._release(locked, age, scale)
        self.assertEqual(locked.tolist(), [True, False, True, False])
        self.assertEqual(age.tolist(), [1, 0, 1, 0])
        _local._release(locked, age, scale)
        self.assertEqual(locked.tolist(), [True, False, False, False])

    def test_symmetric_lines_reuse_center(self):
        s = self.state(20, lambda x: np.sum((x - 0.42) ** 8))
        center = s.test(np.full(20, 0.5))
        self.assertEqual(_chords._evidence(s, center=center), 8)
        self.assertEqual(s.ne, 25)
        self.assertEqual(sum(np.all(x == 0.5) for x in self.calls), 1)

    def test_failed_screen(self):
        s = self.state(20, lambda x: np.sum((x - 0.4) ** 2))
        value = s.test(np.full(20, 0.5))
        self.assertFalse(_chords._evidence(s, center=value))
        self.assertEqual(s.ne, 13)
        self.assertEqual(len(self.calls), 13)

    def test_handoff_conditions(self):
        s = self.state(50, lambda x: x @ x)
        s.population = Population(s, 30)
        h = _hunt.Hunt(s, Counters())
        s.counts["roughness"] = 5
        s.x = np.r_[np.ones(10), np.full(40, 0.5)]
        s.steps = list(range(500))
        s.ne = 23999
        self.assertFalse(h._bound_handoff())
        s.ne += 1
        self.assertTrue(h._bound_handoff())
        s.rough_search = True
        self.assertFalse(h._bound_handoff())
        s.rough_search = False
        s.x[0] = 0.8
        self.assertFalse(h._bound_handoff())

    def test_truncated_gradient_still_counts_every_trial(self):
        s = self.state(40, lambda x: np.sum((x - 0.7) ** 2), 61)
        s.test(np.zeros(40))
        s.attempt(60, _local.bfgs, economical=True, diagonal=0.01)
        self.assertEqual(len(self.calls), s.ne)
        self.assertEqual(s.ne, 61)

    def test_projected_box_solution(self):
        n = 44
        target = np.linspace(-0.3, 1.3, n)
        s = self.state(n, lambda x: np.sum((x - target) ** 2), 5000)
        s.test(np.linspace(0, 1, n))
        s.bound_handoff = True
        _groups._finish(s)
        self.assertEqual(s.ne, len(self.calls))
        self.assertEqual(s.ne, sum(s.counts.values()) + 1)
        np.testing.assert_allclose(s.x, target.clip(0, 1), atol=1e-6)
