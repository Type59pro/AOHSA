"""Checks for bounded quadratic fits and projected step feedback."""

import unittest

import numpy as np

from aohsa._local import _correct_step
from aohsa._search import Search
from aohsa.arms._hunt import Hunt
from aohsa.arms._polynomial import _bounded_minimum, bounded
from aohsa.arms._state import Counters


class ModelTests(unittest.TestCase):
    def state(self, n, objective, cap=30000):
        self.used = 0

        def measured(x):
            self.used += 1
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            return objective(x)

        return Search(measured, n, (np.zeros(n), np.ones(n)), cap, 42)

    def test_active_set(self):
        rng = np.random.default_rng(9876)
        for n in [1, 3, 8, 20, 40, 100]:
            for i in range(6):
                normal = rng.normal(size=(n, n))
                h = normal.T @ normal + np.eye(n) * 0.03
                target = rng.uniform(-0.49, 0.49, n)
                active = rng.choice(n, size=i * n // 5, replace=False)
                target[active] = rng.choice([-0.5, 0.5], size=len(active))
                gradient = np.zeros(n)
                gradient[active] = -target[active] * rng.uniform(1.0, 30.0, len(active))
                v = _bounded_minimum(h, gradient - h @ target)
                np.testing.assert_allclose(v, target + 0.5, atol=1e-10, rtol=0.0)

    def test_indefinite(self):
        with self.assertRaises(np.linalg.LinAlgError):
            _bounded_minimum(np.diag([-1.0, 2.0]), np.ones(2))

    def test_full_charge(self):
        n = 12
        target = np.linspace(-0.13, 1.2, n)
        s = self.state(n, lambda x: ((x - target) ** 2).sum())
        self.assertTrue(s.attempt(s.remaining, bounded))
        self.assertEqual(s.ne, (n + 1) * (n + 2) // 2 + 15)
        self.assertEqual(s.ne, self.used)
        np.testing.assert_allclose(s.x, target.clip(0, 1), atol=1.0e-10)

    def test_too_expensive(self):
        s = self.state(100, lambda x: x @ x, 2000)
        self.assertIsNone(s.attempt(s.remaining, bounded))
        self.assertEqual(self.used, 0)

    def test_reject_quartic(self):
        s = self.state(50, lambda x: (x @ x) ** 2)
        self.assertIsNone(s.attempt(s.remaining, bounded))
        self.assertEqual(self.used, 7)
        self.assertEqual(s.ne, 7)

    def test_nonfinite(self):
        s = self.state(40, lambda x: np.inf)
        self.assertIsNone(s.attempt(s.remaining, bounded))
        self.assertEqual(self.used, 7)

    def test_feedback(self):
        s = self.state(2, lambda x: np.sum((x - 0.7) ** 2))
        x = np.zeros(2)
        y = np.ones(2) * 0.2
        v = s.test(x)
        w = s.test(y)
        best, cost = _correct_step(s, x, v, np.full(2, -1.4), y, w)
        np.testing.assert_allclose(best, [0.7, 0.7], atol=1e-13)
        self.assertLess(cost, w)
        self.assertEqual(self.used, 3)

    def test_keep_accepted_trial(self):
        s = self.state(1, lambda x: 10.0)
        x = np.zeros(1)
        y = np.array([0.1])
        z, v = _correct_step(s, x, 1.0, np.array([-4.0]), y, 0.7)
        self.assertEqual(self.used, 1)
        self.assertEqual(v, 0.7)
        np.testing.assert_array_equal(z, y)

    def test_gate(self):
        s = self.state(100, lambda x: x @ x)
        h = Hunt(s, Counters())
        s.x = np.full(100, 0.5)
        s.steps = list(range(500))
        s.counts["roughness"] = 5
        s.axis_change = 0.1
        s.ne = 16499
        self.assertFalse(h._bound_handoff())
        s.ne += 1
        self.assertTrue(h._bound_handoff())
        s.axis_change = 0.75
        self.assertFalse(h._bound_handoff())
        s.axis_change = 0.1
        s.rough_search = True
        self.assertFalse(h._bound_handoff())
