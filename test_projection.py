"""Numerical and accounting tests for the R4 candidate."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._local import bfgs, unit
from aohsa._search import Search, UnreliableModel
from aohsa.arms import _partial, _valleys


class ProjectionTests(unittest.TestCase):
    def state(self, n, objective, cap=200):
        self.points = []

        def counted(point):
            self.assertTrue(np.all((point >= 0) & (point <= 1)))
            self.points.append(point)
            return objective(point)

        return Search(counted, n, [(0.0, 1.0)] * n, cap, 17)

    def test_measured_powers_are_separated_without_extra_probes(self):
        s = self.state(3, lambda x: x @ x)
        true = unit(
            np.array([[1.0, 0.27, 0.0], [0.15, 1.0, 0.14], [0.35, 0.0, 1.0]]), axis=1
        )
        base = np.diag([0.35, 0.48, 0.39])
        measured = ((base @ true.T) ** 7 * np.array([9.0, 7.0, 6.0])) @ true
        observed = unit(measured, axis=1)
        self.assertGreater(np.max(abs(observed - true)), 1e-5)
        recovered = s.attempt(15, _partial._demix, base, measured, observed)
        np.testing.assert_allclose(recovered, true, atol=1e-9)
        self.assertEqual(s.ne, 0)
        self.assertEqual(self.points, [])

    def test_ambiguous_axes_fall_back(self):
        s = self.state(3, lambda x: x @ x)
        with self.assertRaises(UnreliableModel):
            _partial._demix(s, np.ones((3, 3)), s.eye, s.eye)
        self.assertEqual(s.ne, 0)

    def test_projected_step_skips_outward_coordinates(self):
        s = self.state(8, lambda x: x[0] + (1 - x[1]) + sum((x[2:] - 0.73) ** 2))
        s.test(np.array([0.0, 1.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]))
        before = s.best
        s.attempt(72, bfgs, economical=True)
        self.assertLess(s.best, before)
        np.testing.assert_array_equal(s.x[:2], [0.0, 1.0])
        self.assertEqual(s.ne, len(self.points))
        # Only the initial gradient may test the two blocked directions.
        self.assertTrue(all(x[0] == 0.0 and x[1] == 1.0 for x in self.points[9:]))
        self.assertLessEqual(s.ne, 73)

    def test_stationary_corner_does_not_spend_unused_iterations(self):
        s = self.state(10, lambda x: sum(x))
        s.test(np.zeros(10))
        s.attempt(80, bfgs, economical=True)
        self.assertEqual(s.ne, 11)
        self.assertEqual(s.best, 0.0)

    def test_periodic_refresh_revisits_blocked_axes(self):
        n = 28
        scale = np.geomspace(1.0, 1000.0, n - 1)
        s = self.state(n, lambda x: x[0] + sum(scale * (x[1:] - 0.4) ** 2), 900)
        s.test(np.r_[0.0, np.full(n - 1, 0.7)])
        s.attempt(560, bfgs, economical=True)
        self.assertGreaterEqual(sum(x[0] > 0 for x in self.points), 2)
        self.assertEqual(s.ne, len(self.points))
        self.assertLessEqual(s.ne, 561)

    def test_compact_pass_has_one_scan_per_direction(self):
        s = self.state(8, lambda x: x @ x, 400)
        s.test(np.full(8, 0.6))
        with patch.object(_valleys, "_scan", wraps=_valleys._scan) as scan:
            _valleys.wide(s, s.eye, single=True)
        self.assertEqual(scan.call_count, 8)
        self.assertLessEqual(s.ne, 1 + 35 * s.n)
        self.assertEqual(s.ne, len(self.points))
