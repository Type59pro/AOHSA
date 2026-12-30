"""Independent checks for the shared fit, valley checks and local updates."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._local import _local_gradient, bfgs
from aohsa._search import Search, UnreliableModel
from aohsa.arms import _blocks, _partial, _valleys


class AdaptiveFitTests(unittest.TestCase):
    def state(self, n, objective, budget=10000):
        self.visited = []

        def counted(x):
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue(((0 <= x) & (x <= 1)).all())
            self.visited.append(x.copy())
            return objective(x)

        return Search(counted, n, [(0.0, 1.0)] * n, budget, 156)

    def test_center_and_shared_evaluations(self):
        target = np.linspace(0.2, 0.72, 6)
        s = self.state(6, lambda x: 3.0 + np.sum((x - target) ** 8))
        groups = np.split(np.arange(6), 2)
        with patch.object(_partial, "_descend"):
            fixed, terms, weak = _partial._shared_fit(s, s.eye, groups)
        np.testing.assert_allclose(fixed, s.eye, atol=1e-8)
        np.testing.assert_allclose(terms[0], target, atol=1e-8)
        self.assertFalse(weak)
        self.assertEqual(s.ne, 11 * s.n + 2 + 7 * sum(len(g) ** 2 for g in groups))
        self.assertEqual(s.ne, len(self.visited))

    def test_remeasure_leaves_other_blocks_intact(self):
        s = self.state(5, lambda x: np.sum((x - 0.3) ** 8))
        basis = s.eye.copy()
        basis[3:] = basis[[4, 3]]
        rows = _partial._refine(s, basis, [np.arange(3)])
        np.testing.assert_array_equal(rows[3:], basis[3:])

    def test_nonfinite_shared_sample_is_rejected(self):
        s = self.state(4, lambda x: np.inf)
        with self.assertRaises(UnreliableModel):
            _partial._shared_fit(s, s.eye, [np.arange(4)])
        self.assertEqual(s.ne, len(self.visited))

    def test_cap_stops_shared_fit_inside_block(self):
        s = self.state(6, lambda x: np.sum(x**8), budget=80)
        with s.stage("chords"):
            self.assertIsNone(
                s.attempt(s.remaining, _partial._shared_fit, s.eye, [np.arange(6)])
            )
        self.assertEqual(s.ne, 80)
        self.assertEqual(s.counts["chords"], len(self.visited))

    def test_exterior_anchor_is_moved_before_scatter(self):
        s = self.state(6, lambda x: x @ x)
        exterior = np.array([-1.0, 2.0] * 3)
        _blocks.local_frame(s, exterior, interior=True)
        self.assertTrue(
            np.all((np.array(self.visited) > 0) & (np.array(self.visited) < 1))
        )
        self.assertEqual(s.ne, len(self.visited))
        np.testing.assert_array_equal(exterior, [-1.0, 2.0] * 3)

    def test_only_isolated_skew_is_rechecked(self):
        s = self.state(16, lambda x: (x[3] - 0.5) ** 3)
        with patch.object(_valleys, "_scan", return_value=(np.array([]), 0.1)) as scan:
            _valleys._check_skew(
                s, np.full(s.n, 0.5), s.eye, np.ones(s.n), np.zeros(s.n)
            )
            self.assertEqual(scan.call_count, 1)
            np.testing.assert_array_equal(scan.call_args.args[2], s.eye[3])
        self.assertEqual(s.ne, 2 * s.n)

    def test_interior_diagonal_uses_two_samples_per_axis(self):
        scale = np.arange(1.0, 6.0)
        s = self.state(5, lambda x: 0.5 * scale @ x**2)
        x = np.full(5, 0.4)
        value = s.test(x)
        grad, inv = _local_gradient(s, x, value, 1.0e-8, True)
        self.assertEqual(s.ne, 11)
        np.testing.assert_allclose(grad, scale * x, atol=1e-8)
        np.testing.assert_allclose(inv, np.diag(1 / scale), atol=1e-5)

    def test_inward_gradient_at_bounds_and_exhaustion(self):
        s = self.state(4, lambda x: x @ x, budget=9)
        x = np.array([0.0, 1.0, 1.0, 0.0])
        grad, inv = _local_gradient(s, x, s.test(x), 1.0e-8, True)
        self.assertIsNone(inv)
        self.assertEqual(s.ne, 5)
        np.testing.assert_allclose(grad, 2 * x, atol=1e-7)
        s.attempt(4, bfgs, economical=True)
        self.assertEqual(s.ne, len(self.visited))
        self.assertEqual(s.remaining, 0)
