"""Regression tests for the group fit and its limits."""

import unittest

import numpy as np

from aohsa._search import Search
from aohsa.arms import _cusp
from aohsa.arms._forage import _axis


class TestGroupModel(unittest.TestCase):
    def test_mixed_quadratic_cusp(self):
        center = np.array([0.21, 0.68, 0.72, 0.3])
        calls = []

        def loss(x):
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            z = x - center
            a = z @ [1.1, 0.5, -0.3, 0.7]
            q = z @ z + (z @ [0.2, 0.7, 0.65, 0.1]) ** 2
            calls.append(
                100.0 + q + np.sqrt(abs(a + 0.18 * q + (z[1] + 0.5 * z[3]) ** 4))
            )
            return calls[-1]

        state = Search(loss, 4, [(0.0, 1.0)] * 4, 1200, 123)
        state.test(np.full(4, 0.5))
        self.assertTrue(state.attempt(state.remaining, _cusp.estimate))
        state.attempt(state.remaining, _cusp.refine)
        self.assertEqual(state.ne, len(calls))
        self.assertEqual(min(calls), state.best)
        self.assertLess(state.best - 100.0, 1.0e-8)
        np.testing.assert_allclose(state.point, center, atol=2.0e-6)

    def test_insufficient_budget(self):
        state = Search(lambda x: x @ x, 7, [(0.0, 1.0)] * 7, 100, 4)
        self.assertFalse(state.attempt(100, _cusp.estimate))
        self.assertEqual(state.ne, 0)

    def test_rank_deficient_quadratic(self):
        state = Search(lambda x: x @ x, 5, [(0.0, 1.0)] * 5, 700, 4)
        self.assertFalse(state.attempt(700, _cusp.estimate))
        self.assertLessEqual(state.ne, 700)

    def test_passive_line(self):
        for loss, positive in [
            (lambda x: abs(x[0] - 0.22) + abs(x[0] - 0.65), True),
            (lambda x: x @ x, False),
        ]:
            samples = []
            for enabled in (False, True):
                state = Search(loss, 32, [(0.0, 1.0)] * 32, 512, 4)
                state.pending_slice = enabled
                state.attempt(512, _axis, 0)
                samples.append((state.ne, state.best))
                self.assertEqual(state.linear_slice, enabled and positive)
            self.assertEqual(samples[0], samples[1])
