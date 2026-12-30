"""Model validation, scaling, prepaid classification and evaluation counts."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._search import Search, UnreliableModel
from aohsa.arms import _partial, _surface


class RecoveryTests(unittest.TestCase):
    def state(self, n, objective, cap=18000):
        self.calls = 0

        def measured(x):
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            self.calls += 1
            return objective(x)

        return Search(measured, n, (np.zeros(n), np.ones(n)), cap, 12)

    def test_zero_node_is_shared_across_blocks(self):
        n = 8
        s = self.state(n, lambda x: np.sum((x - 0.25) ** 8))
        gs = np.split(np.arange(n), 2)
        out = _partial._refine(s, s.eye, gs)
        np.testing.assert_allclose(out, s.eye, atol=2.0e-12)
        self.assertEqual(s.ne, 7 * 40 + n + 1)
        self.assertEqual(s.ne, self.calls)

    def test_second_weak_block_gets_its_own_history(self):
        n = 6
        s = self.state(n, lambda x: x @ x)
        weak = np.array([[1.0, 0.0, 0.0], [0.997, 0.1, 0.0], [0.0, 0.0, 1.0]])
        with patch.object(
            _partial, "joint", side_effect=[weak, np.eye(3), weak, np.eye(3)]
        ):
            out = _partial._axes(s, np.split(np.arange(n), 2), 9)
        np.testing.assert_allclose(out, s.eye)
        self.assertEqual(s.ne, 9 * 19 + 2 * 10)
        self.assertEqual(self.calls, s.ne)

    def test_fractional_fit_validated_on_an_independent_design(self):
        n = 8
        target = np.linspace(0.36, 0.67, n)

        def model(x):
            y = x - target
            q = y @ y
            return 3.5 * (q + 0.3 * abs(q + 0.13 * y[0]) ** 0.32) + 17.0

        s = self.state(n, model)
        self.assertTrue(_surface.ridge(s))
        np.testing.assert_allclose(s.x, target, atol=5.0e-9)
        self.assertEqual(self.calls, s.ne)
        self.assertGreaterEqual(s.ne, 4 * (1 + n + n * (n + 1) // 2) + 2 * n + 1)

    def test_fractional_fit_keeps_reserve(self):
        s = self.state(8, lambda x: x @ x, 200)
        self.assertFalse(_surface.ridge(s))
        self.assertEqual(s.ne, 0)

    def test_constant_samples_are_rejected(self):
        s = self.state(7, lambda x: 1.0)
        self.assertFalse(_surface.ridge(s))
        self.assertEqual(s.ne, 4 * 36)

    def test_bad_axis_model_cannot_skip_positive_curvature(self):
        s = self.state(6, lambda x: np.sum((x - 0.5) ** 2))
        with self.assertRaises(UnreliableModel):
            _partial._center(s, s.eye, coefficients=True)
        self.assertEqual(s.ne, 54)

    def test_repeated_generalized_eigenvalues_need_two_distinct_outliers(self):
        n = 7
        s = self.state(n, lambda x: x @ x)
        h = np.tile(s.eye, (3, 1, 1))
        g = np.ones((3, n))
        args = (g, np.arange(3.0), 1.25e-5)
        self.assertIsNone(_surface.screen(s, h, *args))
        h[np.arange(3), np.arange(3), np.arange(3)] = 0.55
        self.assertEqual(_surface.screen(s, h, *args), "ridge")
        self.assertEqual(s.ne, 0)

    def test_invalid_or_flat_evidence_never_starts_a_search(self):
        s = self.state(7, lambda x: x @ x)
        h = np.zeros((3, 7, 7))
        args = (np.ones((3, 7)), np.zeros(3), 1.25e-5)
        self.assertIsNone(_surface.screen(s, h, *args))
        h[0, 1, 1] = np.inf
        self.assertIsNone(_surface.screen(s, h, *args))
        self.assertEqual(self.calls, 0)

    def test_no_mirror_search_under_a_small_allowance(self):
        s = self.state(10, lambda x: x @ x, 1000)
        s.attempt(1000, _surface.follow, "mirror")
        self.assertEqual(self.calls, 0)
