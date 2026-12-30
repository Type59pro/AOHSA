"""Checks for the limited-budget direction fit and optional spacing search."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._search import Search, UnreliableModel
from aohsa.arms import _blocks, _chords, _partial, _valleys


class DirectionTests(unittest.TestCase):
    def state(self, n, fn, budget=30000):
        self.calls = 0

        def counted(x):
            self.calls += 1
            self.assertEqual(x.shape, (n,))
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            return fn(x)

        return Search(counted, n, (np.zeros(n), np.ones(n)), budget, 43)

    def test_center_on_independent_powers(self):
        target = np.linspace(0.24, 0.73, 8)
        s = self.state(8, lambda x: np.sum((x - target) ** 8))
        center, frame = _partial._center(s, s.eye)
        np.testing.assert_allclose(center, target, atol=1.0e-10)
        np.testing.assert_allclose(frame, s.eye, atol=1.0e-10)
        self.assertEqual(s.ne, self.calls)
        self.assertEqual(s.ne, 9 * s.n)

    def test_no_positive_leading_term(self):
        s = self.state(5, lambda x: -np.sum(x**8))
        with self.assertRaises(UnreliableModel):
            _partial._center(s, s.eye)

    def test_singular_rows_are_rejected_before_measurement(self):
        s = self.state(6, lambda x: x @ x)
        with self.assertRaises(UnreliableModel):
            _partial._predict(s, np.ones((6, 6)))
        self.assertEqual(self.calls, 0)

    def test_missing_evidence(self):
        s = self.state(50, lambda x: x @ x)
        with s.stage("chords"), patch.object(_blocks, "sparse_leading") as tile:
            s.attempt(10000, _partial.search)
            tile.assert_not_called()
        self.assertLessEqual(s.ne, 26)
        self.assertEqual(s.ne, s.counts["chords"])

    def test_reject_tiny_fragments_before_fit(self):
        s = self.state(10, lambda x: np.sum(x**8))
        with self.assertRaises(UnreliableModel):
            _partial._pivots(s, np.ones(10))
        self.assertEqual(s.ne, self.calls)

    def test_partial_does_not_run_when_projections_do_not_fit(self):
        s = self.state(50, lambda x: np.sum(x**8))
        s.test(np.full(50, 0.45))

        def evidence(s, r, *, center=None):
            self.assertIsNone(center)
            r.extend([0.0, 0.0])
            return 8

        with (
            patch.object(_chords, "_evidence", evidence),
            patch.object(_blocks, "sparse_leading", return_value=True),
            patch.object(_partial, "_pivots", return_value=np.split(np.arange(50), 2)),
            patch.object(_partial, "_axes") as axes,
        ):
            s.attempt(10000, _partial.search)
            axes.assert_not_called()
        self.assertEqual(s.ne, 1)

    def test_retry_does_not_overrun_a_small_reserve(self):
        s = self.state(4, lambda x: x @ x)
        groups = [np.array([0, 2]), np.array([1, 3])]
        with (
            patch.object(_blocks, "_groups", return_value=groups),
            patch.object(
                _blocks, "joint", side_effect=[UnreliableModel(), np.eye(2), np.eye(2)]
            ),
        ):
            result = s.attempt(39, _blocks.local_frame, np.full(4, 0.5))
        np.testing.assert_allclose(result, s.eye)
        self.assertEqual(s.ne, 39)

    def test_spacing_uses_no_evaluations_without_reserve(self):
        s = self.state(100, lambda x: x @ x)
        s.test(np.zeros(100))
        s.attempt(1389, _valleys.recheck_spacing, s.eye)
        self.assertEqual(s.ne, 1)

    def test_spacing_keeps_the_incumbent_and_charges_every_probe(self):
        s = self.state(100, lambda x: np.sum(1.0 - np.cos(22 * np.pi * (x - 0.5))))
        s.test(np.full(s.n, 0.5))
        with s.stage("terrain"):
            s.attempt(1548, _valleys.recheck_spacing, s.eye)
        self.assertEqual(s.best, 0.0)
        self.assertGreater(s.ne, 200)
        self.assertLessEqual(s.ne, 1549)
        self.assertEqual(s.ne, self.calls)
        self.assertEqual(s.ne - 1, s.counts["terrain"])
