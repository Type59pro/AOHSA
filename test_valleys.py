"""Check the compact frame, fallback paths, and evaluation accounting."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search, UnreliableModel
from aohsa.arms import _groups, _terrain, _valleys
from aohsa.arms._state import Counters


class TestValleys(unittest.TestCase):
    def make(self, n, f, size=30):
        self.calls = 0

        def checked(x):
            self.assertTrue(np.all((0 <= x) & (x <= 1)))
            self.calls += 1
            return f(x)

        s = Search(
            checked,
            n,
            (np.zeros(n), np.ones(n)),
            size * (1000 if size == 30 else 3000),
            75,
        )
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s

    def verify(self, s):
        self.assertEqual(s.ne, self.calls)
        self.assertEqual(sum(s.counts.values()), s.ne)
        self.assertEqual(len(s.round_best), s.ne // s.population.size)
        self.assertLessEqual(s.ne, s.budget)
        self.assertTrue(np.all(np.diff(s.round_best) <= 0))

    def test_mixed_terms_and_cost(self):
        u = np.arange(1.0, 7.0)
        H = np.outer(u, u) + np.diag(u)
        s = self.make(6, lambda x: 0.5 * x @ H @ x)
        h = 1.0e-3
        with s.stage("terrain"):
            est = _valleys._one_sided(s, np.linspace(0.0, 1.0, 6), h)
        np.testing.assert_allclose(est / (h * h), H, atol=2.0e-6)
        self.assertEqual(s.counts["terrain"], 28)
        self.verify(s)

    def test_bad_stencil(self):
        s = self.make(5, lambda x: float("nan"))
        with s.stage("terrain"), self.assertRaises(UnreliableModel):
            _valleys._one_sided(s, np.zeros(5), 1.0e-4)
        self.verify(s)

    def test_actual_compact_reserve(self):
        s = self.make(100, lambda x: x @ x)
        with (
            patch.object(_terrain, "_bearing", return_value=np.ones(100) / 10),
            patch.object(_terrain, "_outer", return_value=None) as enter,
            s.stage("terrain"),
        ):
            _terrain.search(s)
            self.assertEqual(enter.call_count, 1)
            self.assertEqual(enter.call_args.kwargs["mode"], "compact")
        self.verify(s)

    def test_tight_boundary(self):
        s = self.make(4, lambda x: np.sum((x - 0.3) ** 2))
        with s.stage("terrain"):
            u, h = _valleys._scan(
                s, np.ones(4), np.array([1.0, -1.0, 0.0, 0.0]), 0.2, 61, 4
            )
            self.assertFalse(u.size)
            self.assertEqual(h, 0.0)
        self.verify(s)

    def test_revisit_two_minima(self):
        def loss(x):
            y = x - 0.5
            return np.sum(np.minimum((y - 0.12) ** 2, (y + 0.07) ** 2 + 0.001))

        s = self.make(6, loss)
        with s.stage("terrain"):
            s.test(np.full(s.n, 0.5))
            _valleys.revisit(s, s.eye)
        self.assertLess(s.best, 1.0e-14)
        self.assertLessEqual(s.ne, 31 + 198 * s.n)
        self.verify(s)

    def test_fresh_agreement_releases_last_visit(self):
        for pair, count in [((1.0, 1.0), 2), ((1.0, 2.0), 3)]:
            s = self.make(30, lambda x: 10.0 + x @ x, 100)
            with (
                s.stage("terrain"),
                patch.object(
                    _terrain, "_bearing", return_value=np.ones(30) / np.sqrt(30)
                ),
                patch.object(_terrain, "_outer", side_effect=[*pair, 1.0]) as visit,
            ):
                _terrain.search(s)
                self.assertEqual(visit.call_count, count)
            self.verify(s)

    def test_reuse_prefix(self):
        s = self.make(
            30, lambda x: np.linalg.norm(x - 0.5) + 1200 * np.sum((x - 0.5) ** 2)
        )
        c = Counters()
        arm = _groups._opening(s, c)
        with s.stage("setup"):
            s.test(np.full(30, 0.5))
        arm.stalled = False
        initial = c.opening
        _groups._opening(s, c, False, arm)
        self.assertTrue(s.rough_search and s.curved_well)
        self.assertEqual(c.opening, initial)
        self.verify(s)
