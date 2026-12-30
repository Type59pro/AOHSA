"""Properties of the conditional center and outer-basin searches."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _chords, _groups, _terrain


class TestTerrain(unittest.TestCase):
    def make(self, f, size=30, n=30):
        self.calls = 0

        def record(x):
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            self.calls += 1
            return f(x)

        s = Search(
            record,
            n,
            (np.zeros(n), np.ones(n)),
            size * (3000 if size == 100 else 1000),
            44,
        )
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s

    def check(self, s):
        self.assertEqual(s.ne, self.calls)
        self.assertEqual(s.ne, sum(s.counts.values()))
        self.assertEqual(len(s.round_best), s.ne // s.population.size)
        self.assertLessEqual(s.ne, s.budget)

    def test_robust_gradient(self):
        rng = np.random.default_rng(60)
        x = rng.normal(size=(300, 8))
        v = rng.normal(size=8)
        y = x @ v + 27.0
        y[:3] += 200.0
        a, _ = _terrain._trend(x, y)
        self.assertGreater(a @ v / np.linalg.norm(v), 0.99999)

    def test_decline_without_complete_outer_sweep(self):
        s = self.make(lambda x: x @ x, n=100)
        with s.stage("terrain"), s.numerics():
            s.attempt(22000, _terrain.search)
        self.assertEqual(self.calls, 30)
        self.check(s)

    def test_curved_well_and_tilt(self):
        def well(x):
            z = x - 0.5
            return np.linalg.norm(z) + 100 * (z @ z)

        s = self.make(well)
        _groups._probe(s)
        self.assertTrue(s.rough_search and s.curved_well)
        self.assertEqual(s.best, 0.0)
        t = self.make(
            lambda x: (
                np.linalg.norm(x - 0.5)
                + 0.08 * (x[0] - 0.5)
                + 0.1 * ((x - 0.5) @ (x - 0.5))
            )
        )
        _groups._probe(t)
        self.assertTrue(t.tilted_probe)
        self.assertFalse(t.curved_well)
        self.check(s)
        self.check(t)

    def test_quiet_or_invalid_texture(self):
        for y in (0.0, np.inf):
            s = self.make(lambda x, y=y: y)
            with s.stage("terrain"), s.numerics():
                s.attempt(s.remaining, _terrain.search)
            self.assertLessEqual(s.ne, 30 + 5 * 168)
            self.check(s)

    def test_one_direction_per_visit(self):
        for pop, expected in [(30, 1), (100, 3)]:
            s = self.make(lambda x: x @ x, size=pop)
            v = np.ones(s.n) / np.sqrt(s.n)
            with (
                patch.object(_terrain, "_bearing", return_value=v) as bearing,
                patch.object(_terrain, "_outer") as outer,
                s.stage("terrain"),
            ):
                _terrain.search(s)
            self.assertEqual(outer.call_count, expected)
            self.assertEqual(bearing.call_count, expected)
            self.check(s)

    def test_private_path_keeps_better_parent(self):
        s = self.make(lambda x: np.sum((x - 0.5) ** 2))
        with s.stage("terrain"), s.numerics():
            s.test(np.full(s.n, 0.5))
            s.attempt(5000, _terrain._outer, np.ones(s.n) / np.sqrt(s.n))
        self.assertEqual(s.best, 0.0)
        self.assertGreater(self.calls, 3 * s.n * s.n)
        self.check(s)

    def test_confirmed_even_mode(self):
        for k in (4, 6, 8):
            s = self.make(lambda x, k=k: np.sum((x - 0.33) ** k))
            with s.stage("chords"), s.numerics():
                self.assertEqual(_chords._evidence(s), False if k == 4 else k)
            self.check(s)

    def test_sixth_mode_center(self):
        rng = np.random.default_rng(78)
        target = rng.uniform(0.32, 0.68, 30)
        rotation = np.linalg.qr(rng.normal(size=(30, 30)))[0]

        def f(x):
            z = rotation @ (x - target)
            return (z**6).sum() + 1.0e-4 * (z @ z)

        s = self.make(f, 100)
        with s.numerics():
            _chords.search(s, 200000)
        self.assertLess(s.best, 1.0e-8)
        self.check(s)

    def test_early_polish_is_conditional(self):
        for degree, room, expected in ((8, 900, 1), (8, 899, 0), (6, 1500, 0)):
            s = self.make(lambda x, k=degree: np.sum((x - 0.33) ** k))
            with (
                patch.object(_chords, "bfgs") as local,
                patch.object(_chords, "_attempt"),
            ):
                _chords.search(s, _chords.cost(s.n, 2) + room)
                self.assertEqual(local.call_count, expected)
            self.check(s)
