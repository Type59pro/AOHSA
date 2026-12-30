"""Tests for budgeted chord fitting and asymmetric traps."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search
from aohsa.arms import _chords, _escape, _groups, _restart
from aohsa.arms._state import Counters


class TestChords(unittest.TestCase):
    def make(self, f, size=30, rounds=1000):
        self.calls = 0

        def measured(x):
            self.assertTrue(np.all((0 <= x) & (x <= 1)))
            self.calls += 1
            return f(x)

        s = Search(measured, 30, (np.zeros(30), np.ones(30)), size * rounds, 44)
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s

    def ledger(self, s):
        self.assertEqual(self.calls, s.ne)
        self.assertEqual(sum(s.counts.values()), s.ne)
        self.assertEqual(len(s.round_best), s.ne // s.population.size)
        self.assertEqual(sum(s.starts), s.counts.get("population", 0))

    def test_discard_without_partial_fit(self):
        s = self.make(lambda x: x @ x)
        _chords.search(s, _chords.cost(s.n, 2) - 1)
        self.assertEqual(s.ne, 30)
        _chords.search(s, 23000)
        self.assertEqual(s.counts["chords"], 13)
        self.ledger(s)

    def test_reject_nonfinite(self):
        s = self.make(lambda x: np.inf)
        with s.numerics():
            _chords.search(s, 24000)
        self.assertEqual(s.counts["chords"], 13)
        self.ledger(s)

    def test_positive_and_scaled(self):
        for scale, shift in [(1.0, 0.0), (0.005, 3000.0)]:
            s = self.make(
                lambda x, shift=shift, scale=scale: (
                    shift + scale * np.sum((x - 0.4) ** 8)
                )
            )
            with s.stage("chords"):
                self.assertTrue(_chords._evidence(s))
            self.assertEqual(s.counts["chords"], 26)
            self.ledger(s)

    def test_shifted_rotated_power(self):
        rng = np.random.default_rng(318)
        a = np.linalg.qr(rng.normal(size=(30, 30)))[0]
        target = rng.uniform(0.25, 0.75, 30)

        def fn(x):
            z = a @ (x - target)
            return (z**8).sum() + 0.0001 * (z @ z)

        s = self.make(fn, 100, 3000)
        before = s.best
        with s.numerics():
            _chords.search(s, 200000)
        self.assertLess(s.best, min(before, 1.0e-9))
        self.assertGreater(s.counts["chords"], _chords.cost(s.n, 2))
        self.assertLessEqual(
            s.counts["chords"], sum(_chords.cost(s.n, k) + 120 * s.n for k in [2, 8])
        )
        self.ledger(s)

    def test_reserve(self):
        s = self.make(lambda x: np.sum((x - 0.33) ** 8))
        with s.allowance(_chords.cost(s.n, 2) + 2 * s.n * (s.n + 1)):
            with s.numerics():
                _chords.search(s, _chords.cost(s.n, 2))
            self.assertGreaterEqual(s.remaining, 2 * s.n * (s.n + 1))
        self.ledger(s)

    def test_tilt_and_center_retention(self):
        s = self.make(lambda x: np.linalg.norm(x - 0.5) + 0.1 * (x[1] - 0.5))
        _groups._probe(s)
        self.assertTrue(s.tilted_probe and s.spread_restarts)
        self.assertFalse(s.radial_probe)
        with (
            patch.object(_escape, "_tilted", wraps=_escape._tilted) as tilted,
            s.stage("model"),
        ):
            _restart.launch(s, Counters())
        tilted.assert_called_once()
        self.assertEqual(s.best, 0.0)
        self.ledger(s)

    def test_non_affine_center(self):
        def f(x):
            z = x - 0.5
            return np.linalg.norm(z) + 0.1 * z[0] + 100 * (z @ z)

        for size, rounds in [(30, 1000), (100, 3000)]:
            s = self.make(f, size, rounds)
            _groups._probe(s)
            self.assertTrue(s.spread_restarts)
            self.assertFalse(s.tilted_probe or s.radial_probe)
            with (
                patch.object(_restart, "_long") as long,
                patch.object(_escape, "disperse") as short,
            ):
                _restart.launch(s, Counters())
                self.assertEqual(long.call_count, int(size == 100))
                self.assertEqual(short.call_count, int(size == 30))
            self.ledger(s)
