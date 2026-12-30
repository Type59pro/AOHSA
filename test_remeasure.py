"""Charge a second look at a weak direction only if the fit can finish."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._search import Search
from aohsa.arms import _partial


class RemeasureTests(unittest.TestCase):
    def check(self, slack, expected):
        n = 6
        groups = np.split(np.arange(n), 2)
        calls = 0

        def observe(x):
            nonlocal calls
            calls += 1
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            return x @ x

        rows = 9
        base = rows * (1 + n + 12)
        reserve = 7 * 24 + 20 * n + 187
        s = Search(observe, n, (np.zeros(n), np.ones(n)), base + reserve + slack, 42)
        weak = np.eye(3)
        weak[1] = [0.98, 0.2, 0.0]
        with (
            s.stage("chords"),
            patch.object(
                _partial, "joint", side_effect=[weak, np.eye(3), np.eye(3)]
            ) as fit,
        ):
            frame = _partial._axes(s, groups, rows)
        self.assertEqual(s.counts["chords"], base + expected)
        self.assertEqual(calls, s.ne)
        self.assertGreaterEqual(s.remaining, reserve)
        self.assertEqual(fit.call_count, 2 + int(expected > 0))
        if expected:
            np.testing.assert_allclose(frame, s.eye)

    def test_guarded_measurement_only_touches_one_block(self):
        self.check(10, 10)

    def test_guarded_measurement_keeps_projection_reserve(self):
        self.check(9, 0)
