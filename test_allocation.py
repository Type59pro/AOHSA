"""Metering, branch decisions and feasible curvature probes in the R7 study."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aohsa._search import Search
from aohsa.arms import _groups, _hunt
from aohsa.arms import _polynomial as model
from aohsa.arms._state import Counters


class AllocationTests(unittest.TestCase):
    def state(self, n, fn, budget=30000):
        self.calls = []

        def measured(x):
            self.assertTrue(((x >= 0) & (x <= 1)).all())
            self.calls.append(x)
            return fn(x)

        return Search(measured, n, (np.zeros(n), np.ones(n)), budget, 314)

    def test_metric_at_walls(self):
        h = np.array([[7.0, 2.0, 1.0], [2.0, 8.0, -1.0], [1.0, -1.0, 3.0]])
        s = self.state(3, lambda x: 0.5 * x @ h @ x)
        x = np.array([1.0, 0.25, 0.0])
        m, g = model._metric(s, x, s.test(x), 1e-4)
        np.testing.assert_allclose(m, h, atol=5.0e-7)
        np.testing.assert_allclose(g, h @ x, atol=2.0e-10)
        self.assertEqual(s.ne, 10)

    def test_subproblem_charges_and_bounds(self):
        x0 = np.array([1.0, 0.6, 0.0, 0.25, 0.9])
        s = self.state(
            5, lambda x: (x - x0) @ (x - x0) + 0.05 * (np.sum((x - x0) ** 2)) ** 2
        )
        s.test(1 - x0)
        s.attempt(350, model.constrained)
        self.assertLess(s.best, 1e-13)
        self.assertEqual(len(self.calls), s.ne)
        self.assertLessEqual(s.ne, 351)

    def test_unreliable_metric_keeps_incumbent(self):
        s = self.state(6, lambda x: -float(x @ x))
        v = s.test(np.full(s.n, 0.5))
        s.attempt(250, model.constrained)
        self.assertLessEqual(s.best, v)
        self.assertLessEqual(s.ne, 28)

    def test_incomplete_metric(self):
        s = self.state(10, lambda x: x @ x)
        s.test(np.ones(s.n))
        s.attempt(45, model.constrained)
        self.assertEqual(s.ne, 46)
        self.assertEqual(s.remaining, 29954)

    def test_screen(self):
        t = np.linspace(-1, 1, 7)
        self.assertTrue(model.stable(3 * t * t + 0.10 * t**4))
        self.assertTrue(model.stable(17 + 6 * (3 * t * t + 0.10 * t**4)))
        for values in (
            t * t,
            -t * t,
            t,
            np.ones(7),
            np.full(7, np.inf),
            np.cos(t * 12),
        ):
            self.assertFalse(model.stable(values))

    def test_probe_rejection_not_repeated(self):
        s = self.state(50, lambda x: x @ x)
        s.test(np.ones(50))
        self.assertFalse(model.verify(s))
        self.assertFalse(model.verify(s))
        self.assertEqual(s.local_checks, 7)
        self.assertEqual(s.ne, 8)
        self.assertFalse(hasattr(s, "metric_calls"))

    def test_contact_alone_does_not_preempt_global_search(self):
        s = self.state(50, lambda x: x @ x)
        s.x = np.full(50, 0.3)
        s.ne = 16500
        s.steps = list(range(500))
        s.axis_change = 0.2
        s.counts["roughness"] = 5
        h = _hunt.Hunt(s, Counters())
        s.x[:4] = 1
        self.assertFalse(h._bound_handoff())
        s.x[4] = 0
        self.assertFalse(h._bound_handoff())
        s.rough_search = True
        self.assertFalse(h._bound_handoff())

    def competition(self, local, offset=0.0, scale=1.0):
        s = self.state(25, lambda x: offset + scale * float(x[0]), 3600)
        for value in [1.0] * 1500 + [0.7] * 500:
            s.test(np.r_[value, np.zeros(24)])

        def pilot(state, **kw):
            for _ in range(720):
                state.test(np.full(25, local))

        def resume(*, explore):
            self.assertFalse(explore)
            while s.remaining:
                s.test(np.full(25, 0.6))

        h = SimpleNamespace(s=s, active_bounds=lambda: 1, run=resume)
        with patch.object(_groups, "bfgs", pilot):
            _groups._compete(h)
        self.assertEqual(s.ne, len(self.calls))
        self.assertEqual(s.pilot_calls, 720)
        self.assertEqual(s.counts["capture"], 720)
        return s

    def test_weak_step_reopens_search(self):
        for shift, scale in [(0.0, 1.0), (33.0, 9.0)]:
            s = self.competition(0.65, shift, scale)
            self.assertEqual(s.return_calls, 264)
            self.assertEqual(s.remaining, 616)

    def test_strong_step_keeps_reserve(self):
        s = self.competition(0.05)
        self.assertFalse(hasattr(s, "return_calls"))
        self.assertEqual(s.remaining, 880)

    def test_low_activity_spends_nothing(self):
        s = self.state(6, lambda x: x @ x)
        for _ in range(250):
            s.test(np.full(6, 0.5))
        _groups._compete(SimpleNamespace(s=s, active_bounds=lambda: 0))
        self.assertEqual(s.ne, 250)

    def test_indefinite_pair_detected_early(self):
        s = self.state(50, lambda x: x @ x + 6 * x[1] * x[0])
        s.test(np.zeros(s.n))
        s.attempt(3000, model.constrained)
        self.assertEqual(s.ne, 102)

    def test_reliable_metric_ignored_on_large_budget(self):
        s = self.state(40, lambda x: x @ x)
        s.test(np.zeros(s.n))
        s.steps = list(range(1, 2001))
        s.ne = 17000
        _groups._compete(SimpleNamespace(s=s))
        self.assertEqual(s.ne, 17000)
