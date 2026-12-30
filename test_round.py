"""Safety and accounting checks for the extra AOHSA search strategies."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._search import Search
from aohsa.arms import _groups, _multiscale, _symmetry


class TestInteraction(unittest.TestCase):
    def case(self, coupled, limit=30000):
        evaluated = []

        def objective(x):
            evaluated.append(x.copy())
            y = x @ x
            return y + (x[21] * x[39] if coupled else 0.0)

        s = Search(objective, 40, [(0.0, 1.0)] * 40, limit, 2701)
        s.test(np.full(40, 0.5))
        tasks = [
            _groups._Group(np.arange(a, b), contrast, (b - a) ** 1.56)
            for a, b, contrast in (
                (0, 10, 1e7),
                (10, 20, 100.0),
                (20, 24, 1.0),
                (24, 40, 0.6),
            )
        ]
        self.assertFalse(_groups._fragments(tasks))
        return s, tasks, evaluated

    def test_interaction_detected(self):
        s, tasks, x = self.case(True)
        self.assertTrue(_groups._split_signal(s, tasks))
        self.assertEqual(s.ne, 9)
        self.assertEqual(len(x), 9)
        for v in x:
            self.assertTrue(np.all(v[:20] == 0.5))
            self.assertTrue(np.all((v >= 0) & (v <= 1)))

    def test_independent_exit(self):
        s, tasks, x = self.case(False)
        self.assertFalse(_groups._split_signal(s, tasks))
        self.assertEqual(len(x), 5)
        self.assertEqual(s.ne, 5)

    def test_reject_without_observations(self):
        s, tasks, x = self.case(True, 4000)
        self.assertFalse(_groups._split_signal(s, tasks))
        self.assertEqual(len(x), 1)
        s, tasks, x = self.case(True)
        tasks[0].contrast = 1e5
        self.assertFalse(_groups._split_signal(s, tasks))
        self.assertEqual(len(x), 1)


class TestWindows(unittest.TestCase):
    def case(self, progress, limit):
        values = []

        def objective(x):
            values.append(x)
            return -float(len(values)) if progress else 1.0

        s = Search(objective, 30, [(0.0, 1.0)] * 30, limit + 1, 615)
        p = np.full(30, 0.5)
        s.test(p)

        def visit(s):
            while s.remaining:
                s.test(p)

        with patch.object(_multiscale, "explore", visit):
            _multiscale.windows(s)
        self.assertEqual(s.ne, len(values))
        self.assertLessEqual(s.ne - 1, limit // 5)
        return s.ne - 1

    def test_progress(self):
        self.assertEqual(self.case(True, 20000), 4000)

    def test_stagnation(self):
        self.assertEqual(self.case(False, 20000), 2000)

    def test_no_budget(self):
        self.assertEqual(self.case(True, 200), 0)


class TestIndependentDirections(unittest.TestCase):
    def test_orthogonal_projection(self):
        rng = np.random.default_rng(602)
        z = rng.normal(size=(5, 12, 12))
        z += z.transpose(0, 2, 1)
        for k in (3, 8, 11):
            axes = np.linalg.qr(rng.normal(size=(12, k)))[0].T
            v = _symmetry._complement(z, list(axes), rng.normal(size=12))
            self.assertGreater(np.linalg.norm(v), 1.0e-9)
            self.assertLess(np.linalg.norm(axes @ v), 1.0e-12)

    def test_degenerate_projection(self):
        eye = np.eye(12)
        v = _symmetry._complement(eye[None, :, :], [eye[0]], eye[0])
        np.testing.assert_array_equal(v, eye[0])
