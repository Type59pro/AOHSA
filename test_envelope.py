"""Verify the optional whole-space refinement, including its hard budget."""

import unittest
from types import SimpleNamespace

import numpy as np

from aohsa import solve
from aohsa._search import Search
from aohsa.arms import _envelope


class TestEnvelope(unittest.TestCase):
    def test_linear_detector_stops_at_four_pairs(self):
        state = Search(lambda x: x.sum(), 4, [(0, 1)] * 4, 8, 1)
        pts = np.full((6, 4), 0.4)
        state.population = SimpleNamespace(points=pts, costs=pts.sum(axis=1))
        self.assertFalse(state.attempt(8, _envelope.detect))
        self.assertEqual(state.ne, 8)

    def test_no_model_on_smooth_objective(self):
        rng = np.random.default_rng(101)
        a = rng.normal(size=(8, 8))

        def loss(x):
            y = a @ (x - 0.25)
            return y @ y

        r = solve(loss, 8, [(-2, 3)] * 8, population_size=30, max_iter=500, rng=4)
        self.assertEqual(r.stage_evaluations.get("newfit", 0), 0)
        self.assertEqual(r.stage_evaluations.get("newcheck", 0), 0)
        self.assertEqual(r.evaluations, 15000)

    def test_coupled_absolute_and_offset(self):
        n = 12
        rng = np.random.default_rng(731)
        a, b = [np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(2)]
        mat = (a * np.geomspace(1.0, 0.0002, n)) @ b.T
        center = rng.uniform(-50.0, 50.0, n)
        for shift in (False, True):
            with self.subTest(extra_term=shift):
                values = []

                def loss(x, shift=shift, values=values):
                    z = mat @ (x - center)
                    v = abs(z).sum() + (
                        0.2 * (abs(z + 1.5) - 1.5).sum() if shift else 0.0
                    )
                    values.append(v)
                    return v

                r = solve(
                    loss,
                    n,
                    [(-100, 100)] * n,
                    population_size=30,
                    max_iter=1000,
                    rng=221,
                )
                self.assertEqual(len(values), 30000)
                self.assertEqual(sum(r.stage_evaluations.values()), 30000)
                self.assertEqual(r.arm_diagnostics["expanded"], 0)
                self.assertEqual(r.arm_diagnostics["population_size"], 30)
                self.assertLessEqual(
                    r.stage_evaluations.get("newcheck", 0)
                    + r.stage_evaluations.get("newfit", 0),
                    2400,
                )
                self.assertGreater(r.stage_evaluations.get("newfit", 0), 0)
                self.assertLess(r.target.fitness, 1.0e-8)
                np.testing.assert_array_equal(
                    r.arm_diagnostics["round_best"],
                    np.minimum.accumulate(values)[29::30],
                )

    def test_bounded_high_dimensional_fit(self):
        n = 50
        rng = np.random.default_rng(7223)
        left, right = [np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(2)]
        matrix = (left * np.geomspace(1.0, 0.0002, n)) @ right.T
        center = rng.uniform(-60.0, 60.0, n)
        values = []

        def loss(x):
            self.assertTrue(np.all(np.abs(x) <= 100))
            y = np.abs(matrix @ (x - center)).sum()
            values.append(y)
            return y

        r = solve(loss, n, [(-100, 100)] * n, population_size=30, max_iter=1000, rng=9)
        self.assertEqual(len(values), 30000)
        self.assertEqual(r.evaluations, sum(r.stage_evaluations.values()))
        self.assertEqual(r.stage_evaluations.get("newcheck", 0), 0)
        self.assertLessEqual(r.stage_evaluations["newfit"], 15600)
        self.assertLess(r.target.fitness, 1.0e-8)
        self.assertEqual(r.arm_diagnostics["population_size"], 30)
        np.testing.assert_array_equal(
            r.arm_diagnostics["round_best"], np.minimum.accumulate(values)[29::30]
        )

    def test_smooth_high_dimensional_control(self):
        n = 50
        rng = np.random.default_rng(5073)
        matrix = rng.normal(size=(n, n))

        def loss(x):
            y = matrix @ x
            return y @ y

        r = solve(loss, n, [(-100, 100)] * n, population_size=30, max_iter=1000, rng=9)
        self.assertEqual(r.evaluations, 30000)
        self.assertEqual(r.stage_evaluations.get("newcheck", 0), 0)
        self.assertEqual(r.stage_evaluations.get("newfit", 0), 0)

    def test_affine_detection_respects_remaining_pairs(self):
        from aohsa.arms import _affine

        # The objective has large offset and small slope differences.
        def loss(x):
            return (
                1.0e8
                + 12.0 * abs(x[0] - 0.5)
                + 1.0e7 * max(0.0, abs(x[1] - 0.5) - 0.0001) ** 2
            )

        state = Search(loss, 4, [(0, 1)] * 4, 12, 1)
        pts = np.full((6, 4), 0.5)
        pts[:, 0] = [0.3, 0.3, 0.7, 0.7, 0.7, 0.7]
        state.population = SimpleNamespace(
            points=pts, costs=np.array([loss(x) for x in pts])
        )
        state.attempt(12, _affine.detect, 4)
        self.assertLessEqual(state.ne, 12)
