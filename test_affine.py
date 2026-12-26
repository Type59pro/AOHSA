"""Focused tests for the experimental fixed-population change."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aohsa import solve
from aohsa._search import Search
from aohsa.arms import _affine


class TestAffine(unittest.TestCase):
    def test_merge_without_column_information(self):
        rng = np.random.default_rng(88)
        groups = [ids for ids in np.split(rng.permutation(12), 4)]
        matrices = [rng.normal(size=(3, 3)) for _ in groups]

        def grouped(x):
            return sum(np.abs(mat @ x[ids]).sum() for ids, mat in zip(groups, matrices))

        state = Search(grouped, 12, [(-2, 2)] * 12, 4000, 78)
        state.test(np.full(12, 0.5))
        recovered = _affine.merge(state, np.arange(12)[:, None])
        self.assertEqual(
            {frozenset(v) for v in groups}, {frozenset(v) for v in recovered}
        )
        self.assertGreater(state.ne, 1)

    def test_unknown_height_and_shift(self):
        rng = np.random.default_rng(191)
        x0 = rng.uniform(0.2, 0.8, size=4)
        a = rng.normal(size=(4, 4))

        def loss(x):
            return 37.5 + np.abs(a @ (x - x0)).sum()

        state = Search(loss, 4, [(0, 1)] * 4, 2000, 844)
        state.test(np.full(4, 0.5))
        # All the small-radius samples miss at least one independent slope.
        # In that case the primitive must reject the fit rather than invent a vertex.
        for scale in (0.14, 0.024, 0.004, 0.00065):
            self.assertFalse(state.attempt(state.remaining, _affine.intersect, scale))
        self.assertEqual(state.best, loss(state.point))
        self.assertTrue(state.attempt(state.remaining, _affine.intersect, 0.46))
        self.assertLess(abs(state.best - 37.5), 1.0e-8)
        self.assertEqual(state.best, loss(state.point))

        # Check the actual policy (including its fallback) on two shifted blocks.
        res = solve(
            lambda x: loss(x[:4]) + loss(x[4:]),
            8,
            [(0, 1)] * 8,
            population_size=30,
            max_iter=1000,
            rng=844,
        )
        self.assertTrue(res.arm_diagnostics["affine_patches"])
        self.assertLess(abs(res.target.fitness - 75.0), 1e-8)

    def test_no_free_probes(self):
        points = []

        def loss(x):
            points.append(x)
            return np.abs(x - 0.38).sum()

        state = Search(loss, 6, [(0, 1)] * 6, 100, 19)
        state.test(np.zeros(6))
        state.attempt(7, _affine.intersect, 0.1)
        self.assertEqual(len(points), 8)
        self.assertEqual(state.ne, len(points))
        self.assertEqual(state.remaining, 92)

    def test_smooth_control(self):
        def smooth(x):
            z = x.reshape(4, 3)
            return (z * z).sum() + (z.sum(axis=1) ** 2).sum()

        res = solve(
            smooth, 12, [(-1, 2)] * 12, population_size=30, max_iter=500, rng=10
        )
        self.assertFalse(res.arm_diagnostics["affine_patches"])
        self.assertGreater(res.arm_diagnostics["groups"], 1)
        self.assertEqual(res.evaluations, 15000)
        self.assertEqual(sum(res.stage_evaluations.values()), 15000)

    def test_group_search_charges_rounds(self):
        history = []
        a = np.array([[1.0, -0.71, 0.34], [0.44, 1.0, -0.12], [-0.33, 0.16, 1.0]])

        def non_smooth(x):
            v = np.abs((x - 0.18).reshape(4, 3) @ a).sum()
            history.append(v)
            return v

        res = solve(
            non_smooth, 12, [(-2, 3)] * 12, population_size=30, max_iter=1000, rng=1
        )
        self.assertTrue(res.arm_diagnostics["affine_patches"])
        self.assertLess(res.target.fitness, 1e-8)
        self.assertEqual(len(history), 30000)
        self.assertEqual(sum(res.stage_evaluations.values()), len(history))
        self.assertEqual(sum(res.arm_evaluations), res.stage_evaluations["population"])
        np.testing.assert_array_equal(
            res.arm_diagnostics["round_best"], np.minimum.accumulate(history)[29::30]
        )

    def test_incumbent_reuse_preserves_budget_and_solution(self):
        values = []
        points = []

        def loss(x):
            z = (x - 0.137).reshape(4, 3)
            score = (z * z).sum() + (z.sum(axis=1) ** 2).sum()
            values.append(score)
            points.append(x.copy())
            return score

        def minimize():
            return solve(
                loss, 12, [(-1, 2)] * 12, population_size=30, max_iter=500, rng=10
            )

        with patch.object(_affine, "detect", return_value=False):
            baseline = minimize()
        reference = np.array(points)
        points.clear()
        values.clear()
        result = minimize()
        stats = result.arm_diagnostics
        rejected = stats["rejected_probes"]
        self.assertIn(rejected, (2, 4))
        self.assertEqual(stats["reused_anchors"], rejected)
        self.assertFalse(stats["affine_patches"])
        old, new = baseline.stage_evaluations, result.stage_evaluations
        self.assertEqual(new["partition"] - old["partition"], rejected)
        self.assertEqual(old["anchor"] - new.get("anchor", 0), rejected)
        self.assertEqual(len(values), 15000)
        self.assertEqual(sum(new.values()), len(values))
        self.assertEqual(result.target.fitness, min(values))
        np.testing.assert_array_equal(
            stats["round_best"], np.minimum.accumulate(values)[29::30]
        )
        np.testing.assert_array_equal(points[-500:], reference[-500:])
        np.testing.assert_array_equal(result.solution, baseline.solution)

    def test_retry_when_pair_spans_a_corner(self):
        # The worst parent straddles the corner in the first coordinate.
        # Other parents have distinct slopes on either side of it.
        def loss(x):
            return abs(x[0] - 0.5) + 10 * x[1]

        p = np.array([[0.5, 0.92], [0.3, 0.61], [0.71, 0.37], [0.1, 0.15]])
        for groups, expected, cost in [(2, False, 2), (4, True, 6)]:
            with self.subTest(groups=groups):
                state = Search(loss, 2, [(0.0, 1.0)] * 2, 100, 50)
                state.population = SimpleNamespace(points=p, costs=state.batch(p))
                self.assertEqual(_affine.detect(state, groups), expected)
                self.assertEqual(state.ne, len(p) + cost)

    def test_small_remaining_budget_is_hard_limit(self):
        from aohsa.arms._groups import _finish

        pts = []

        def loss(x):
            pts.append(x.copy())
            return (x**2).sum()

        state = Search(loss, 5, [(0, 1)] * 5, 8, 118)
        state.test(np.full(5, 0.4))
        _finish(state, probe_cost=12)
        self.assertLessEqual(len(pts), 8)
        self.assertEqual(len(pts), state.ne)
        self.assertEqual(state.counts["capture"], len(pts) - 1)
        self.assertGreaterEqual(state.remaining, 0)

    def test_adaptive_mode_skips_detector(self):
        def loss(x):
            return np.abs(x.reshape(3, 2).sum(axis=1) - 0.25).sum()

        with patch.object(_affine, "detect", side_effect=AssertionError):
            result = solve(loss, 6, [(-1, 1)] * 6, max_evals=3500, rng=34)
        self.assertEqual(result.evaluations, 3500)
        self.assertEqual(sum(result.stage_evaluations.values()), 3500)
        self.assertNotIn("reused_anchors", result.arm_diagnostics)
