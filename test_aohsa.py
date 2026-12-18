"""Regression checks for the public AOHSA solver."""

import unittest

import numpy as np

from aohsa import ARMS, ArmResult, solve
from aohsa.arms import solve_arms
from aohsa.release import solve as release_solve


class TestAOHSA(unittest.TestCase):
    def test_public_imports(self):
        self.assertIs(solve, solve_arms)
        self.assertIs(solve, release_solve)
        self.assertEqual(ARMS, ("differential", "covariance", "directional", "local"))

    def counted(self, bounds, budget, objective, seed=27):
        lo, hi = map(np.asarray, bounds)
        visited, values, trace, steps = [], [], [], []

        def observe(x):
            self.assertLess(len(visited), budget, "objective budget exhausted")
            self.assertEqual(x.shape, lo.shape)
            self.assertTrue(np.all((x >= lo) & (x <= hi)))
            visited.append(x.tobytes())
            value = float(objective(x))
            cost = value if np.isfinite(value) else np.inf
            values.append(cost)
            if not trace or cost < trace[-1]:
                steps.append(len(visited))
                trace.append(cost)
            x.fill(np.nan)
            return value

        result = solve(observe, len(lo), (lo, hi), max_evals=budget, rng=seed)
        self.assertIsInstance(result, ArmResult)
        self.assertEqual(len(visited), budget)
        self.assertEqual(result.evaluations, budget)
        self.assertEqual(result.target.fitness, min(values))
        self.assertEqual(result.solution.tobytes(), visited[np.argmin(values)])
        self.assertEqual(result.improvement_evaluations, steps)
        self.assertEqual(result.fitness_curve, trace)
        self.assertEqual(sum(result.stage_evaluations.values()), budget)
        self.assertEqual(
            sum(result.start_evaluations), result.stage_evaluations.get("population", 0)
        )
        self.assertEqual(sum(result.arm_evaluations), sum(result.start_evaluations))
        self.assertEqual(len(result.arm_evaluations), 4)
        stats = result.arm_diagnostics
        for i in range(4):
            self.assertLessEqual(stats["gains"][i], stats["visits"][i])
            self.assertLessEqual(stats["visits"][i], result.arm_evaluations[i])
        return result, visited

    def test_shared_budget_at_benchmark_scale(self):
        # Couple adjacent coordinates so the search can expand its population.
        def loss(x):
            return x @ x + 0.1 * np.cos(x @ np.roll(x, 1))

        box = np.full(30, 5.0)
        result, _ = self.counted((-box, box), 100_000, loss, seed=42)
        self.assertGreater(result.arm_diagnostics["expanded"], 0)
        self.assertGreater(sum(result.arm_diagnostics["resets"]), 0)
        self.assertTrue(all(result.arm_evaluations))
        for stage in ("partition", "orientation", "capture"):
            self.assertGreater(result.stage_evaluations[stage], 0)

    def test_fixed_coordinates_and_short_budgets(self):
        for dim in (1, 2, 9):
            lo, hi = -np.ones(dim), np.ones(dim)
            lo[::2] = hi[::2]
            for budget in (1, 2, 7, 119, 281):
                with self.subTest(dim=dim, budget=budget):
                    self.counted((lo, hi), budget, lambda x: x @ x)

    def test_reproducible_search(self):
        rng = np.random.default_rng(817)
        lo, hi = rng.uniform(-8, -2, 7), rng.uniform(2, 6, 7)
        lo[::2] = hi[::2]
        center = rng.uniform(lo, hi)
        rotation = rng.normal(size=(7, 7))

        def loss(x):
            y = rotation @ (x - center)
            return y @ y

        a, points = self.counted((lo, hi), 5133, loss)
        b, other = self.counted((lo, hi), 5133, loss, np.random.default_rng(27))
        self.assertEqual(points, other)
        self.assertEqual(a.arm_diagnostics, b.arm_diagnostics)
        self.assertEqual(a.stage_evaluations, b.stage_evaluations)
        self.assertLess(a.target.fitness, 1e-8)

    def test_restart_keeps_incumbent(self):
        result, _ = self.counted((-np.ones(5), np.ones(5)), 2689, lambda x: 8.0)
        self.assertTrue(all(result.arm_evaluations))
        self.assertEqual(result.improvement_evaluations, [1])
        self.assertGreater(sum(result.arm_diagnostics["resets"]), 0)

    def test_coordinate_groups(self):
        def loss(x):
            return (x[0] - 2 * x[1]) ** 2 + (x[2] + x[3]) ** 2 + x[4] ** 2

        result, _ = self.counted((-np.ones(5), np.ones(5)), 11101, loss)
        self.assertGreaterEqual(result.arm_diagnostics["groups"], 3)

    def test_infeasible_and_tiny_gains(self):
        for loss in (
            lambda x: np.inf if x.sum() < 0 else np.nan,
            lambda x: 1e-170 * x[0],
            lambda x: np.inf if x[1] < 0 else x @ x,
        ):
            self.counted((-np.ones(3), np.ones(3)), 3821, loss)

    def test_objective_exceptions(self):
        calls = 0

        def fail(x):
            nonlocal calls
            calls += 1
            if calls == 3457:
                raise FloatingPointError("user code")
            return x @ x

        with self.assertRaisesRegex(FloatingPointError, "user code"):
            solve(fail, 4, [(-1.0, 1.0)] * 4, max_evals=3911, rng=17)
        self.assertEqual(calls, 3457)

    def test_directional_models(self):
        frame, _ = np.linalg.qr(np.random.default_rng(12).standard_normal((6, 6)))

        def warped(x):
            v = frame @ (x - 0.4)
            return np.log1p((v * np.arange(1, 7)) @ v)

        def valley(x):
            v = frame @ (x - 0.4)
            return v[0] ** 2 + np.linalg.norm(v[1:])

        def steps(x):
            v = np.round(frame @ (x - 0.4))
            return v @ v + v.sum() ** 2

        for loss, label in [
            (warped, "radial"),
            (valley, "valleys"),
            (steps, "plateaus"),
        ]:
            with self.subTest(label=label):
                result, _ = self.counted((np.zeros(6), np.ones(6)), 12001, loss)
                self.assertGreater(result.arm_diagnostics[label], 0)
                self.assertLess(result.target.fitness, 1e-7)

    def test_invalid_inputs(self):
        for box in ([(1, -1)] * 2, [(0, 1)], [(0, np.nan)] * 2, []):
            with self.assertRaises(ValueError):
                solve(sum, 2, box, max_evals=5)
        with self.assertRaises(ValueError):
            solve(sum, 2, [(0, 1)] * 2, max_evals=0)

    def test_two_dimensional_box(self):
        a = solve(sum, 2, [(-2.0, -1.0), (2.0, 3.0)], max_evals=300, rng=41)
        b = solve(sum, 2, ([-2.0, 2.0], [-1.0, 3.0]), max_evals=300, rng=41)
        np.testing.assert_array_equal(a.solution, b.solution)
        self.assertEqual(a.fitness_curve, b.fitness_curve)


if __name__ == "__main__":
    unittest.main()
