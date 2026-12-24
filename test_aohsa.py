"""Regression checks for the public AOHSA solver."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa import ARMS, ArmResult, solve
from aohsa.arms import solve_arms
from aohsa.arms._covariance import Covariance
from aohsa.arms._differential import Differential
from aohsa.release import solve as release_solve


class TestAOHSA(unittest.TestCase):
    def test_fixed_population_budgets(self):
        for size, rounds in [(30, 1000), (100, 3000)]:
            with self.subTest(size=size):
                self.check_fixed_budget(size, rounds)

    def check_fixed_budget(self, size, rounds):
        calls, best, checkpoints = 0, np.inf, []
        pools, batches = set(), set()

        def loss(x):
            return (x[0] - 2 * x[1]) ** 2 + (x[2] + x[3]) ** 2 + x[4] ** 2

        def objective(x):
            nonlocal calls, best
            calls += 1
            y = loss(x)
            best = min(best, y)
            if calls % size == 0:
                checkpoints.append(best)
            return y

        generate = Differential._generate
        initialize = Covariance._initialize

        def check_parents(arm, state, hunt, order):
            pools.add(state.population)
            self.assertIs(arm.points, state.population.points)
            self.assertIs(arm.costs, state.population.costs)
            self.assertEqual(arm.points.shape, (size, state.n))
            self.assertEqual(len(arm.archive), 0)
            return generate(arm, state, hunt, order)

        def check_covariance(arm, state):
            initialize(arm, state)
            pools.add(state.population)
            batches.add(arm.count)

        with (
            patch.object(Differential, "_generate", check_parents),
            patch.object(Covariance, "_initialize", check_covariance),
        ):
            result = solve(
                objective,
                5,
                [(-1, 1)] * 5,
                population_size=size,
                max_iter=rounds,
                rng=27,
            )
            stats = result.arm_diagnostics
            self.assertEqual(len(pools), 1)
            pool = pools.pop()
            self.assertEqual(pool.points.shape, (size, 5))
            np.testing.assert_allclose(
                pool.costs, loss(2 * pool.points.T - 1), atol=1e-14
            )
            self.assertEqual(pool.costs.min(), best)
            self.assertEqual(batches, {size})
            self.assertEqual(calls, size * rounds)
            self.assertEqual(result.evaluations, calls)
            self.assertEqual(sum(result.stage_evaluations.values()), calls)
            self.assertEqual(result.stage_evaluations["initialization"], size)
            self.assertEqual(
                result.stage_evaluations["projection"],
                stats["rebases"] * (size - 1),
            )
            self.assertEqual(
                sum(result.arm_evaluations), result.stage_evaluations["population"]
            )
            self.assertEqual(sum(result.start_evaluations), sum(result.arm_evaluations))
            available = size * rounds - size - result.stage_evaluations["partition"]
            self.assertGreater(stats["opening"], 0)
            self.assertLessEqual(stats["opening"], 0.04 * available)
            self.assertEqual(stats["opening"] % size, 0)
            self.assertLessEqual(stats["opening"], result.arm_evaluations[1])
            self.assertTrue(all(result.arm_evaluations))
            self.assertEqual(result.target.fitness, best)
            self.assertEqual(stats["round_best"], checkpoints)
            self.assertEqual(stats["rounds"], rounds)
            self.assertEqual(stats["population_size"], size)
            self.assertGreaterEqual(stats["rebases"], 2)
            self.assertEqual(stats["expanded"], 0)
            self.assertGreater(sum(stats["resets"]), 0)

    def test_fixed_population_inputs(self):
        for options in [
            {},
            {"population_size": 30},
            {"max_iter": 30},
            {"population_size": 3, "max_iter": 1},
            {"population_size": 30, "max_iter": 0},
            {"population_size": 30, "max_iter": 1, "max_evals": 30},
            {"population_size": 30.5, "max_iter": 1},
        ]:
            with (
                self.subTest(options=options),
                self.assertRaises((TypeError, ValueError)),
            ):
                solve(sum, 1, [(0, 1)], **options)

    def test_fixed_population_short_runs(self):
        for n, rounds, box in [
            (30, 1, [(0, 1)] * 5),
            (100, 4, [(2, 2)] * 3),
            (4, 11, [(-1, 1)]),
            (9, 90, [(0, 1)] * 7),
        ]:
            options = {"population_size": n, "max_iter": rounds, "rng": 734}
            result = solve(sum, len(box), box, **options)
            repeated = solve(sum, len(box), box, **options)
            self.assertEqual(result.evaluations, n * rounds)
            self.assertEqual(sum(result.stage_evaluations.values()), n * rounds)
            self.assertEqual(result.arm_diagnostics, repeated.arm_diagnostics)
            self.assertEqual(
                result.arm_diagnostics["round_best"][-1], result.target.fitness
            )

    def test_fixed_population_full_space(self):
        def objective(x):
            return (x @ x) + 0.1 * x.sum() ** 2

        with patch.object(Differential, "_broaden", side_effect=AssertionError):
            result = solve(
                objective, 12, [(-3, 4)] * 12, population_size=30, max_iter=350, rng=42
            )
        diagnostics = result.arm_diagnostics
        self.assertEqual(diagnostics["groups"], 0)
        self.assertEqual(diagnostics["rebases"], 0)
        self.assertEqual(diagnostics["expanded"], 0)
        self.assertEqual(result.evaluations, 10_500)
        self.assertEqual(result.target.fitness, objective(result.solution))
        self.assertLess(result.target.fitness, 1e-8)

    def test_mirrored_opening_releases_stalled_budget(self):
        points = []

        def flat(x):
            points.append(x.copy())
            return 0.0

        size = 9
        result = solve(
            flat, 4, [(0, 1)] * 4, population_size=size, max_iter=500, rng=84
        )
        # A flat objective stalls after 8 + sqrt(4) batches, before the 4% cap.
        self.assertEqual(result.arm_diagnostics["opening"], 10 * size)
        self.assertEqual(result.start_evaluations[0], 10 * size)
        self.assertEqual(len(points), 500 * size)
        self.assertEqual(sum(result.stage_evaluations.values()), len(points))
        first = size + result.stage_evaluations["partition"]
        batch = np.asarray(points[first : first + size])
        # Four opposite pairs and one unpaired sample for an odd population.
        sums = batch[:4] + batch[-4:]
        np.testing.assert_allclose(sums, np.tile(sums[0], (4, 1)), atol=1e-14)

    def test_opening_requires_space_and_full_batches(self):
        for dim, rounds in [(1, 400), (4, 12)]:
            with self.subTest(dim=dim, rounds=rounds):
                result = solve(
                    sum, dim, [(0, 1)] * dim, population_size=7, max_iter=rounds, rng=5
                )
                self.assertEqual(result.arm_diagnostics["opening"], 0)
                self.assertEqual(result.evaluations, 7 * rounds)
        adaptive = solve(sum, 4, [(0, 1)] * 4, max_evals=800, rng=5)
        self.assertEqual(adaptive.arm_diagnostics["opening"], 0)

    def test_opening_learns_from_clipped_points(self):
        from aohsa._population import Population
        from aohsa._search import Search

        seen = []

        def loss(x):
            seen.append(x.copy())
            return float(x @ x)

        state = Search(loss, 3, [(0, 1)] * 3, 12, 123)
        state.population = Population(state, 6)
        arm = Covariance()
        # Force the opening batch across opposite faces of the unit box.
        noise = np.array([[20, 0, 0], [0, 20, 0], [0, 0, 20]] * 2)
        with patch.object(state, "rng") as rng:
            rng.standard_normal.return_value = noise
            arm.opening(state)
        trials = np.array(seen[6:])
        self.assertEqual(len(trials), 6)
        order = np.sum(trials**2, axis=1).argsort()
        expected = arm.weights @ trials[order[:3]]
        np.testing.assert_allclose(arm.center, expected, atol=1e-14)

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
