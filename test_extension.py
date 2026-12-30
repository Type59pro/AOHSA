"""Regression tests for the second-stage guards and masked grouping."""

import unittest
from types import SimpleNamespace

import numpy as np

from aohsa._search import Search
from aohsa.arms import _groups, _symmetry


class TestGroupRecovery(unittest.TestCase):
    def test_scope(self):
        groups = [SimpleNamespace(contrast=10.0), SimpleNamespace(contrast=2.0)]
        s = SimpleNamespace(population=SimpleNamespace(size=30), n=50, budget=30000)
        self.assertTrue(_groups._extend(s, groups))
        s.n = 30
        self.assertFalse(_groups._extend(s, groups))
        s.n = 50
        s.budget = 90000
        self.assertFalse(_groups._extend(s, groups))
        groups[0].contrast = 1.0e10
        self.assertTrue(_groups._extend(s, groups))
        self.assertFalse(_groups._extend(s, groups[:1]))
        self.assertFalse(_groups._extend(s, None))
        s.population = None
        self.assertFalse(_groups._extend(s, groups))

    def test_hold_dominant_block(self):
        seen = []

        def objective(x):
            seen.append(x.copy())
            return (
                1.0e14 * np.sum((x[:10] - 0.5) ** 2)
                + x[10:25].sum() ** 2
                + x[25:].sum() ** 2
            )

        s = Search(objective, 40, [(0.0, 1.0)] * 40, 30000, 40)
        s.test(np.full(40, 0.5))
        regions = [
            np.arange(10),
            np.arange(10, 25),
            np.arange(25, 32),
            np.arange(32, 40),
        ]
        groups = [
            _groups._Group(idx, [1.0e14, 100.0, 1.0, 0.5][i], len(idx) ** 1.56)
            for i, idx in enumerate(regions)
        ]
        self.assertTrue(_groups._fragments(groups))
        new = _groups._masked(s, groups)
        self.assertEqual(
            {tuple(g.indices) for g in new},
            {tuple(range(10)), tuple(range(10, 25)), tuple(range(25, 40))},
        )
        self.assertEqual(s.ne, len(seen))
        self.assertTrue(all(np.all(x[:10] == 0.5) for x in seen))

    def test_incompatible_fragments_do_not_spend_calls(self):
        s = Search(lambda x: x @ x, 40, [(0.0, 1.0)] * 40, 30000, 7)
        groups = [
            _groups._Group(np.arange(10), v, 10**1.56)
            for v in [1.0e14, 100.0, 1.0, 0.0]
        ]
        self.assertIs(_groups._masked(s, groups), groups)
        groups[-1].contrast = 0.6
        groups[2].contrast = 9.0
        self.assertIs(_groups._masked(s, groups), groups)
        self.assertEqual(s.ne, 0)

    def test_rank_refinement_uses_stored_curvature(self):
        rng = np.random.default_rng(2844)
        h = rng.normal(size=(14, 8))
        matrices = h[:, :, None] * np.eye(8)
        old, vec = _symmetry._lowrank(matrices, rng.normal(size=8))
        updated, direction = _symmetry._lowrank(matrices, vec, precise=True)
        self.assertLessEqual(updated, old + 1.0e-13)
        self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
