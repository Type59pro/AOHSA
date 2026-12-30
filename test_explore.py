"""Check the gated search strategies and the accounting of early observations."""

import unittest
from types import SimpleNamespace

import numpy as np

from aohsa._search import Search
from aohsa.arms import _forage, _multiscale, _profiles, _symmetry


def make(f, n, limit=30000):
    return Search(f, n, [(0.0, 1.0)] * n, limit, 27)


class TestExtensions(unittest.TestCase):
    def test_reuse_every_forward_sample(self):
        seen = []

        def objective(x):
            seen.append(x[0])
            return abs(x[0] - 0.46)

        s = make(objective, 100)
        s.pending_slice = True
        _forage.advance(s)
        self.assertTrue(s.early_fit)
        self.assertFalse(s.pending_slice)
        self.assertEqual(s.ne, s.forward_calls)
        self.assertLessEqual(s.forward_calls, 24)
        _forage._axis(s, 0)
        self.assertEqual(s.ne, len(seen))
        self.assertEqual(s.recovered_calls, s.forward_calls)
        np.testing.assert_array_equal(sorted(seen[:65]), np.arange(65) / 64.0)
        self.assertIsNone(s.advanced)

    def test_no_early_fit_on_smooth_slice(self):
        s = make(lambda x: x @ x, 100)
        s.pending_slice = True
        _forage.advance(s)
        self.assertFalse(s.early_fit)
        self.assertTrue(s.pending_slice)
        self.assertEqual(s.ne, 24)
        _forage._axis(s, 0)
        self.assertEqual(s.recovered_calls, 24)
        self.assertFalse(s.linear_slice)

    def test_small_allowance(self):
        s = make(lambda x: x @ x, 100, 80)
        _forage.advance(s)
        self.assertEqual(s.ne, 0)
        _multiscale.explore(s)
        self.assertEqual(s.ne, 0)

    def test_roughness(self):
        smooth = make(lambda x: x @ x, 6)
        self.assertFalse(_multiscale.rough(smooth))
        self.assertEqual(smooth.ne, 5)
        kink = make(lambda x: abs(x[0] - 0.5), 6)
        self.assertTrue(_multiscale.rough(kink))
        self.assertEqual(kink.ne, 10)

    def test_block_gate(self):
        a = SimpleNamespace(indices=range(5), allowance=450, contrast=0.02)
        b = SimpleNamespace(indices=range(5, 13), allowance=550, contrast=1.0)
        s = make(lambda x: x @ x, 13, 1000)
        self.assertFalse(_profiles.eligible(s, [a, b]))
        s.batch(np.full((10, 13), 0.5))
        self.assertTrue(_profiles.eligible(s, [a, b]))
        self.assertFalse(_profiles.eligible(s, [b]))
        s.affine_patches = True
        self.assertFalse(_profiles.eligible(s, [a, b]))
        s.affine_patches = False
        a.contrast = 0.6
        self.assertFalse(_profiles.eligible(s, [a, b]))

    def test_unknown_center_in_rotated_frame(self):
        rng = np.random.default_rng(404)
        axes = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        target = rng.uniform(0.395, 0.605, size=6)

        def f(x):
            z = axes @ (x - target)
            return (np.sin(8 * z) ** 2 + z * z).sum()

        s = make(f, 6)
        center = _symmetry._center(s, axes, 210)
        self.assertIsNotNone(center)
        np.testing.assert_allclose(center, target, atol=1e-6)
        self.assertLess(s.ne, 3100)
        self.assertLess(s.test(center), 1e-8)

    def test_uninformative_curvature_is_rejected(self):
        s = make(lambda x: 7.0, 6)
        self.assertFalse(_symmetry.locate(s, 12, 200))
        self.assertEqual(s.best, 7.0)
