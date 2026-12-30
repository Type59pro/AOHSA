"""Regression tests for block structure and the optional preview."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._population import Population
from aohsa._search import Search, UnreliableModel
from aohsa.arms import _blocks, _chords, _terrain


class BlockTests(unittest.TestCase):
    def make(self, n, f, size=30):
        self.calls = 0

        def observe(x):
            self.assertTrue(np.all((x >= 0) & (x <= 1)))
            self.calls += 1
            return f(x)

        s = Search(
            observe,
            n,
            (np.zeros(n), np.ones(n)),
            size * (1000 if size == 30 else 3000),
            153,
        )
        with s.stage("initialization"):
            s.population = Population(s, size)
        s.round_best = [s.best]
        return s

    def check(self, s):
        self.assertEqual(self.calls, s.ne)
        self.assertEqual(s.ne, sum(s.counts.values()))
        self.assertEqual(s.ne // s.population.size, len(s.round_best))
        self.assertLessEqual(s.ne, s.budget)
        self.assertTrue(all(b <= a for a, b in zip(s.round_best, s.round_best[1:])))

    def test_noncontiguous(self):
        s = self.make(6, lambda x: sum((x[:3] + x[3:]) ** 2))
        with s.stage("terrain"):
            groups = _blocks._groups(s, np.full(6, 0.5))
        self.assertEqual([g.tolist() for g in groups], [[0, 3], [1, 4], [2, 5]])
        self.assertEqual(s.counts["terrain"], 1 + 6 + 6 + 4 + 2)
        self.check(s)

    def test_early_dense_rejection(self):
        s = self.make(30, lambda x: x.sum() ** 2)
        with s.stage("terrain"):
            self.assertIsNone(s.attempt(1200, _blocks.local_frame, s.x))
        self.assertEqual(s.counts["terrain"], 61)
        self.check(s)

    def test_central_matrices(self):
        H = np.diag([1.0, 2.0, 3.0, 4.0])
        H[0, 3] = H[3, 0] = 0.9
        s = self.make(4, lambda x: 0.5 * x @ H @ x)
        groups = [np.array([0, 3]), np.array([1]), np.array([2])]
        with s.stage("terrain"):
            tables = list(_blocks._measure(s, np.zeros(4), groups, h=1e-3))
        for g, m in zip(groups, tables):
            np.testing.assert_allclose(m / 1e-6, H[np.ix_(g, g)], atol=1e-8)
        self.assertEqual(s.counts["terrain"], 11)
        self.check(s)

    def test_retry_only_failed_block(self):
        s = self.make(6, lambda x: sum((x[:3] + x[3:]) ** 2))
        with (
            s.stage("terrain"),
            patch.object(
                _blocks,
                "joint",
                side_effect=[UnreliableModel(), np.eye(2), np.eye(2), np.eye(2)],
            ) as fit,
        ):
            frame = _blocks.local_frame(s, np.full(6, 0.4))
        self.assertEqual(fit.call_count, 4)
        np.testing.assert_allclose(frame, np.eye(6))
        self.assertEqual(s.counts["terrain"], 19 + 3 * 19 + 3 * 7)
        self.check(s)

    def test_bad_tile(self):
        s = self.make(30, lambda x: np.inf)
        with s.stage("chords"), self.assertRaises(UnreliableModel):
            _blocks.sparse_leading(s)
        self.assertEqual(s.counts["chords"], 252)
        self.check(s)

    def test_tile_and_axis_allowance(self):
        s = self.make(30, lambda x: np.sum((x - 0.3) ** 8))
        with s.stage("chords"):
            self.assertTrue(_blocks.sparse_leading(s))
            self.assertEqual(s.ne, 282)
            basis = s.attempt(9540 - 252, _blocks.leading_frame)
            np.testing.assert_allclose(basis, np.eye(30))
        self.assertEqual(s.counts["chords"], 252 + 3472 + 5 * 427)
        self.check(s)

    def test_dense_uses_original_fit(self):
        q = np.linalg.qr(np.random.default_rng(10).normal(size=(30, 30)))[0]
        s = self.make(30, lambda x: np.sum((q @ (x - 0.2)) ** 8))
        with (
            s.stage("chords"),
            patch.object(_chords, "_axes", side_effect=UnreliableModel()) as fit,
        ):
            s.attempt(24000, _chords._attempt, 2, 8, True)
            fit.assert_called_once_with(s, 2)
        self.assertEqual(s.counts["chords"], 252)
        self.check(s)

    def test_clean_chord_enables_gate(self):
        s = self.make(30, lambda x: np.sum((x - 0.25) ** 8))
        with patch.object(_chords, "_attempt") as fit:
            _chords.search(s, 25000)
            self.assertTrue(fit.call_args.args[-1])
        self.check(s)

    def test_noisy_chord_keeps_dense_fit(self):
        s = self.make(30, lambda x: np.sum((x - 0.25) ** 8))

        def evidence(s, residuals):
            residuals.extend([1.0e-7, 5.0e-5])
            return 8

        with (
            patch.object(_chords, "_evidence", evidence),
            patch.object(_chords, "_attempt") as fit,
        ):
            _chords.search(s, 25000)
            self.assertFalse(fit.call_args.args[-1])
        self.check(s)

    def test_long_skips_tile(self):
        s = self.make(30, lambda x: np.sum((x - 0.3) ** 8), 100)
        with (
            patch.object(_blocks, "sparse_leading") as tile,
            patch.object(_chords, "_axes", side_effect=UnreliableModel()),
        ):
            s.attempt(30000, _chords._attempt, 2, 8, True)
            tile.assert_not_called()
        self.check(s)

    def test_preview_reuses_prefix(self):
        s = self.make(100, lambda x: x @ x)
        u = np.ones(100) / 10
        with (
            s.stage("terrain"),
            patch.object(_terrain, "_trend", return_value=(u, 0.1)),
            patch.object(_terrain, "_preview") as probe,
            patch.object(_terrain, "_scout"),
        ):
            _terrain._bearing(s, 1720, scout=True, room=63)
        self.assertEqual(
            [len(call.args[1]) for call in probe.call_args_list], [750, 1320]
        )
        self.assertEqual(s.counts["terrain"], 8600)
        self.check(s)


if __name__ == "__main__":
    unittest.main()
