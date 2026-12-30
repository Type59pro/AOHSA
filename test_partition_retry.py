"""Check the budget-limited partition retry."""

import unittest
from unittest.mock import patch

import numpy as np

from aohsa._search import Search
from aohsa.arms import _blocks


class PartitionVerification(unittest.TestCase):
    def state(self, cap):
        return Search(lambda x: x @ x, 6, [(0.0, 1.0)] * 6, cap, 87)

    def test_keep_stencils_in_reserve(self):
        parts = [np.arange(2), np.arange(2, 6)]
        budget = 3 * (1 + 6 + 20)
        s = self.state(budget)
        with (
            patch.object(_blocks, "_groups", return_value=parts) as detect,
            patch.object(
                _blocks, "joint", side_effect=lambda a, **kw: np.eye(a.shape[1])
            ),
        ):
            _blocks.local_frame(s, np.full(6, 0.5), interior=True)
        self.assertEqual(detect.call_count, 1)
        self.assertEqual(s.ne, budget)

    def test_second_site_is_charged(self):
        visits = []

        def detect(s, x):
            s.test(x)
            visits.append(x.copy())
            return (
                [np.arange(2), np.arange(2, 6)]
                if len(visits) == 1
                else [np.arange(3), np.arange(3, 6)]
            )

        s = self.state(100)
        with (
            patch.object(_blocks, "_groups", detect),
            patch.object(
                _blocks, "joint", side_effect=lambda a, **kw: np.eye(a.shape[1])
            ),
        ):
            _blocks.local_frame(s, np.full(6, 0.7), interior=True)
        self.assertEqual(s.ne, 2 + 3 * (1 + 12 + 12))
        self.assertEqual(len(visits), 2)
        self.assertTrue(
            np.linalg.norm(visits[0] - 0.5) > np.linalg.norm(visits[1] - 0.5)
        )


if __name__ == "__main__":
    unittest.main()
