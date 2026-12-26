"""Arm names and counters shared across coordinate groups."""

import numpy as np

ARMS = ("differential", "covariance", "directional", "local")


class Counters:
    """Aggregate diagnostic events across groups without double charging calls."""

    def __init__(self):
        self.visits = np.zeros(4, dtype=int)
        self.gains = np.zeros(4, dtype=int)
        self.resets = np.zeros(4, dtype=int)
        self.measured = 0
        self.oriented = 0
        self.groups = 0
        self.radial = self.valleys = self.plateaus = 0
        self.probes = self.skipped = 0
        self.expanded = self.protected = self.smoothed = 0
        self.opening = 0
        self.probe_cost = 0
        self.reused = 0

    def report(self):
        return {
            "opening": self.opening,
            "visits": self.visits.tolist(),
            "gains": self.gains.tolist(),
            "resets": self.resets.tolist(),
            "measured": self.measured,
            "oriented": self.oriented,
            "groups": self.groups,
            "radial": self.radial,
            "valleys": self.valleys,
            "plateaus": self.plateaus,
            "probes": self.probes,
            "skipped": self.skipped,
            "expanded": self.expanded,
            "protected": self.protected,
            "smoothed": self.smoothed,
        }
