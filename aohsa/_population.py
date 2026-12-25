"""One set of evaluated parents shared across arms in fixed-size searches."""

from contextlib import contextmanager

import numpy as np


class Population:
    def __init__(self, s, size):
        self.size = size
        self.points = s.rng.random((size, s.n))
        self.costs = s.batch(self.points)
        self.rebases = 0

    def admit(self, s):
        """Share a better incumbent from any arm without an extra evaluation."""
        if s.best < self.costs.min():
            worst = self.costs.argmax()
            self.points[worst] = s.x
            self.costs[worst] = s.best

    @contextmanager
    def project(self, section, indices, anchor):
        """Reuse the same slots in a new coordinate system.

        Coordinates outside the last group are constant. Resample the
        other slots here to restore diversity, charging every new point.
        """
        # Keep full-sized parents valid if the objective raises during projection.
        points = section.rng.random((self.size, section.n))
        points[0] = section.x
        anchor_cost = section.best
        with section.stage("projection"):
            self.costs[1:] = section.batch(points[1:])
        self.costs[0] = anchor_cost
        self.points = points
        self.rebases += 1
        section.population = self
        try:
            yield
        finally:
            self.admit(section)
            full = np.tile(anchor, (self.size, 1))
            full[:, indices] = self.points
            self.points = full
            section.population = None
