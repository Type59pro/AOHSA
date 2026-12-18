"""Directional and short-range search arms."""

import numpy as np

from .._local import curvature, polish, sweep
from ._capture import Capture


class Directional:
    def __init__(self):
        self.visits = 0
        self.local = None

    def partial(self):
        self.local = None
        self.visits = 0

    def _directions(self, s):
        h = (3e-5, 5e-4, 2e-6)[self.visits // 3 % 3]
        matrix, gradient, x, _ = curvature(s, s.x, h)
        values, basis = np.linalg.eigh(matrix)
        self.local = basis.T
        peak = abs(values).max()
        if peak > 0:
            projected = (self.local @ gradient) / np.maximum(abs(values), peak * 1e-8)
            step = -basis @ projected
            s.test(x + step / max(1.0, np.max(abs(step)) / 0.24))

    def __call__(self, s, hunt):
        if hunt.corrected and hunt.basis is not None:
            from ._regions import regions

            return regions(s, hunt)
        if not hunt.structured and s.n >= 6:
            from ._smoothing import smooth

            start = s.ne
            try:
                return smooth(s, hunt)
            finally:
                hunt.counters.smoothed += int(s.ne > start)
        self.visits += 1
        if not np.isfinite(s.best):
            return
        frame = hunt.basis
        if frame is None:
            local = self.visits % 3 != 2 and s.n > 1
            if (
                local
                and s.remaining > 1.08 * s.n * (s.n + 1)
                and (self.local is None or self.visits % 3 == 1)
            ):
                self._directions(s)
            frame = self.local if local and self.local is not None else s.eye
        trial = self.visits - 1
        grid = (33, 23, 45, 17)[trial % 4]
        radius = (0.62, 0.48, 0.12, 0.068, 0.8, 0.003)[trial % 6]
        s.attempt(s.remaining, sweep, frame, grid=grid, radius=radius, keep=2, steps=11)
        if s.remaining > s.n:
            s.attempt(
                s.remaining, polish, high=5e-4, low=1e-8, directions=frame, cycles=1
            )


class Local:
    def __init__(self):
        self.previous = np.inf
        self.visits = 0
        self.restart = False

    def partial(self):
        self.restart = True

    def __call__(self, s, hunt):
        if not np.isfinite(s.best):
            return
        self.visits += 1
        x, y = s.x, s.best
        if self.restart or y >= self.previous:
            if self.visits % 3 == 0:
                x = s.rng.random(s.n)
            else:
                move = s.rng.normal(size=s.n) * 10.0 ** s.rng.uniform(-3.0, -0.6)
                x = np.clip(x + move * (s.rng.random(s.n) < 0.34), 0.0, 1.0)
            y = s.test(x)
            self.restart = False
        if np.isfinite(y) and s.remaining:
            method = Capture(
                s.test, np.zeros(s.n), np.ones(s.n), x, y, s.rng, s.remaining
            )
            method.run()
        self.previous = s.best
