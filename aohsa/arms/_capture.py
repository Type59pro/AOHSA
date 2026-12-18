"""Bounded probes for AOHSA. Only objective values are required."""

import numpy as np


class _StopCapture(Exception):
    """Local allowance consumed. The caller still owns the global budget."""


class Capture:
    """Probe in unit coordinates; retain improvements from every evaluation."""

    def __init__(self, evaluate, lower, upper, point, value, rng, allowance):
        self.evaluate = evaluate
        self.lower, self.upper = lower, upper
        self.width = upper - lower
        self.active = self.width > 0
        self.n = int(self.active.sum())
        self.point, self.value = point.copy(), value
        self.rng = rng
        self.remaining = allowance

    def _unit_best(self):
        return (self.point - self.lower)[self.active] / self.width[self.active]

    def _raw_probe(self, point):
        if self.remaining <= 0:
            raise _StopCapture
        self.remaining -= 1
        value = self.evaluate(point)
        if value < self.value:
            self.point, self.value = point.copy(), value
        return value

    def _probe(self, x):
        point = self.lower.copy()
        point[self.active] += self.width[self.active] * x
        return self._raw_probe(np.clip(point, self.lower, self.upper))

    def _scout(self):
        """Try both sides of a coordinate, stopping at the first improvement."""
        x, value = self._unit_best(), self.value
        for radius in (0.04, 0.012, 0.003, 0.09, 0.025, 0.006, 0.001):
            for j in self.rng.permutation(self.n):
                step = radius * self.rng.uniform(0.5, 1.5)
                for sign in (1, -1):
                    trial = x.copy()
                    trial[j] = np.clip(x[j] + sign * step, 0, 1)
                    f = self._probe(trial)
                    if f < value:
                        x, value = trial, f
                        break

    def _quadratic_step(self):
        """Fit diagonal and mixed curvature using inward one-sided differences."""
        n = self.n
        # Leave room for at least one slope estimate in the next phase.
        if self.remaining < n * (n + 3) // 2 + n + 6:
            return
        x, value = self._unit_best(), self.value
        h = np.where(x < 0.5, 1e-4, -1e-4)
        delta, gradient = np.empty(n), np.empty(n)
        curvature = np.empty((n, n))
        for i in range(n):
            y = x.copy()
            y[i] += h[i]
            delta[i] = self._probe(y) - value
            if not np.isfinite(delta[i]):
                return
            for j in range(i + 1):
                z = y.copy()
                z[j] += h[j]
                mixed = self._probe(z) - value - delta[i] - delta[j]
                curvature[i, j] = curvature[j, i] = mixed / (h[i] * h[j])
            gradient[i] = delta[i] / h[i] - 0.5 * curvature[i, i] * h[i]
        if not np.isfinite(curvature).all():
            return
        # Absolute curvature keeps the step downhill even at a saddle.
        eigenvalues, basis = np.linalg.eigh(curvature)
        floor = max(1e-10, np.max(np.abs(eigenvalues)) * 1e-10)
        step = basis @ ((basis.T @ gradient) / np.maximum(abs(eigenvalues), floor))
        step /= max(1, np.max(np.abs(step)) / 0.15)
        for factor in (1, 0.5, 0.25, 0.125, 0.0625):
            if self._probe(x - factor * step) < value:
                break

    def _secant_search(self):
        """Estimate slopes by probing; update inverse curvature with BFGS."""
        x, value = self._unit_best(), self.value
        identity = np.eye(self.n)
        inverse = previous_x = previous_gradient = None
        iteration = 0
        while self.remaining:
            gradient = np.empty(self.n)
            for j in range(self.n):
                h = 1e-8 if x[j] < 0.5 else -1e-8
                trial = x.copy()
                trial[j] += h
                gradient[j] = (self._probe(trial) - value) / h
            if not np.isfinite(gradient).all():
                return
            if inverse is None:
                inverse = identity * (0.02 / max(1e-20, np.linalg.norm(gradient)))
            else:
                s = x - previous_x
                y = gradient - previous_gradient
                sy = y @ s
                if sy > 1e-15:
                    if iteration == 1:
                        inverse = identity * (sy / (y @ y))
                    hy = inverse @ y
                    inverse += (
                        (1 + y @ hy / sy) * np.outer(s, s)
                        - np.outer(s, hy)
                        - np.outer(hy, s)
                    ) / sy
            previous_x, previous_gradient = x, gradient
            iteration += 1
            direction = -inverse @ gradient
            direction /= max(1, np.max(abs(direction)) / 0.1)
            slope = direction @ gradient
            if slope >= 0 or not np.isfinite(slope):
                return
            # Backtrack with a safeguarded parabolic fit along this direction.
            t = 1.0
            for _ in range(20):
                trial = np.clip(x + t * direction, 0, 1)
                f = self._probe(trial)
                if f < value:
                    x, value = trial, f
                    break
                # With a subnormal slope even a downhill step can predict
                # exactly zero improvement. On a plateau there is then no
                # parabola to fit, and evaluating 0/0 would poison the trial.
                decrease = -float(t) * float(slope)
                if decrease == 0:
                    return
                t *= np.clip(0.5 * decrease / (f - value + decrease), 0.1, 0.5)
            else:
                return

    def run(self):
        if not self.n or not np.isfinite(self.value):
            return
        try:
            self._scout()
            self._quadratic_step()
            self._secant_search()
        except _StopCapture:
            pass
