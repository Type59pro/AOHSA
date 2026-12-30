"""An arm with an independent moving centre and a covariance matrix."""

import math

import numpy as np


class Covariance:
    """Adapt shape and scale from ranked Gaussian steps with active covariance updates."""

    def __init__(self):
        self.center = self.previous = None
        self.visited = False
        self.restart_scale = None
        self.initial_batches = 0
        self.accelerated = False
        self.stalled = False
        self.idle = 0

    def partial(self):
        if self.center is not None:
            self.previous = self.matrix
            self.center = None

    def _initialize(self, s):
        n = s.n
        self.center = np.full(n, 0.5) if s.x is None else s.x.copy()
        self.sigma = 0.19
        if self.restart_scale is not None:
            self.sigma = self.restart_scale
            self.restart_scale = None
        elif self.visited:
            self.sigma = 10.0 ** s.rng.uniform(-3.1, -0.5)
            if s.rng.random() < 0.4:
                self.center = s.rng.random(n)
                self.sigma = 0.18
        self.visited = True
        self.iteration = 0
        self.matrix = np.eye(n)
        if self.previous is not None:
            trace = np.trace(self.previous)
            if trace > 1e-20 and np.isfinite(trace):
                self.matrix = 0.75 * self.previous * (n / trace) + 0.25 * self.matrix
            self.previous = None
        self.scale_path = np.zeros(n)
        self.shape_path = np.zeros(n)
        count = int(4 + 3 * math.log(n))
        self.count = (
            s.population.size if s.population is not None else count + count % 2
        )
        self.parents = self.count // 2
        ranks = math.log(self.parents + 0.5) - np.log(np.arange(self.count) + 1)
        positive = ranks[: self.parents]
        self.weights = positive / positive.sum()
        mass = self.mass = 1 / (self.weights @ self.weights)
        self.cs = (mass + 2) / (n + mass + 5)
        self.damping = 1 + 2 * max(0.0, math.sqrt((mass - 1) / (n + 1)) - 1) + self.cs
        self.cc = (4 + mass / n) / (n + 4 + 2 * mass / n)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + mass)
        cm = self.cm = min(
            1 - self.c1, 2.0 * (mass - 2 + 1 / mass) / ((n + 2) ** 2 + mass)
        )
        self.expected = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        negative = ranks[self.parents :]
        negative = negative / abs(negative.sum())
        eff = 1 / (negative @ negative)
        # Limit the negative contribution, including in low dimensions.
        factor = min(
            1 + self.c1 / max(1e-12, cm),
            1 + 2 * eff / (mass + 2),
            (1 - self.c1 - cm) / max(n * cm, 1e-12),
        )
        self.signed = np.concatenate([self.weights, factor * negative])

    def accelerate(self, factor):
        """Learn the local shape within the limited lifetime of a restart."""
        self.cm = min(0.26, factor * self.cm)
        self.accelerated = True

    def _move(self, direction, whitened):
        n = len(direction)
        self.iteration += 1
        self.center = np.clip(self.center + self.sigma * direction, 0.0, 1.0)
        cs, cc = self.cs, self.cc
        self.scale_path *= 1 - cs
        self.scale_path += math.sqrt(cs * (2 - cs) * self.mass) * whitened
        speed = np.linalg.norm(self.scale_path) / self.expected
        change = math.exp(min(1.0, cs / self.damping * (speed - 1)))
        self.sigma = min(0.7, max(1e-17, self.sigma * change))
        threshold = math.sqrt(1 - (1 - cs) ** (2 * self.iteration)) * (
            1.4 + 2 / (n + 1)
        )
        update = speed < threshold
        self.shape_path *= 1 - cc
        if update:
            self.shape_path += math.sqrt(cc * (2 - cc) * self.mass) * direction
        return update

    def opening(self, s):
        """Start from the ranked parents and release the budget on stagnation."""
        self._initialize(s)
        elite = s.population.costs.argsort()[: self.parents]
        self.center = self.weights @ s.population.points[elite]
        self.damping *= 0.75
        if self.initial_batches:
            # Early batches shrink the elite estimate toward the box centre.
            self.center = 0.5 + 0.4 * (self.center - 0.5)
            self.sigma = 0.075
            resolution = min(1.0, s.n / self.parents)
            self.mix = 0.4 * resolution
            self.momentum = 0.38 * resolution
            self.velocity = np.zeros(s.n)
        else:
            self.sigma = 0.085
        self.resume(s)

    def resume(self, s):
        """Continue the same opening after measuring coordinate interactions."""
        self._sample(s, mirrored=True)

    def _orthogonalize(self, directions):
        # Keep Gaussian lengths. More than d pairs require separate frames.
        n = directions.shape[1]
        for j in range(0, len(directions), n):
            block = directions[j : j + n]
            frame, _ = np.linalg.qr(block.T, mode="reduced")
            block[:] = frame.T * np.linalg.norm(block, axis=1)[:, None]

    def _pair_step(self, step, noise, values):
        """Blend rank selection with a bounded slope from evaluated pairs."""
        if not np.isfinite(values).all():
            return step
        pairs = self.parents
        with np.errstate(over="ignore"):
            delta = values[:pairs] - values[-pairs:]
        if not np.isfinite(delta).all():
            return step
        limit = max(1e-60, 2.5 * np.median(np.abs(delta)))
        direction = -(np.clip(delta, -limit, limit) @ noise[:pairs])
        norm = np.linalg.norm(direction)
        if norm <= 1e-50 or not np.isfinite(norm):
            return step
        direction *= np.linalg.norm(step) / norm
        return (1 - self.mix) * step + self.mix * direction

    def __call__(self, s, hunt):
        if self.center is None:
            self._initialize(s)
        self._sample(s, mirrored=False)

    def _sample(self, s, *, mirrored):
        if mirrored:
            patience = self.count * (8 + math.sqrt(s.n))
            last = s.ne - self.idle
        while s.remaining:
            early = mirrored and self.iteration < self.initial_batches
            eig, basis = np.linalg.eigh(self.matrix)
            radii = np.sqrt(np.maximum(eig, eig[-1] * 1e-14 + 1e-30))
            if self.sigma * radii[-1] < 1e-14:
                return
            axes = basis * radii
            if self.accelerated and eig[0] < 0.0:
                # A strong negative rank update can leave an indefinite matrix.
                # Carry the same positive spectrum used for sampling forward.
                self.matrix = axes @ axes.T
            noise = s.rng.standard_normal((self.count, s.n))
            if mirrored:
                if early:
                    self._orthogonalize(noise[: self.parents])
                # Pair directions within the batch. Odd sizes keep one free draw.
                noise[-self.parents :] = -noise[: self.parents]
            steps = noise @ axes.T
            trials = np.clip(self.center + self.sigma * steps, 0.0, 1.0)
            if mirrored and np.any((trials == 0) | (trials == 1)):
                # Box clipping breaks symmetry. Learn from the evaluated steps.
                steps = (trials - self.center) / self.sigma
                noise = (steps @ basis) / radii
            before = s.best
            values = s.batch(trials[: s.remaining])
            if len(values) < self.count:
                return
            if mirrored:
                if s.best < before:
                    last = s.ne
                elif s.ne - last >= patience:
                    self.stalled = True
                    return
                self.idle = s.ne - last

            order = values.argsort()
            elite = order[: self.parents]
            step = self.weights @ noise[elite]
            if early:
                step = self._pair_step(step, noise, values)
            direction = axes @ step
            if early:
                origin = self.center
                self.velocity = self.momentum * self.velocity + self.sigma * direction
            update = self._move(direction, basis @ step)
            if early:
                # Keep the paths and covariance tied to the measured step.
                self.center = np.clip(origin + 1.88 * self.velocity, 0.0, 1.0)
            weights = self.signed.copy()
            tail = noise[order[self.parents :]]
            weights[self.parents :] *= s.n / (
                np.einsum("ij,ij->i", tail, tail) + 1e-100
            )
            correction = 0.0 if update else self.cc * (2 - self.cc)
            carry = 1 - self.c1 * (1 - correction) - self.cm * self.signed.sum()
            selected = steps[order]
            matrix = (
                carry * self.matrix
                + self.c1 * np.outer(self.shape_path, self.shape_path)
                + self.cm * ((weights * selected.T) @ selected)
            )
            self.matrix = 0.5 * (matrix + matrix.T)
