"""The differential arm keeps its parents and successful steps between visits."""

import numpy as np


def _prey(population, order):
    """Keep the best prey. Pick other good, well-separated targets."""
    candidates = population[order[: max(4, round(0.26 * len(order)))]]
    chosen = [0]
    weight = np.linspace(1.0, 0.35, len(candidates))
    distances = np.full(len(candidates), np.inf)
    for _ in range(3):
        diff = candidates - candidates[chosen[-1]]
        distances = np.minimum(distances, np.einsum("ij,ij->i", diff, diff))
        chosen.append((distances * weight).argmax())
    return candidates[chosen]


def _donors(rng, size, archive_size, order):
    """Two distinct difference donors, both distinct from the parent."""
    parent = np.arange(size)
    # Invert a triangular CDF over all ranks except the parent's.
    ranks = np.empty_like(order)
    ranks[order] = parent
    draw = ((size - 1) * (1 - np.sqrt(rng.random(size)))).astype(int)
    draw += draw >= ranks
    a = order[draw]
    b = rng.integers(size + archive_size - 2, size=size)
    b += b >= np.minimum(a, parent)
    b += b >= np.maximum(a, parent)
    return a, b


class _History:
    """Gain-weighted Lehmer means for each successful generation."""

    def __init__(self):
        self.bank = np.tile([0.5, 0.77], (9, 1))
        self.cursor = 0

    def draw(self, rng, size):
        parameters = self.bank[rng.integers(len(self.bank), size=size)]
        scale = parameters[:, 0] + 0.1 * rng.standard_cauchy(size)
        while (negative := np.flatnonzero(scale <= 0)).size:
            scale[negative] = parameters[negative, 0] + 0.1 * rng.standard_cauchy(
                len(negative)
            )
        crossing = parameters[:, 1] + rng.normal(0.0, 0.1, size)
        return np.minimum(scale, 1.0), np.clip(crossing, 0.0, 1.0)

    def update(self, scale, crossing, gain):
        # A move from an infeasible parent can have infinite absolute gain.
        if not np.isfinite(gain).all():
            gain = np.isinf(gain).astype(float)
        gain = gain / max(np.max(gain), np.finfo(float).tiny)
        for j, values in enumerate((scale, crossing)):
            weight = gain @ values
            if weight > 0.0:
                self.bank[self.cursor, j] = gain @ (values * values) / weight
        self.cursor = (self.cursor + 1) % len(self.bank)


class Differential:
    def __init__(self):
        self.points = None
        self.history = _History()
        self.renew = False
        self.fraction = 0.71
        self.expanded = False
        self.last_replacement = None

    def partial(self):
        # Delay all the actual work until the next scheduled visit.
        self.renew = self.points is not None

    def _reseed(self, s, hunt):
        """Retain leaders, displaced parents, and the learned parameter bank."""
        rng = s.rng
        fraction = self.fraction
        count = min(s.remaining, max(1, round(fraction * len(self.points))))
        ids = np.argsort(-self.costs)[:count]
        shape = (count, s.n)
        radius = 10.0 ** rng.uniform(-3.5, -0.62, (count, 1))
        mask = rng.random(shape) < rng.uniform(0.15, 1.0, (count, 1))
        steps = radius * rng.normal(size=shape) * mask
        if hunt.basis is not None:
            steps = steps @ hunt.basis
        trials = s.x + steps
        if len(self.archive) > 5:
            n = count // 3
            parents = self.archive[rng.integers(len(self.archive), size=n)]
            trials[:n] = parents + radius[:n] * rng.normal(size=(n, s.n))
        if fraction < 0.5:
            trials = s.x + steps * 0.22
        else:
            trials[::4] = rng.random((len(trials[::4]), s.n))
        trials = np.clip(trials, 0.0, 1.0)
        self.costs[ids] = s.batch(trials)
        self.points[ids] = trials
        self.renew = False

    def _broaden(self, s, hunt, target):
        if self.expanded:
            return
        self.expanded = True
        count = min(s.remaining, round(target) - len(self.points))
        if count > 0:
            fresh = s.rng.random((count, s.n))
            values = s.batch(fresh)
            self.points = np.concatenate([self.points, fresh])
            self.costs = np.concatenate([self.costs, values])
            hunt.counters.expanded += 1

    def _generate(self, s, hunt, order):
        rng = s.rng
        x = self.points
        size = len(x)
        phase = hunt.phase
        scale, cross = self.history.draw(rng, size)
        elite = max(2, round(size * (0.15 - 0.07 * phase)))
        guide = x[order[rng.integers(elite, size=size)]]
        if phase < 0.7:
            # The four separated prey here are targets inside this one arm.
            prey = _prey(x, order)[rng.permutation(size) % 4]
            guide += 0.06 * (1 - phase) * (prey - guide)
        a, b = _donors(rng, size, len(self.archive), order)
        peer = np.concatenate((x, self.archive))[b] if len(self.archive) else x[b]
        diff = scale[:, None] * (guide - x + x[a] - peer)
        mask = rng.random(x.shape) < cross[:, None]
        mask[np.arange(size), rng.integers(s.n, size=size)] = True
        step = diff * mask
        if hunt.basis is not None:
            orient = rng.random(size) < 0.78
            step[orient] = ((diff[orient] @ hunt.inverse) * mask[orient]) @ hunt.basis
        trial = x + step
        trial = np.where(
            trial > 1.0, 0.5 * (1 + x), np.where(trial < 0.0, 0.5 * x, trial)
        )
        return trial, scale, cross

    def __call__(self, s, hunt):
        pool = s.population
        if pool is not None:
            # All arms share these slots. There is no external donor archive.
            if self.points is None:
                self.points, self.costs = pool.points, pool.costs
                self.archive = np.empty((0, s.n))
        else:
            initial = min(hunt.horizon / 132, 4 * s.n)
            if self.points is None:
                population = s.rng.random((max(10, round(initial)), s.n))
                if s.x is not None:
                    population[0] = s.x
                self.costs = s.batch(population)
                self.points = population
                self.archive = np.empty((0, s.n))
            if hunt.broad:
                initial = min(hunt.horizon / 99, 9 * s.n)
                self._broaden(s, hunt, initial)
        # Let recent replacements propagate before resetting a broad search.
        if (
            hunt.broad
            and self.renew
            and self.last_replacement is not None
            and s.ne - self.last_replacement < max(2 * hunt.unit, 0.17 * hunt.horizon)
        ):
            self.renew = False
            hunt.counters.protected += 1
        if self.renew:
            self._reseed(s, hunt)
        independent = hunt.broad and hunt.phase < 0.58
        if not independent and s.best < self.costs.min():
            worst = self.costs.argmax()
            self.points[worst], self.costs[worst] = s.x, s.best

        while s.remaining:
            order = self.costs.argsort()
            if pool is None:
                phase = hunt.phase**0.62 if hunt.broad else hunt.phase
                floor = 10 if hunt.broad else 7
                size = max(floor, round((1 - phase) * initial + floor * phase))
                if size < len(order):
                    self.points = self.points[order[:size]]
                    self.costs = self.costs[order[:size]]
                    order = np.arange(size)
            trial, scale, cross = self._generate(s, hunt, order)
            values = s.batch(trial[: s.remaining])
            ids = np.flatnonzero(values < self.costs[: len(values)])
            if len(ids):
                self.last_replacement = s.ne
                if pool is None:
                    self.archive = np.concatenate([self.archive, self.points[ids]])
                    cap = round(1.8 * len(self.points))
                    if len(self.archive) > cap:
                        self.archive = self.archive[
                            s.rng.choice(len(self.archive), cap, replace=False)
                        ]
                with np.errstate(over="ignore"):
                    gain = self.costs[ids] - values[ids]
                self.history.update(scale[ids], cross[ids], gain)
                self.points[ids], self.costs[ids] = trial[ids], values[ids]
