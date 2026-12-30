"""Allocate bounded, measured visits to four persistent search states."""

import numpy as np

from ._contact import Directional, Local
from ._covariance import Covariance
from ._differential import Differential
from ._orientation import estimate

OPERATORS = (Differential, Covariance, Directional, Local)


class Hunt:
    def __init__(self, s, counters, covariance=None):
        self.s = s
        self.counters = counters
        self.start = self.last = self.restart = s.ne
        self.horizon = s.remaining
        self.unit = max(28, round(min(88 * s.n, max(10 * s.n, 0.021 * self.horizon))))
        if s.population is not None:
            self.unit = max(self.unit, s.population.size)
        self.operators = [kind() for kind in OPERATORS]
        if covariance is not None:
            self.operators[1] = covariance
        self.iteration = 0
        self.spent = np.zeros(4, dtype=int)
        self.recent = np.zeros(4)
        self.rates = np.full(4, 0.4)
        self.strikes = np.zeros(4)
        self.ready = np.zeros(4, dtype=int)
        self.basis = self.inverse = None
        self.alignment = None
        self.plateau = False
        self.irregular = False
        self.subspace = None
        self.structured = False
        self.prepaid = 0
        self.corrected = False
        self.memory = []
        self.stale = 0
        self.last_seen = np.zeros(4)
        self.reward = np.full(4, 0.35)
        self.scale = None

    @property
    def phase(self):
        return (self.s.ne - self.start - self.prepaid) / self.horizon

    def _fit(self):
        s = self.s
        if not (s.n >= 2 and s.remaining > 20 * s.n * (s.n + 1)):
            return
        self.counters.measured += 1
        with s.stage("orientation"), s.numerics():
            result = s.attempt(0.2 * s.remaining, estimate, self)
        if result is not None:
            self.basis, self.inverse = result
            self.counters.oriented += 1

    @property
    def broad(self):
        """Give unstructured problems room for an independent population."""
        return self.iteration >= 3 and self.s.n >= 6 and not self.structured

    def _weights(self):
        if self.basis is not None:
            target = np.array([0.39, 0.10, 0.38, 0.13])
        elif self.broad and self.phase < 0.57:
            target = np.array([0.89, 0.05, 0.03, 0.03])
        elif self.broad:
            target = np.array([0.49, 0.31, 0.08, 0.12])
        else:
            target = np.array([0.51, 0.22, 0.12, 0.15])
        if self.phase > 0.82:
            target = np.array([0.21, 0.21, 0.33, 0.25])
        return target

    def _priorities(self):
        target = self._weights()
        warm = 0.47 if self.broad else 0.27
        if self.s.population is not None and self.phase >= 0.5 * warm:
            age = np.minimum((self.iteration - self.last_seen) / 12, 1)
            utility = 0.55 * self.reward + 0.45 * self.rates
            utility = (utility + 0.11 * age) ** 2 / (1 + 0.10 * self.strikes)
            target = 0.56 * target + 0.44 * utility / max(1e-15, utility.sum())
            return target * (self.recent.sum() + 1) - self.recent
        if self.phase < warm:
            return -(self.spent + 1) / target
        learned = self.rates**2
        learned /= learned.sum()
        target = 0.63 * target / target.sum() + 0.37 * learned
        # Fund the largest shortfall relative to recently consumed calls.
        return target * (self.recent.sum() + 1) - self.recent

    def _select(self):
        if self.iteration < len(self.operators):
            return self.iteration
        eligible = self.ready <= self.iteration
        if not eligible.any():
            return 0
        return np.argmax(np.where(eligible, self._priorities(), -np.inf))

    def _score(self, i, old, before, calls):
        effort = calls / self.unit
        if self.s.best < old:
            self.last = self.s.ne
            self.stale = 0
            self.strikes[i] = 0.0
            records = len(self.s.steps) - before
            score = 0.58 + 0.42 * min(1.0, records / (6 * max(0.35, effort)))
        else:
            self.strikes[i] += max(0.4, effort)
            score = 0.04
        self.rates[i] += (1 - 0.77 ** max(0.7, effort)) * (score - self.rates[i])
        if self.s.population is not None:
            self.last_seen[i] = self.iteration
            gain = (old - self.s.best) / max(effort, 0.25) if np.isfinite(old) else 0
            quality = 0.0
            if gain > 0 and np.isfinite(gain):
                if self.scale is None:
                    self.scale = gain
                quality = gain / (gain + self.scale)
                self.scale = 0.72 * self.scale + 0.28 * gain
            self.reward[i] = 0.67 * self.reward[i] + 0.33 * quality
        self.recent *= 0.92**effort
        self.recent[i] += effort

    def _renew(self):
        if self.phase < 0.19:
            return
        stalled = min(self.s.ne - self.restart, self.s.ne - self.last)
        if stalled < max(0.064 * self.horizon, 2.5 * self.unit):
            return
        priority = self.strikes + 0.4 * (1 - self.rates)
        i = np.argmax(priority)
        if self.s.population is not None:
            self.stale += 1
            spread = np.sqrt(self.s.population.points.var(axis=0).mean())
            self.restart = self.s.ne
            if (self.stale == 1 and spread > 0.012) or self.phase > 0.92:
                # Switch arms first when enough different parents remain.
                self.ready[i] = self.iteration + 3
                self.recent[i] *= 1.1
                self.counters.protected += 1
                return
            if spread < 0.012 and self.stale <= 2:
                i = 0 if self.stale == 1 else 1
            if i == 0:
                self.operators[i].fraction = 0.32 if self.stale <= 2 else 0.70
            if i == 1 and self.stale <= 2:
                self.operators[i].restart_scale = float(np.clip(spread, 0.001, 0.06))
        self.operators[i].partial()
        self.ready[i] = 0
        self.rates[i] = 0.39
        self.strikes[i] = 0.0
        self.counters.resets[i] += 1
        self.restart = self.s.ne

    def _visit(self, i):
        s = self.s
        operator, cap = self.operators[i], self.unit
        if s.population is not None and i < 2:
            # Budget whole batches where possible. The last one can be partial.
            cap -= cap % s.population.size
        # A full local measurement needs a quadratic number of calls.
        args = (self,)
        if i == 2:
            if self.plateau:
                from ._plateaus import cross

                self.plateau = False
                self.counters.plateaus += 1
                operator, cap = cross, 0.58 * s.remaining
            elif self.alignment is not None:
                from ._consensus import follow

                if self.alignment.tangent is None:
                    self.counters.radial += 1
                else:
                    self.counters.valleys += 1
                operator, args = follow, (self.alignment,)
                self.alignment = None
                cap = min(0.34 * self.horizon, 23 * s.n * (s.n + 1) + 540)
            elif self.horizon > 9 * s.n * (s.n + 2):
                cap = max(cap, min(0.09 * self.horizon, s.n * (s.n + 49)))
        if i == 3:
            cap = max(cap, min(0.095 * self.horizon, s.n * (s.n + 54)))
        old, start, before = s.best, s.ne, len(s.steps)
        try:
            with s.stage("population"), s.numerics():
                s.attempt(cap, operator, *args)
                if s.ne == start:
                    # Empty moves, including a degenerate covariance matrix,
                    # cannot claim an entire block of evaluations.
                    self.ready[i] = self.iteration + 5
                    s.test(s.rng.random(s.n))
        finally:
            calls = s.ne - start
            if calls:
                s.arm_counts[i] += calls
                self.spent[i] += calls
                self.counters.visits[i] += 1
                self.counters.gains[i] += int(s.best < old)
        if s.population is not None:
            s.population.admit(s)
        self._score(i, old, before, calls)

    def resume(self, s):
        """Rebase visit clocks on the new section and use its fresh parents."""
        shift = s.ne - self.offset
        self.s = s
        self.start += shift
        self.last += shift
        self.restart += shift
        self.horizon = s.ne - self.start + s.remaining
        self.operators[0].last_replacement = None
        self.operators[3].previous = s.best
        self.alignment = None

    def suspend(self):
        """Keep learned directions and step histories, releasing the shared slots."""
        self.offset = self.s.ne
        self.operators[0].points = self.operators[0].costs = None
        self.s = None

    def _bound_handoff(self):
        """Give a smooth, constrained trajectory more projected updates."""
        s = self.s
        if (
            self.structured
            or s.x is None
            or s.remaining < 5 * s.n
            or not s.counts.get("roughness", 0)
            or s.rough_search
        ):
            return False
        if (
            s.ne >= 0.8 * s.budget
            and len(s.steps) >= 10 * s.n
            and np.count_nonzero((s.x < 1e-12) | (s.x > 1 - 1e-12)) >= 0.2 * s.n
        ):
            return True
        # In a tight budget, start earlier if accepted steps are frequent
        # and the measured axial curvature has little variation. With more
        # time per coordinate pair, require a smooth central stencil as well.
        return (
            s.ne >= 0.55 * s.budget
            and len(s.steps) >= 0.025 * s.ne
            and getattr(s, "axis_change", np.inf) < 0.25
            and (s.budget <= 6 * s.n * s.n or s.counts["roughness"] == 4)
        )

    def run(self, *, explore=False):
        allow_handoff = (
            explore
            and self.s.population is not None
            and self.s.n >= 40
            and self.s.budget < 1500 * self.s.population.size
        )
        start_spent = int(self.spent.sum())
        s = self.s
        pending = (
            explore
            and s.rough_search
            and s.population is not None
            and s.budget >= 1500 * s.population.size
        )
        if self.s.population is not None:
            self.s.population.admit(self.s)
        try:
            while self.s.remaining:
                if pending and self.phase >= 0.32:
                    from ._multiscale import windows

                    old = s.best
                    pending = False
                    with s.numerics(), s.stage("model"):
                        s.attempt(s.remaining, windows)
                    if s.best < old:
                        self.last = s.ne
                        s.population.admit(s)
                if self.iteration == 2:
                    self._fit()
                    if explore and getattr(self, "exchange", None) is not None:
                        from ._orbit import rotate

                        rotate(s, self.exchange)
                    if explore and getattr(self, "changing", False):
                        from ._fractional import attempt

                        if attempt(s):
                            self.subspace = None
                            s.population.admit(s)
                if explore and self.subspace and self.iteration >= 2:
                    # On a short run let the local and directional arms visit
                    # the incumbent before committing to the reflection search.
                    postpone = (
                        self.subspace == "mirror"
                        and s.population is not None
                        and s.budget < 1500 * s.population.size
                        and self.iteration < 4
                    )
                    if not postpone:
                        from ._surface import follow

                        with s.stage("model"), s.numerics():
                            s.attempt(0.46 * s.remaining, follow, self.subspace)
                        self.subspace = None
                        s.population.admit(s)
                if self.iteration == 2:
                    # A stalled opening may have ended before the first
                    # checkpoint. Revisit the missed stencil only if the
                    # ordinary orientation fit supplied no usable basis.
                    if (
                        explore
                        and self.basis is None
                        and s.n >= 24
                        and s.population is not None
                        and s.ne >= 0.01 * s.budget
                        and not s.counts.get("roughness", 0)
                        and s.budget >= 1500 * s.population.size
                    ):
                        from . import _terrain
                        from ._groups import _probe

                        _probe(s)
                        if s.rough_search and getattr(s, "curved_well", False):
                            with s.numerics(), s.stage("terrain"):
                                s.attempt(0.85 * s.remaining, _terrain.search)
                            s.population.admit(s)
                    if explore and self.irregular:
                        from ._restart import after_fit

                        after_fit(self)
                    if self.s.round_best is not None:
                        from ._envelope import refine

                        refine(self)
                        if explore and self.s.pending_slice:
                            from ._forage import advance

                            with self.s.stage("forage"), self.s.numerics():
                                self.s.attempt(self.s.remaining, advance)
                            # Earlier reflection samples are already charged.
                            # Exclude their cost only from the arm phase until
                            # the visit that will use them.
                            self.prepaid = self.s.forward_calls
                            if self.s.early_fit:
                                from ._envelope import from_slice

                                from_slice(self.s)
                    self.structured = (
                        self.plateau
                        or self.alignment is not None
                        or self.basis is not None
                    )
                if explore and self.iteration > 4 and self.phase >= 0.28:
                    self.prepaid = 0
                    explore = False
                    s = self.s
                    if not self.structured and s.n >= 2:
                        from ._forage import forage

                        with s.stage("forage"), s.numerics():
                            s.attempt(s.remaining, forage, self.horizon)
                        s.population.admit(s)
                        if s.linear_slice:
                            from ._envelope import from_slice

                            from_slice(s)
                        if not s.remaining:
                            break
                if self.iteration > 4:
                    self._renew()
                if allow_handoff and self._bound_handoff():
                    self.s.bound_handoff = True
                    self.s.handoff_at = self.s.ne
                    break
                self._visit(self._select())
                self.iteration += 1
        finally:
            if self.spent.sum() > start_spent:
                self.s.starts.append(int(self.spent.sum()) - start_spent)
