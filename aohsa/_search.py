"""A single source of truth for evaluations, unit coordinates and progress."""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from operator import index
from types import SimpleNamespace

import numpy as np


def _parse_bounds(bounds, dim):
    """Accept per-coordinate pairs, two bound vectors, or scalar bound objects."""
    if not hasattr(bounds, "__len__") or len(bounds) == 0:
        raise ValueError("Expected nonempty bounds")
    if hasattr(bounds[0], "lb") and hasattr(bounds[0], "ub"):
        bounds = [(np.asarray(b.lb).item(), np.asarray(b.ub).item()) for b in bounds]
    # In two dimensions a list of tuples denotes axes, a tuple denotes vectors.
    pairs = isinstance(bounds, list) and all(isinstance(pair, tuple) for pair in bounds)
    if not pairs and isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        lower, upper = (np.asarray(a, dtype=float).reshape(-1) for a in bounds)
        if lower.size != dim or upper.size != dim:
            raise ValueError("Expected one lower and upper bound per dimension")
        return lower, upper
    box = np.asarray(bounds, dtype=float)
    if box.shape != (dim, 2):
        raise ValueError("Expected a (dim, 2) table of bounds")
    return box[:, 0], box[:, 1]


@dataclass
class ArmResult:
    """Records use strictly improving values, including the first evaluation."""

    solution: np.ndarray
    target: SimpleNamespace
    evaluations: int
    fitness_curve: list[float]
    improvement_evaluations: list[int]
    stage_evaluations: dict[str, int]
    start_evaluations: tuple[int, ...]
    arm_evaluations: tuple[int, ...]
    arm_diagnostics: dict


class Exhausted(Exception):
    """Raised before the next evaluation when a local allowance runs out."""


class UnreliableModel(Exception):
    """A probe could not establish its numerical assumptions."""


class ObjectiveError(Exception):
    """Separate exceptions in user code from failures of numerical models."""


class Search:
    """Evaluate bounded points, keeping the best representable physical vector.

    The active coordinates are normalized to the unit cube. Even a local
    search over a subset of coordinates must call its parent's evaluator.
    """

    def __init__(self, f, dim, bounds, max_evals, rng):
        dim = index(dim)
        self.end = index(max_evals)
        if dim <= 0 or self.end <= 0:
            raise ValueError("dim and max_evals must be positive integers")
        self.lower, self.upper = (a.copy() for a in _parse_bounds(bounds, dim))
        with np.errstate(over="ignore", invalid="ignore"):
            width = self.upper - self.lower
        if not np.all(np.isfinite(width)) or np.any(width < 0):
            raise ValueError("Bounds and their widths must be finite and ordered")

        self.active = np.flatnonzero(width > 0)
        self.width = width[self.active]
        self.n = len(self.active)
        self._evaluate = f
        self._objective_settings = None
        self.rng = np.random.default_rng(rng)
        self.budget = self.end
        self.rotated = False
        self.reweighted = False
        self.block_fits = 0
        self.cusp_fits = 0
        self.pending_slice = False
        self.linear_slice = False
        self.profiling = False
        self.extended = False
        self.mirror_fits = 0
        self.profile_fits = 0
        self.rough_search = False
        self.early_fit = False
        self.advanced = None
        self.degree_line = None
        self.forward_calls = 0
        self.recovered_calls = 0
        self.ne = 0
        self.population = None
        self.affine_patches = False
        self.regrouped = False
        self.joint_search = False
        self.round_best = None
        self.best = math.inf
        self.x = self.point = None
        self.curve = []
        self.steps = []
        self.counts = {}
        self.starts = []
        self.arm_counts = np.zeros(4, dtype=int)

    @cached_property
    def eye(self):
        return np.eye(self.n)

    @property
    def remaining(self):
        return self.end - self.ne

    def _decode(self, x):
        if self.n == len(self.lower):
            z = self.lower + self.width * x
        else:
            shape = (*x.shape[:-1], len(self.lower))
            z = np.broadcast_to(self.lower, shape).copy()
            z[..., self.active] += self.width * x
        # A rounded sum at x == 1 can lie outside the caller's box.
        return np.clip(z, self.lower, self.upper, out=z)

    @contextmanager
    def numerics(self):
        """Trap invalid model arithmetic while preserving the caller's policy."""
        previous = self._objective_settings
        if previous is None:
            self._objective_settings = np.geterr()
        try:
            with np.errstate(
                divide="raise", invalid="raise", over="raise", under="ignore"
            ):
                yield
        finally:
            self._objective_settings = previous

    def _record(self, point, x):
        try:
            if self._objective_settings is None:
                y = float(self._evaluate(point.copy()))
            else:
                with np.errstate(**self._objective_settings):
                    y = float(self._evaluate(point.copy()))
        except (Exhausted, ObjectiveError):
            raise
        except Exception as error:
            raise ObjectiveError from error
        self.ne += 1
        if not math.isfinite(y):
            y = math.inf
        if self.x is None or y < self.best:
            self.point = point.copy()
            self.x = x.copy()
            self.best = y
            self.steps.append(self.ne)
            self.curve.append(y)
        if self.round_best is not None and self.ne % self.population.size == 0:
            self.round_best.append(self.best)
        return y

    def test(self, x):
        """Record a unit-cube trial, including improvements inside a probe."""
        if self.remaining <= 0:
            raise Exhausted
        x = np.clip(x, 0.0, 1.0)
        if not np.isfinite(x).all():
            raise UnreliableModel
        return self._record(self._decode(x), x)

    def batch(self, points):
        """Evaluate one point at a time, even for an incomplete final batch."""
        if not len(points):
            return np.empty(0)
        take = min(len(points), self.remaining)
        x = np.clip(points[:take], 0.0, 1.0)
        if not np.isfinite(x).all():
            raise UnreliableModel
        values = np.fromiter(map(self._record, self._decode(x), x), float, count=take)
        if take < len(points):
            raise Exhausted
        return values

    def physical_batch(self, points):
        """Preserve the last bits when making tiny symmetric physical probes."""
        take = min(len(points), self.remaining)
        P = np.clip(points[:take], self.lower, self.upper)
        if not np.isfinite(P).all():
            raise UnreliableModel
        x = np.clip(
            (P[:, self.active] - self.lower[self.active]) / self.width, 0.0, 1.0
        )
        values = np.fromiter(map(self._record, P, x), float, count=take)
        if take < len(points):
            raise Exhausted
        return values

    @contextmanager
    def stage(self, name):
        """Charge only work outside any more specific nested stages."""
        start, charged = self.ne, sum(self.counts.values())
        try:
            yield
        finally:
            cost = self.ne - start - (sum(self.counts.values()) - charged)
            if cost:
                self.counts[name] = self.counts.get(name, 0) + cost

    @contextmanager
    def allowance(self, evaluations):
        parent = self.end
        self.end = min(parent, self.ne + max(0, int(evaluations)))
        try:
            yield
        except Exhausted:
            if self.remaining:
                raise
        finally:
            self.end = parent

    def attempt(self, evaluations, operation, /, *args, **kwargs):
        """Run a numerical procedure under a cap. Always retain its best trial."""
        if evaluations <= 0 or not self.remaining:
            return None
        try:
            with self.allowance(evaluations):
                return operation(self, *args, **kwargs)
        except (UnreliableModel, np.linalg.LinAlgError, FloatingPointError):
            return None
        return None

    def section(self, indices, anchor, allowance):
        """Create an axis-aligned slice with its own incumbent and the same RNG."""
        if self.remaining <= 0:
            raise Exhausted
        size = len(indices)
        base = anchor.copy()

        def evaluate(x):
            candidate = base.copy()
            candidate[indices] = x
            return self.test(candidate)

        return Search(
            evaluate,
            size,
            (np.zeros(size), np.ones(size)),
            min(self.remaining, int(allowance)),
            self.rng,
        )

    def result(self, diagnostics):
        return ArmResult(
            self.point,
            SimpleNamespace(fitness=self.best),
            self.ne,
            self.curve,
            self.steps,
            self.counts,
            tuple(self.starts),
            tuple(map(int, self.arm_counts)),
            diagnostics,
        )
