"""Budget whole-space hunts and optional hunts on nearly additive coordinate groups."""

from dataclasses import dataclass

import numpy as np

from .._local import bfgs, line, polish
from .._search import UnreliableModel
from .._structure import partition
from ._contact import Local
from ._covariance import Covariance
from ._hunt import Hunt


@dataclass
class _Group:
    indices: np.ndarray
    contrast: float
    mass: float


def _describe(s, groups, exponent):
    """Measure the effect of changing one group at the current best point."""
    targets = []
    for indices in groups:
        trials = np.tile(s.x, (6, 1))
        trials[:, indices] = s.rng.random((len(trials), len(indices)))
        values = s.batch(trials)
        if not np.isfinite(values).all():
            raise UnreliableModel
        targets.append(_Group(indices, np.ptp(values), len(indices) ** exponent))
    return sorted(targets, key=lambda group: -group.contrast)


def _finish(s):
    if np.isfinite(s.best):
        with s.stage("capture"), s.numerics():
            s.attempt(0.73 * s.remaining, bfgs)
            s.attempt(s.remaining, polish, high=3e-5, low=1e-12)
            s.attempt(s.remaining, Local(), None)


def _run(s, counters, covariance=None):
    cap = s.remaining - int(0.06 * s.remaining)
    with s.allowance(cap):
        Hunt(s, counters, covariance).run()
    _finish(s)


def _groups(s):
    if s.n < 2 or s.remaining < 50 * s.n:
        return None
    with s.stage("partition"), s.numerics():
        groups = s.attempt(0.08 * s.remaining, partition)
        if (
            groups
            and len(groups) > 1
            and np.isfinite(s.best)
            and max(map(len, groups)) <= 0.91 * s.n
        ):
            return s.attempt(0.04 * s.remaining, _describe, groups, 1.56)
    return None


def _visit(s, ids, cap, counters):
    """Use the best full vector as context, returning any unused allowance."""
    section = s.section(ids, s.x, cap)
    anchor = s.x[ids]
    try:
        with section.stage("anchor"):
            old = section.test(anchor)
        if section.n == 1:
            with section.stage("line"), section.numerics():
                grid = max(17, min(211, int(cap * 0.56)))
                section.attempt(
                    section.remaining,
                    line,
                    anchor,
                    old,
                    section.eye[0],
                    grid=grid,
                    keep=7,
                    steps=21,
                )
                section.attempt(49, polish, high=1e-4, low=1e-13)
        elif s.population is None:
            _run(section, counters)
        elif section.remaining >= s.population.size:
            with s.population.project(section, ids, s.x):
                _run(section, counters)
        else:
            _finish(section)
    finally:
        # Charge the parent for every evaluation on this slice.
        if s.population is not None:
            s.population.admit(s)
        s.starts.extend(section.starts)
        s.arm_counts += section.arm_counts
        for name, cost in section.counts.items():
            s.counts[name] = s.counts.get(name, 0) + cost


def _opening(s, counters, grouped):
    """Give the full space a bounded first pass before dividing the budget."""
    if s.population is None or s.n < 2:
        return None
    size = s.population.size
    share = 0.04 if grouped else 0.24
    batches = int(share * s.remaining / size)
    if batches < 4:
        return None

    arm = Covariance()
    start, old = s.ne, s.best
    with s.stage("population"), s.numerics():
        s.attempt(batches * size, arm.opening)
    calls = s.ne - start
    if not calls:
        return None
    s.starts.append(calls)
    s.arm_counts[1] += calls
    counters.opening = calls
    counters.visits[1] += 1
    counters.gains[1] += int(s.best < old)
    s.population.admit(s)
    return arm


def search(s, counters):
    tasks = _groups(s)
    # Only a full-space hunt can reuse the opening covariance matrix.
    covariance = _opening(s, counters, bool(tasks))
    if tasks:
        counters.groups += len(tasks)
        reserve = int(0.048 * s.remaining)
        singles = sum(len(g.indices) == 1 for g in tasks)
        mass = sum(g.mass for g in tasks if len(g.indices) > 1)
        total = s.remaining - reserve
        each = (
            min(480, int(0.32 * total / max(singles, 1))) if mass else total // singles
        )
        pool = total - singles * each
        for g in tasks:
            cap = each if len(g.indices) == 1 else round(pool * g.mass / mass)
            if cap >= 3 and s.remaining >= 3:
                _visit(s, g.indices, min(cap, s.remaining), counters)
        if s.remaining > reserve + max(0.1 * total, 24 * s.n):
            _run(s, counters, covariance)
        elif s.remaining:
            _finish(s)
    else:
        _run(s, counters, covariance)
    sample(s)


def sample(s):
    """Handle fixed coordinates, nonfinite regions or unspent local search calls."""
    with s.stage("sampling"):
        while s.remaining:
            size = min(s.remaining, max(1, 16384 // len(s.lower)))
            s.batch(s.rng.random((size, s.n)))
