"""Budget whole-space hunts and optional hunts on nearly additive coordinate groups."""

from dataclasses import dataclass

import numpy as np

from .._local import bfgs, line, polish
from .._search import UnreliableModel
from .._structure import partition
from ._contact import Local
from ._covariance import Covariance
from ._hunt import Hunt
from ._polynomial import quadratic


@dataclass
class _Group:
    indices: np.ndarray
    contrast: float
    mass: float
    model: Covariance | None = None
    hunt: Hunt | None = None
    allowance: int = 0
    spent: int = 0
    score: float = 0.4
    seen: int = 0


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


def _run(s, counters, covariance=None, *, explore=False):
    cap = s.remaining - int(0.06 * s.remaining)
    with s.allowance(cap):
        Hunt(s, counters, covariance).run(explore=explore)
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


def _scout(section, g, counters):
    arm = Covariance()
    start, old = section.ne, section.best
    with section.stage("population"), section.numerics():
        section.attempt(section.remaining, arm.opening)
    calls = section.ne - start
    if calls:
        section.starts.append(calls)
        section.arm_counts[1] += calls
        counters.visits[1] += 1
        counters.gains[1] += int(section.best < old)
        if arm.center is not None:
            g.model = arm
    if section.remaining:
        with section.stage("probe"), section.numerics():
            section.attempt(section.remaining, bfgs)


def _cooperate(section, g, counters, hold):
    """Run one group with a shared phase clock across its two main visits."""
    if hold:
        hunt = g.hunt = Hunt(section, counters, g.model)
        hunt.horizon += hold
        hunt.run()
        hunt.suspend()
    elif g.hunt is not None:
        with section.allowance(section.remaining - int(0.06 * section.remaining)):
            g.hunt.resume(section)
            g.hunt.run()
        g.hunt = None
        _finish(section)
    else:
        _run(section, counters, g.model)


def _visit(s, g, cap, counters, scout=False, hold=0):
    """Use the best full vector as context, returning any unused allowance."""
    ids = g.indices
    section = s.section(ids, s.x, cap)
    anchor = s.x[ids]
    try:
        with section.stage("anchor"):
            old = section.test(anchor)
        n = section.n
        # Check nearly quadratic groups before the main visit, reserving
        # enough calls to re-evaluate every projected parent.
        if (
            s.population is not None
            and n > 1
            and not scout
            and g.hunt is None
            and g.allowance < 20 * n * (n + 1)
            and section.remaining >= (n + 1) * (n + 2) // 2 + 8 + s.population.size
        ):
            with section.stage("probe"), section.numerics():
                section.attempt(section.remaining - s.population.size, quadratic)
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
                if scout:
                    _scout(section, g, counters)
                else:
                    _cooperate(section, g, counters, hold)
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


def _opening(s, counters, grouped=None, arm=None):
    """Share a single covariance allowance across both sides of partitioning."""
    if s.population is None or s.n < 2:
        return None
    size = s.population.size
    if grouped is None:
        # Reserve enough for grouping even when it uses both probe allowances.
        batches = min(round(4 * np.sqrt(s.n) + 9), int(0.034 * s.remaining / size))
    else:
        share = 0.04 if grouped else 0.24
        paid = counters.opening
        batches = int(share * (s.remaining + paid) / size) - paid // size
    if arm is None:
        if batches < 4:
            return None
        arm = Covariance()
        if grouped is None:
            arm.initial_batches = batches
        operation = arm.opening
    else:
        if batches <= 0 or arm.stalled:
            return arm
        operation = arm.resume
    start, old = s.ne, s.best
    with s.stage("population"), s.numerics():
        s.attempt(batches * size, operation)
    calls = s.ne - start
    if not calls:
        return None
    s.starts.append(calls)
    s.arm_counts[1] += calls
    counters.opening += calls
    counters.visits[1] += 1
    counters.gains[1] += int(s.best < old)
    s.population.admit(s)
    return arm


def _weight(s, g):
    age = min(1.0, (s.ne - g.seen) / max(g.allowance, 1))
    return 0.44 + g.score + 0.12 * age


def _measure_visit(s, g, cap, counters, **options):
    """Reward relative improvement per call and frequent new incumbents."""
    cap = min(s.remaining, cap)
    if cap < 3:
        return
    before, at, steps = s.best, s.ne, len(s.steps)
    _visit(s, g, cap, counters, **options)
    cost = s.ne - at
    g.spent += cost
    if len(g.indices) > 1:
        gain = max(0.0, before - s.best) / max(float(g.contrast), 1e-30)
        rate = gain * g.allowance / max(cost, 1)
        success = min(1.0, (len(s.steps) - steps) * 90 / max(cost, 1))
        progress = 0.55 * rate / (0.05 + rate) if np.isfinite(rate) else 0.55
        reward = progress + 0.45 * success
        g.score = 0.32 * g.score + 0.68 * reward
        g.seen = s.ne


def _schedule(s, tasks, counters, reserve):
    """Scout, train and revisit groups without carrying context-specific costs."""
    size = s.population.size
    large = []
    for g in tasks:
        if len(g.indices) == 1:
            _measure_visit(s, g, g.allowance, counters)
        else:
            large.append(g)
            probe = round(0.14 * g.allowance)
            if probe >= 3 * size:
                _measure_visit(s, g, probe, counters, scout=True)
    active = []
    for g in large:
        left = g.allowance - g.spent
        hold = round(0.32 * left)
        if hold < max(4 * size, 10 * len(g.indices)):
            hold = 0
        _measure_visit(s, g, left - hold, counters, hold=hold)
        if hold:
            active.append(g)
    # Pool the held calls. After each revisit, redistribute any unused calls.
    weights = [_weight(s, g) for g in active]
    pairs = sorted(zip(weights, active), key=lambda pair: -pair[0])
    for i, (weight, g) in enumerate(pairs):
        total = sum(w * (other.allowance - other.spent) for w, other in pairs[i:])
        remaining = max(0, s.remaining - reserve)
        share = weight * (g.allowance - g.spent) / max(total, 1)
        cap = round(share * remaining)
        _measure_visit(s, g, cap, counters)


def search(s, counters):
    arm = _opening(s, counters)
    tasks = _groups(s)
    # Only a full-space hunt can reuse the opening covariance matrix.
    covariance = _opening(s, counters, bool(tasks), arm)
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
            g.allowance = cap
        if s.population is not None:
            _schedule(s, tasks, counters, reserve)
        else:
            for g in tasks:
                if g.allowance >= 3 and s.remaining >= 3:
                    _visit(s, g, min(g.allowance, s.remaining), counters)
        if s.remaining > reserve + max(0.1 * total, 24 * s.n):
            _run(s, counters, covariance)
        elif s.remaining:
            _finish(s)
    else:
        _run(s, counters, covariance, explore=s.population is not None)
    sample(s)


def sample(s):
    """Handle fixed coordinates, nonfinite regions or unspent local search calls."""
    with s.stage("sampling"):
        while s.remaining:
            size = min(s.remaining, max(1, 16384 // len(s.lower)))
            s.batch(s.rng.random((size, s.n)))
