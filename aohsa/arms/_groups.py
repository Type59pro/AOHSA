"""Budget whole-space hunts and optional hunts on nearly additive coordinate groups."""

from dataclasses import dataclass

import numpy as np

from .._local import bfgs, line, polish
from .._search import UnreliableModel
from .._structure import partition
from . import _affine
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
    measured: bool = False
    polynomial: bool = False
    cusp: bool = False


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


def _refine(s, planned):
    """Choose a local metric without exceeding the remaining evaluation cap."""
    if getattr(s, "bound_handoff", False):
        # Skip a dense Hessian and use the reserve for more projected steps.
        s.attempt(0.99 * planned, bfgs, economical=True, working_set=True)
        return
    if (
        s.population is not None
        and s.budget < 1500 * s.population.size
        and s.n >= 40
        and s.remaining >= 10 * s.n
        and s.counts.get("roughness", 0)
        and not s.rough_search
    ):
        walls = np.count_nonzero((s.x < 1e-12) | (s.x > 1 - 1e-12))
        if 0 < walls < 0.2 * s.n and len(s.steps) >= 3 * s.n:
            # A busy trajectory can afford more updates. Limit the initial
            # condition number to keep those first steps conservative.
            fast = len(s.steps) >= 9 * s.n
            portion, floor = (0.98, 0.10) if fast else (0.78, 0.0001)
            s.attempt(portion * planned, bfgs, economical=True, diagonal=floor)
            return
        if len(s.steps) >= 12 * s.n or walls >= 0.2 * s.n:
            s.attempt(0.98 * planned, bfgs, economical=True)
            return
    s.attempt(0.73 * planned, bfgs)


def _finish(s, probe_cost=0):
    if np.isfinite(s.best):
        # Keep the planned BFGS share if not all probes could replace
        # anchor calls. The outer allowance still caps actual evaluations.
        with s.stage("capture"), s.numerics():
            _refine(s, s.remaining + probe_cost)
            s.attempt(s.remaining, polish, high=3e-5, low=1e-12)
            s.attempt(s.remaining, Local(), None)


def _probe(s):
    from . import _multiscale

    start, previous = s.ne, s.best
    with s.stage("roughness"), s.numerics():
        s.rough_search = bool(s.attempt(15, _multiscale.rough))
    # Do not spend every restart at a sharp local minimum just discovered
    # by the centered stencil. Keep the measured incumbent as usual.
    s.spread_restarts = s.rough_search and s.best < previous and np.all(s.x == 0.5)
    return s.ne - start


def _compete(hunt):
    """Compare two consecutive improvement rates before the final refinement."""
    s = hunt.s
    if (
        s.budget > 6 * s.n * s.n
        or s.remaining <= 50 * s.n
        or (
            len(s.steps) < 0.045 * s.ne
            and np.count_nonzero((s.x < 1.0e-10) | (s.x > 1.0 - 1.0e-10)) < 0.1 * s.n
        )
    ):
        return
    at, value = s.ne, s.best
    width = int(0.45 * s.remaining)
    # Use the best value already recorded at the start of the preceding
    # window. Include probes and failed trials in both denominators.
    past = np.searchsorted(s.steps, at - width, side="right") - 1
    if past < 0 or not np.isfinite(s.curve[past]):
        return
    with s.stage("capture"), s.numerics():
        s.attempt(width, bfgs, economical=True, working_set=True)
    s.pilot_calls = s.ne - at
    if not s.pilot_calls:
        return
    gain = float(value) - float(s.best)
    prior = float(s.curve[past])
    # Give the arms another visit when local improvement per evaluation
    # has fallen short of twice the preceding rate.
    if gain / s.pilot_calls < 2 * ((prior - float(value)) / width):
        start = s.ne
        with s.allowance(0.30 * s.remaining):
            hunt.run(explore=False)
        s.return_calls = s.ne - start


def _run(s, counters, covariance=None, *, explore=False):
    cap = s.remaining - int(0.06 * s.remaining)
    if explore and s.n >= 24 and s.ne >= 0.01 * s.budget and s.remaining >= 100 * s.n:
        # Keep the planned arm allowance after moving the probe earlier.
        spent = s.counts.get("roughness", 0)
        if spent:
            # Extra savings from the chord test belong to the final polish.
            # Keep the visit horizon independent of a rejected stencil.
            planned = s.remaining + spent - getattr(s, "polish_reserve", 0)
            cap = planned - int(0.06 * planned)
        else:
            _probe(s)
        if s.rough_search:
            from ._restart import launch

            with s.stage("model"), s.numerics():
                launch(s, counters)
            s.population.admit(s)
            cap = s.remaining - int(0.06 * s.remaining)
    if (
        explore
        and s.n >= 24
        and s.counts.get("roughness") == 4
        and getattr(s, "promising", None) is not None
        and not getattr(s, "sparse_fit", False)
        and (s.ne >= 0.04 * s.budget or s.budget >= 1500 * s.population.size)
        and not s.rough_search
    ):
        from ._compressed import try_blocks

        try_blocks(s)
        cap = s.remaining - int(0.06 * s.remaining)
    rejected = getattr(s, "radial_calls", 0)
    if rejected > 33:
        rejected = 0
    with s.allowance(cap + rejected):
        hunt = Hunt(s, counters, covariance)
        if (
            explore
            and s.n >= 24
            and not s.rough_search
            and s.counts.get("roughness", 0) > 5
        ):
            # A single smooth stencil is insufficient. Require a coarse
            # signal followed by a failed fine or cross-direction check.
            from ._restart import retry

            # Keep enough evaluations for complete curvature measurements
            # in the remaining visits. Never fund a partial first restart.
            reserve = 2 * s.n * (s.n + 1)
            grant = min(0.87 * s.remaining, s.remaining - reserve)
            batches = max(170, 3 * s.n)
            if grant >= batches * s.population.size:
                with s.stage("model"), s.numerics():
                    from . import _chords

                    at = s.ne
                    _chords.search(s, grant)
                    s.attempt(grant - (s.ne - at), retry, counters, batches)
                s.population.admit(s)
                hunt.start = hunt.restart = hunt.last = s.ne
                hunt.horizon = s.remaining
        hunt.run(explore=explore)
    if getattr(s, "handoff_at", None) == s.ne:
        _compete(hunt)
    _finish(s, rejected - getattr(s, "polish_reserve", 0))


def repair(s, x, diff, a, value, pending, groups):
    # Use whole groups when a weak individual interaction fell below
    # the precision of a shared background.
    if not groups or min(map(len, groups)) < 4 or len(pending) > 6:
        return
    change = np.array([diff[ix].sum(axis=0) for ix in groups])
    y = s.batch(x + change)
    for i in pending:
        w = s.batch(x + diff[i] + change)
        score = abs((w - y) - (a[i] - value))
        k = score.argmax()
        if score[k] <= 1.2e-14 * max(abs(value), max(abs(w))) or score[
            k
        ] < 6.0 * np.max(np.delete(score, k), initial=0.0):
            return
        groups[k] = np.r_[groups[k], i]
    return True


def _blocks(s):
    """Screen for missing pair interactions before paying for a full partition."""
    n = s.n
    x, y = np.random.default_rng(4723).uniform(0.08, 0.92, (2, n))
    tol = 1.0e-14
    if getattr(s, "early_mix", False) and n >= 72:
        # Resolve weak interactions under a much larger common value.
        tol = 2.3e-15
        spread = 0.19
        if spread:
            signs = np.where(y > x, 1.0, -1.0)
            x = 0.5 + spread * (x - 0.5)
            y = x + signs * (0.327 + (0.51 - 0.327) * abs(y - 0.5))
    value = s.test(x)
    T = np.arange(n)
    diff = (y - x)[:, None] * s.eye
    k = min(8, n - 1)
    a = s.batch(x + diff[: k + 1])
    b = s.batch(x + diff[0] + diff[1 : k + 1])
    scale = abs(value) + abs(a[0]) + abs(a[1:]) + abs(b)
    if np.all(abs((b - a[1:]) - (a[0] - value)) > tol * scale):
        return
    a = np.r_[a, s.batch(x + diff[k + 1 :])]
    scale = abs(a) + abs(value)
    pending = T[abs(a - value) > tol * scale]
    if n > 64 and getattr(s, "profile_pending", False) and len(pending) == n:
        return
    if len(pending) < 0.68 * n:
        return
    groups = []
    while len(pending):
        if len(groups) > 7:
            return False
        if (
            n >= 72
            and getattr(s, "early_mix", False)
            and len(groups) >= 3
            and len(pending) <= 6
        ):
            if repair(s, x, diff, a, value, pending, groups):
                break
            return False
        i = pending[0]
        rest = pending[1:]
        if i == 0:
            ix = rest[rest > k]
            z = np.empty(n)
            z[1 : k + 1] = b
            if len(ix):
                z[ix] = s.batch(x + diff[0] + diff[ix])
            both = z[rest]
        else:
            both = s.batch(x + diff[i] + diff[rest]) if len(rest) else np.empty(0)
        scale = abs(a[rest]) + abs(a[i]) + abs(value) + abs(both)
        hit = abs((both - a[rest]) - (a[i] - value)) > tol * scale
        if not hit.any():
            return False
        groups.append(np.r_[i, rest[hit]])
        pending = rest[~hit]
    if len(groups) < 3 or min(map(len, groups)) < 2 or max(map(len, groups)) > 0.7 * n:
        return
    unused = T[abs(a - value) <= tol * (abs(a) + abs(value))]
    if len(unused) and n >= 25:
        # Verify that changing one group does not change its response to the others.
        u, v = np.random.default_rng(327).uniform(0.18, 0.82, (2, n))
        D = np.zeros((len(groups), n))
        for j, block in enumerate(groups):
            D[j, block] = v[block] - u[block]
        both = s.batch(np.vstack([u, v, u + D, v - D]))
        err = both[2 : 2 + len(groups)] + both[2 + len(groups) :] - both[0] - both[1]
        if np.max(abs(err)) > 2.0e-11 * np.max(abs(both)):
            return False
        if (
            len(unused) >= 8
            and getattr(s, "early_mix", False)
            and min(map(len, groups)) >= 10
        ):
            active = _describe(s, groups, 1.56)
            test = np.tile(s.x, (5, 1))
            trials = s.rng.random((6, len(unused)))
            test[:, unused] = trials[:5]
            cost = s.batch(test)
            if np.isfinite(cost).all() and np.ptp(cost) == 0.0:
                return active + [_Group(np.array([i]), 0.0, 1.0) for i in unused]
    return _describe(s, groups + [np.array([i]) for i in unused], 1.56)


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


def _track(section, g, counters, scout):
    """Keep the covariance and scale across both visits to an affine block."""
    if g.model is None:
        g.model = Covariance()
        g.model._initialize(section)
        g.model.sigma = 1e-6
        g.model.damping *= 0.57
    start, old = section.ne, section.best
    share = 1.0 if scout else 0.94
    with section.stage("population"), section.numerics():
        section.attempt(share * section.remaining, g.model._sample, mirrored=False)
    cost = section.ne - start
    if cost:
        section.starts.append(cost)
        section.arm_counts[1] += cost
        counters.visits[1] += 1
        counters.gains[1] += int(section.best < old)
    if section.remaining:
        _finish(section)


def _sweep_block(section, frame):
    """Revisit unresolved directions at a wider radius before local search."""
    from .._local import sweep

    if frame is None or section.remaining < 50 * section.n:
        return
    cap = min(0.53 * section.remaining, 180 * section.n)
    grid = max(21, min(105, int(cap / section.n) - 52))
    with section.stage("capture"), section.numerics(), section.allowance(cap):
        section.attempt(
            section.remaining, sweep, frame, grid=grid, radius=0.85, keep=2, steps=23
        )
        section.attempt(
            section.remaining, polish, high=2.0e-4, low=1.0e-12, directions=frame
        )


def _cooperate(section, g, counters, hold):
    """Run one group with a shared phase clock across its two main visits."""
    if hold:
        hunt = g.hunt = Hunt(section, counters, g.model)
        hunt.horizon += hold
        hunt.run()
        hunt.suspend()
    elif g.hunt is not None:
        if g.measured and not g.polynomial and not g.cusp:
            _sweep_block(section, g.hunt.basis)
        with section.allowance(section.remaining - int(0.06 * section.remaining)):
            g.hunt.resume(section)
            g.hunt.run()
        g.hunt = None
        _finish(section)
    else:
        _run(section, counters, g.model)


def _visit(s, g, cap, counters, scout=False, hold=0, reuse=False):
    """Use the best full vector as context, returning any unused allowance."""
    ids = g.indices
    section = s.section(ids, s.x, cap - int(reuse))
    anchor = s.x[ids]
    try:
        if reuse:
            # Filling this slice with the incumbent yields the same full point.
            # Initialize its local search without calling the objective again.
            section.x = anchor.copy()
            section.point = anchor.copy()
            old = section.best = s.best
        else:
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
                if s.affine_patches:
                    _track(section, g, counters, scout)
                elif scout:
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


def _opening(s, counters, grouped=None, arm=None, *, limit=None):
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
    if 6 <= s.n <= 18 and grouped is None:
        batches = min(batches, 15)
    if (
        grouped is None
        and getattr(s, "exact_fourth", False)
        and s.n >= 20
        and s.budget < 1500 * size
    ):
        batches = (
            min(batches, max(4, int(np.ceil((0.0102 * s.budget - s.ne) / size))))
            if s.n <= 64
            else min(batches, 10)
            if s.ne >= 0.01 * s.budget
            else batches
        )
    if limit is not None:
        batches = min(batches, limit)
    if arm is None:
        if batches < 4:
            return None
        arm = Covariance()
        if grouped is None:
            # Retain a scale before adapting the initial parents.
            costs = s.population.costs
            if np.isfinite(costs).all():
                arm.initial_range = float(costs.max()) - float(costs.min())
            arm.initial_batches = batches
        operation = arm.opening
    else:
        if batches <= 0 or arm.stalled:
            return arm
        # Move the usual roughness check forward for possible central traps
        # and strongly uneven interactions before committing to more batches.
        if (
            grouped is False
            and s.n >= 24
            and s.budget < 1500 * size
            and s.remaining >= 150 * s.n
            and s.ne >= 0.01 * s.budget
            and (
                np.linalg.norm(s.x - 0.5) < 0.17 * np.sqrt(s.n)
                or getattr(s, "uneven_links", False)
                or (s.n >= 70 and getattr(s, "sparse_links", False))
            )
        ):
            _probe(s)
            if s.rough_search and getattr(s, "curved_well", False):
                return arm
            if (
                getattr(s, "sparse_links", False)
                and getattr(s, "bent_chord", False)
                and s.remaining >= 240 * s.n
            ):
                from . import _partial

                # A smooth center far above the incumbent is poor support
                # for a centered high-order model. Reserve the first line.
                gap = float(getattr(s, "central_cost", s.best)) - float(s.best)
                if not s.rough_search and gap > 0.1 * getattr(
                    arm, "initial_range", np.inf
                ):
                    s.polish_reserve = 13
                else:
                    with s.stage("chords"), s.numerics():
                        before = s.ne
                        s.attempt(s.remaining - int(0.02 * s.budget), _partial.search)
                    if s.ne - before > 26:
                        s.population.admit(s)
                        return arm
                    # Each rejected line used the measured center once.
                    if s.ne - before in (12, 24):
                        s.polish_reserve = (s.ne - before) // 12
        operation = arm.resume
    start, old = s.ne, s.best
    probe = 0
    if (
        grouped is False
        and s.n >= 24
        and s.budget >= 1500 * size
        and s.remaining >= 150 * s.n
    ):
        # Measure roughness after a short prefix of the original opening.
        # A rejected probe resumes the same state and admits no extra parent.
        prefix = int(0.02 * (s.remaining + paid) / size) - paid // size
        if 0 < prefix < batches:
            with s.stage("population"), s.numerics():
                s.attempt(prefix * size, operation)
            batches -= prefix
            if s.ne >= 0.01 * s.budget and not arm.stalled:
                probe = _probe(s)
            if arm.stalled or s.rough_search:
                batches = 0
    extra = 0
    quick = getattr(s, "wide_scan", False)
    delay = 3 if quick else 4
    if (
        grouped is None
        and (s.budget < 1500 * size or (quick and s.n > 16))
        and s.n >= 6
        and batches > 4
        and getattr(arm, "initial_range", 0) > 0.0
        and s.remaining > 90 * s.n
        and (s.n <= 16 or getattr(s, "wide_scan", False))
    ):
        with s.stage("population"), s.numerics():
            s.attempt(delay * size, operation)
        batches -= delay
        operation = arm.resume
        save = s.ne
        with s.stage("scanning"), s.numerics():
            s.attempt((235 if size <= 48 else 620) if quick else 145, scan_first, arm)
        extra = s.ne - save
    if (
        grouped is None
        and (
            getattr(s, "shifted_pending", False)
            or getattr(s, "harmonic_pending", False)
            or getattr(s, "modulated_pending", False)
            or getattr(s, "envelope_pending", None) is not None
        )
        and s.remaining > 95 * s.n
    ):
        from ._scatter import sparse_wave

        prefix = min(batches, max(0, int(np.ceil((0.01 * s.budget - s.ne) / size))))
        if getattr(s, "shifted_pending", False) and s.n > 64:
            prefix = batches
        if prefix:
            with s.stage("population"), s.numerics():
                s.attempt(prefix * size, operation)
            operation = arm.resume
            batches -= prefix
        measured = s.ne
        if getattr(s, "shifted_pending", False) and s.n > 64:
            from ._motion import scale

            with s.stage("motion"), s.numerics():
                s.attempt(7 * s.n, scale)
        with s.stage("periodic"), s.numerics():
            done = False
            if getattr(s, "envelope_pending", None) is not None:
                from ._activity import fast_envelope

                done = s.attempt(104 * s.n + 1500, fast_envelope, *s.envelope_pending)
                s.envelope_pending = None
                if done:
                    s.population.admit(s)
            if not done:
                if getattr(s, "shifted_pending", False):
                    from ._paired_phase import shifted

                    from ._harmonic_moments import recover as moments

                    if s.n <= 64 or not s.attempt(37 * s.n, moments):
                        s.attempt(67 * s.n + 80, shifted)
                elif getattr(s, "modulated_pending", False):
                    from ._scatter import envelopes

                    s.attempt(54 * s.n + 80, envelopes)
                elif getattr(s, "harmonic_pending", False):
                    s.attempt(48 * s.n + 80, sparse_wave)
        extra += s.ne - measured
    with s.stage("population"), s.numerics():
        s.attempt(batches * size, operation)
    calls = s.ne - start - probe - extra
    if not calls:
        return None
    s.starts.append(calls)
    s.arm_counts[1] += calls
    counters.opening += calls
    counters.visits[1] += 1
    counters.gains[1] += int(s.best < old)
    s.population.admit(s)
    if (
        grouped is None
        and getattr(s, "exact_fourth", False)
        and s.n >= 6
        and s.remaining > 80 * s.n
    ):
        from ._compressed import estimate

        cap = min(0.955 * s.remaining, 3 * s.n * s.n + 95 * s.n + 250)
        before = s.ne
        with s.stage("compressed"), s.numerics():
            if s.n > 64 and s.budget < 1500 * size and s.ne < 0.1 * s.budget:
                s.attempt(
                    min(0.1 * s.budget - s.ne, 4.8 * s.n + 18),
                    bfgs,
                    economical=True,
                    working_set=True,
                    diagonal=0.06,
                )
            s.sparse_fit = bool(s.attempt(cap, estimate))
        s.sparse_calls = s.ne - before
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
    # Charge one already evaluated probe to this visit in place of the
    # repeated anchor. Only the scheduler uses the combined visit cost.
    reuse = counters.reused < counters.probe_cost
    if reuse:
        counters.reused += 1
    _visit(s, g, cap, counters, reuse=reuse, **options)
    cost = s.ne - at + int(reuse)
    g.spent += cost
    if len(g.indices) > 1:
        gain = max(0.0, before - s.best) / max(float(g.contrast), 1e-30)
        rate = gain * g.allowance / max(cost, 1)
        success = min(1.0, (len(s.steps) - steps) * 90 / max(cost, 1))
        progress = 0.55 * rate / (0.05 + rate) if np.isfinite(rate) else 0.55
        reward = progress + 0.45 * success
        g.score = 0.32 * g.score + 0.68 * reward
        # Unassigned probes are outside the time spent visiting groups.
        g.seen = s.ne - (counters.probe_cost - counters.reused)


def _assess(s, g):
    """Test smooth and sharp local models within a shared block allowance."""
    from ._cusp import estimate, refine
    from ._polynomial import quartic

    ids = g.indices
    section = s.section(ids, s.x, s.remaining)
    # Reuse the full incumbent and its measured cost at this projection.
    section.x = s.x[ids].copy()
    section.point = section.x.copy()
    section.best = s.best
    g.polynomial = bool(section.attempt(section.remaining, quartic))
    s.block_fits += int(g.polynomial)
    if section.remaining < 8:
        return
    x = section.x.copy()
    d = np.array([0.01, 1.0e-4, 1.0e-7, 1.0e-9])[:, None] * np.cos(
        2.399 * np.arange(section.n) + 0.1
    )
    old = section.best
    z = abs(section.batch(np.vstack([x + d, x - d])) - old)
    if not np.all(np.isfinite(z)):
        return
    g.measured = True
    z = np.maximum(z[:4], z[4:])
    if z[2] / max(1.0e-23, z[0]) > 0.0001:
        g.cusp = bool(section.attempt(section.remaining, estimate))
        if g.cusp:
            section.attempt(section.remaining, refine)
            s.cusp_fits += 1


def _priority(g):
    """Return more calls to unresolved blocks with a learned frame."""
    if g.cusp:
        return 0.35
    if g.polynomial:
        return 0.16
    return 2.5 if g.hunt is not None and g.hunt.basis is not None else 1.5


def _schedule(s, tasks, counters, reserve):
    """Scout, train and revisit groups without carrying context-specific costs."""
    size = s.population.size
    from ._profiles import eligible, model_blocks

    s.profiling = eligible(s, tasks)
    large = []
    for g in tasks:
        if len(g.indices) == 1:
            _measure_visit(s, g, g.allowance, counters)
        else:
            large.append(g)
            if s.affine_patches:
                probe = min(round(0.38 * g.allowance), 8 * size * len(g.indices))
            else:
                probe = round(0.14 * g.allowance)
            if not s.profiling and probe >= 3 * size:
                _measure_visit(s, g, probe, counters, scout=True)
    if s.profiling:
        with s.stage("model"), s.numerics():
            solved = s.attempt(s.remaining - reserve, model_blocks, large)
        if solved:
            ordered = sorted(large, key=lambda g: id(g) in solved)
            weights = [
                len(g.indices) * (0.08 if id(g) in solved else 1.0) for g in ordered
            ]
            for i, g in enumerate(ordered):
                count = round((s.remaining - reserve) * weights[i] / sum(weights[i:]))
                _measure_visit(s, g, count, counters)
            return
    # Give competing blocks a first visit before concentrating the budget.
    # Require enough work for several population batches and local models.
    active = []
    mass = sum(g.allowance for g in tasks)
    pair = [g for g in large if g.allowance >= 0.30 * mass]
    s.rotated = (
        len(pair) >= 2
        and not s.affine_patches
        and s.ne >= 0.01 * s.budget
        and all(
            0.35 * (g.allowance - g.spent) >= max(4 * size, 24 * len(g.indices) ** 2)
            for g in pair
        )
    )
    short = s.budget < 1500 * size
    for g in large:
        left = g.allowance - g.spent
        hold = 0 if s.affine_patches else round(0.32 * left)
        if s.rotated and hold and 0.35 * left >= max(4 * size, 10 * len(g.indices)):
            if not short:
                hold = round(0.65 * left)
            elif s.ne / s.budget < 0.18:
                # Leave enough time for another major group before 25 percent.
                spend = max(
                    4 * size,
                    12 * len(g.indices) ** 2,
                    round(0.20 * left),
                    round(0.18 * s.budget - s.ne),
                )
                hold = left - min(left - hold, spend)
        if hold < max(4 * size, 10 * len(g.indices)):
            hold = 0
        _measure_visit(s, g, left - hold, counters, hold=hold)
        if hold:
            active.append(g)
    # Pool the held calls. After each revisit, redistribute any unused calls.
    weights = [_weight(s, g) for g in active]
    s.reweighted = len(pair) >= 2 and not s.affine_patches and s.ne >= 0.01 * s.budget
    if s.reweighted:
        # Preserve the terminal reserve and enough calls to revisit parents.
        budget = min(
            s.remaining - reserve - 4 * size * len(active), round(0.30 * s.budget)
        )
        for g in active:
            if budget < 80:
                break
            n = len(g.indices)
            start = s.ne
            with s.stage("model"), s.numerics():
                s.attempt(min(budget, 12 * n * n + 48 * n + 200), _assess, g)
            budget -= s.ne - start
    if s.rotated:
        # Offset the dimension weighting used when assigning the first visit.
        power = 0.6 if short else 1.5
        weights = [w / len(g.indices) ** power for w, g in zip(weights, active)]
    if s.reweighted:
        weights = [w * _priority(g) for w, g in zip(weights, active)]
    pairs = sorted(zip(weights, active), key=lambda pair: -pair[0])
    for i, (weight, g) in enumerate(pairs):
        total = sum(w * (other.allowance - other.spent) for w, other in pairs[i:])
        remaining = max(0, s.remaining - reserve)
        share = weight * (g.allowance - g.spent) / max(total, 1)
        cap = round(share * remaining)
        _measure_visit(s, g, cap, counters)


def _extend(s, tasks):
    # Revisit a partition only when scale separation can mask interactions.
    return bool(
        s.population is not None
        and s.n >= 40
        and tasks
        and len(tasks) > 1
        and (
            s.budget < 1500 * s.population.size
            or tasks[0].contrast > 1.0e6 * tasks[1].contrast
        )
    )


def _fragments(tasks):
    """Would merging weak fragments produce a viable pair of large blocks?"""
    if len(tasks) <= 3 or tasks[0].contrast <= 1.0e6 * tasks[1].contrast:
        return False
    # Only consider a common weak scale. Separate flat or much smaller
    # components make the joint hypothesis less convincing.
    if (
        tasks[2].contrast >= 0.035 * tasks[1].contrast
        or tasks[-1].contrast <= 0.01 * tasks[2].contrast
    ):
        return False
    mass = [
        tasks[0].mass,
        tasks[1].mass,
        sum(len(t.indices) for t in tasks[2:]) ** 1.56,
    ]
    return sum(m >= 0.30 * sum(mass) for m in mass) >= 2


def _interaction(s, a, b):
    """Check the mixed difference at two independent pairs of positions."""
    for i in (0, 1):
        trials = np.tile(s.x, (4, 1))
        for ids, mask in [(a, [0, 1, 0, 1]), (b, [0, 0, 1, 1])]:
            v = 0.5 + 0.34 * np.cos(1.21 + ids * 1.93 + i * 2.66)
            w = 0.5 + 0.34 * np.sin(0.86 + ids * 2.19 + i * 1.17)
            trials[:, ids] = np.where(np.array(mask)[:, None], v, w)
        y = s.batch(trials)
        if not np.isfinite(y).all():
            return False
        if abs((y[0] - y[1]) - (y[2] - y[3])) <= 1e-13 * np.sum(abs(y)):
            return False
    return True


def _split_signal(s, tasks):
    """Check for a small, measurable fragment of a weak interacting group."""
    if len(tasks) < 4 or s.remaining < 100 * s.n:
        return False
    if (
        tasks[0].contrast <= 1.0e4 * tasks[1].contrast
        or tasks[2].contrast >= 0.035 * tasks[1].contrast
    ):
        return False
    small = [t for t in tasks[2:] if len(t.indices) < np.sqrt(s.n)]
    if not any(t.contrast > 0.0005 * tasks[2].contrast for t in small):
        return False
    left = min(small, key=lambda t: len(t.indices))
    right = np.concatenate([g.indices for g in tasks[2:] if g is not left])
    with s.stage("partition"), s.numerics():
        return bool(s.attempt(8, _interaction, left.indices, right))


def _masked(s, tasks):
    """Hold the dominant block fixed and check dependence among the others."""
    if not _fragments(tasks) and (
        s.population is None
        or s.budget < 1500 * s.population.size
        or not _split_signal(s, tasks)
    ):
        return tasks
    with s.stage("partition"), s.numerics():
        ids = np.sort(np.concatenate([g.indices for g in tasks[1:]]))
        q = s.section(ids, s.x, 0.065 * s.remaining)
        alt = q.attempt(q.remaining, partition)
        if alt and 1 < len(alt) < len(tasks) - 1:
            new = s.attempt(0.03 * s.remaining, _describe, [ids[t] for t in alt], 1.56)
            if new:
                return [tasks[0], *new]
    return tasks


def _prompt(s):
    if (
        getattr(s, "prompt_used", False)
        or not 8 <= s.n <= 108
        or s.population is None
        or s.remaining < 170 * s.n + 4800
        or getattr(s, "chord_residual", 0.0) < 0.012
        or getattr(s, "sub_fit", False)
    ):
        return
    from ._sheet import prompt

    s.prompt_used = True
    before = s.ne
    with s.stage("mixture"), s.numerics():
        out = s.attempt(s.remaining - 85, prompt)
    if s.ne - before > 520:
        s.population.admit(s)
    if out:
        s.jump_calls = s.ne - before
        s.jump_fit = True
        return True


def _burst(s):
    if (
        not getattr(s, "mixed_wave", False)
        or s.remaining < 202 * s.n
        or getattr(s, "burst_used", False)
    ):
        return
    s.burst_used = True
    with s.stage("partition"), s.numerics():
        tasks = s.attempt(12 * s.n + 45, _blocks)
    if tasks is False:
        tasks = _groups(s)
    if (
        tasks
        and 2 <= len(tasks) <= 3
        and s.n <= 14
        and min(len(u.indices) for u in tasks) >= 2
        and tasks[-1].contrast > 0.01 * tasks[0].contrast
    ):
        from ._texture import explore as textured

        if textured(s, tasks):
            return True
    if (
        not tasks
        or len(tasks) < 4
        or tasks[0].contrast < 1.5 * max(1.0e-300, tasks[-1].contrast)
    ):
        return
    from ._components import explore
    from ._passive import explore as passive

    s.rapid_groups = True
    try:
        if len(tasks) > 4 and tasks[-1].contrast == 0:
            return passive(s, tasks)
        return explore(s, tasks)
    finally:
        s.rapid_groups = False


def search(s, counters):
    intro = None
    if s.population is not None and s.remaining:
        from ._facets import corner

        with s.stage("central"), s.numerics():
            s.attempt(min(s.remaining, 7 * s.n * (s.n + 2)), corner)
            from ._warm import smooth

            if s.attempt(s.remaining, smooth):
                s.population.admit(s)
            from ._rapid import frequency

            if s.attempt(s.remaining, frequency):
                s.population.admit(s)
        if not s.remaining:
            return
        if (
            s.budget >= 1500 * s.population.size
            and 22 <= s.n <= 42
            and getattr(s, "mixed_wave", False)
            and hasattr(s, "chord_shape")
            and 0.012 < s.chord_shape[0] < 0.12
            and s.chord_shape[1] < 0.066
            and s.ne < 20 * s.n
        ):
            _burst(s)
        if s.budget >= 1500 * s.population.size and s.n <= 64:
            _prompt(s)
        if getattr(s, "early_mix", False):
            if s.ne < 0.0076 * s.budget and s.budget < 1500 * s.population.size:
                prefix = max(
                    4, int(np.ceil((0.0101 * s.budget - s.ne) / s.population.size))
                )
                _opening(s, counters, limit=prefix)
            with s.stage("partition"), s.numerics():
                tasks = s.attempt(12 * s.n + 45, _blocks)
            if tasks is False:
                tasks = _groups(s)
            if tasks and len(tasks) >= 3:
                from ._components import explore

                s.rapid_groups = True
                explore(s, tasks)
                s.rapid_groups = False
        if getattr(s, "mixed_wave", False) and (
            (s.n <= 64 and s.budget < 1500 * s.population.size)
            or (
                s.budget >= 1500 * s.population.size
                and s.n <= 34
                and (s.chord_residual < 0.10 or s.n <= 14 and s.chord_residual > 0.48)
                and (s.n <= 14 or s.chord_residual < 0.008)
            )
        ):
            if s.ne < 0.01 * s.budget and s.budget < 1500 * s.population.size:
                intro = _opening(
                    s,
                    counters,
                    limit=max(
                        4, int(np.ceil((0.0101 * s.budget - s.ne) / s.population.size))
                    ),
                )
            _burst(s)
    wide = s.population is not None and s.population.size >= 4 * s.n and s.n >= 5
    if wide:
        tasks = _groups(s)
        limit = 4 if tasks else None
        if (
            s.budget >= 1500 * s.population.size
            and 6 <= s.n <= 18
            and s.remaining > 420 * s.n
            and not (
                tasks and len(tasks) >= 4 and max(len(g.indices) for g in tasks) <= 2
            )
        ):
            from ._seed import seed_local

            with s.stage("seeding"), s.numerics():
                s.attempt(268 * s.n, seed_local, tasks)
            if not tasks:
                limit = 13
            s.population.admit(s)
        arm = _opening(s, counters, limit=limit)
        _prompt(s)
    else:
        limit = 15 if 6 <= s.n <= 18 else None
        if (
            s.population is not None
            and s.n >= 65
            and s.budget < 1500 * s.population.size
            and hasattr(s, "chord_shape")
        ):
            error, rough = s.chord_shape
            if (
                getattr(s, "fast_ripple", False)
                and 0.0005 < error < 0.018
                and 0.0007 < rough < 0.01
            ):
                limit = int(np.ceil((0.0101 * s.budget - s.ne) / s.population.size))
        if (
            s.population is not None
            and 80 <= s.n <= 108
            and s.budget < 1500 * s.population.size
            and s.remaining > 246 * s.n
            and getattr(s, "chord_residual", 0.0) > 0.21
            and not hasattr(s, "interleaved")
        ):
            limit = max(5, int(np.ceil((0.0102 * s.budget - s.ne) / s.population.size)))
        if getattr(s, "interleaved", False):
            from ._alternating import overlapping

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, overlapping, True)
            s.population.admit(s)
        pending = getattr(s, "long_probe", None)
        if pending or (
            getattr(s, "mixed_wave", False)
            and s.n > 64
            and s.budget < 1500 * s.population.size
            and s.ne < s.budget * 0.022
        ):
            limit = max(5, int(np.ceil((0.0101 * s.budget - s.ne) / s.population.size)))
        if (
            s.population is not None
            and s.n >= 65
            and s.budget >= 1500 * s.population.size
            and getattr(s, "chord_residual", 0.0) > 0.012
            and s.ne < 0.01 * s.budget
        ):
            limit = max(4, int(np.ceil((0.0101 * s.budget - s.ne) / s.population.size)))
        if intro is not None and s.ne < 0.062 * s.budget:
            arm = intro
            if (
                s.n >= 19
                and s.ne < 0.024 * s.budget
                and not getattr(s, "sub_fit", False)
                and not getattr(s, "wide_scan", False)
            ):
                end = min(
                    round(4 * np.sqrt(s.n) + 9),
                    int(0.034 * s.budget / s.population.size),
                )
                steps = max(0, end - counters.opening // s.population.size)
                if steps:
                    arm = _opening(s, counters, arm=arm, limit=steps)
        else:
            arm = _opening(s, counters, limit=limit)
        if (
            23 <= s.n <= 32
            and getattr(s, "power_chain", False)
            and s.remaining >= 18 * s.n * s.n
            and not getattr(s, "sub_fit", False)
        ):
            from ._chain import probe, fill

            with s.stage("components"), s.numerics():
                if s.attempt(17, probe, 1.0e4):
                    s.attempt(
                        14 * s.n, bfgs, economical=True, working_set=True, diagonal=0.06
                    )
                    if s.attempt(min(s.remaining, 11 * s.n * s.n), fill, 3):
                        s.population.admit(s)
        if s.n <= 64 or s.budget >= 1500 * s.population.size:
            _prompt(s)
        if pending and s.remaining > 120 * s.n:
            from ._paired_phase import shifted
            from ._profile import fit as fit_profile
            from ._scatter import envelopes

            with s.stage("periodic"), s.numerics():
                if pending == "_paired_phase":
                    s.attempt(67 * s.n + 80, shifted)
                elif pending == "_scatter":
                    s.attempt(54 * s.n + 80, envelopes)
                else:
                    s.attempt(65 * s.n + 350, fit_profile)
            s.population.admit(s)
        if getattr(s, "profile_pending", False) and s.n <= 64:
            from ._profile import fit as fit_profile

            with s.stage("periodic"), s.numerics():
                s.attempt(65 * s.n + 350, fit_profile)
            s.population.admit(s)
        if (
            s.population is not None
            and 80 <= s.n <= 108
            and s.budget < 1500 * s.population.size
            and s.remaining >= 246 * s.n
            and s.ne >= 0.01 * s.budget
            and not hasattr(s, "interleaved")
            and getattr(s, "chord_residual", 0.0) > 0.21
        ):
            from ._alternating import overlapping

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, overlapping)
            s.population.admit(s)
        if (
            s.n > 64
            and s.population is not None
            and s.budget < 1500 * s.population.size
            and s.remaining > 232 * s.n
        ):
            _burst(s)
            if (
                arm is not None
                and getattr(s, "burst_used", False)
                and not getattr(s, "sub_fit", False)
                and not getattr(s, "jump_fit", False)
                and not pending
                and not getattr(s, "wide_scan", False)
                and s.ne < 0.024 * s.budget
                and counters.opening < 0.024 * s.budget
            ):
                end = int(0.034 * (s.budget - 1) / s.population.size)
                if (
                    s.n >= 65
                    and s.budget < 1500 * s.population.size
                    and getattr(s, "power_chain", False)
                    and getattr(s, "chord_residual", 1.0) < 0.022
                ):
                    from ._activity import ratios

                    with s.stage("motion"), s.numerics():
                        b, _, _, e = np.median(ratios(s), axis=0)
                    if b > -5.0 and e < -9.2:
                        end = 0
                steps = max(0, end - counters.opening // s.population.size)
                if steps:
                    arm = _opening(s, counters, arm=arm, limit=steps)
        if (
            s.population is not None
            and s.budget >= 1500 * s.population.size
            and s.ne >= 0.008 * s.budget
        ):
            _burst(s)
        if hasattr(s, "rough_chord") and s.remaining > 245 * s.n:
            from ._texture import early

            with s.stage("texture"), s.numerics():
                if s.attempt(s.remaining - 90, early, s.rough_chord):
                    s.population.admit(s)
        if (
            s.population is not None
            and 80 <= s.n <= 108
            and s.budget < 1500 * s.population.size
            and s.remaining >= 244 * s.n
            and s.ne >= 0.01 * s.budget
            and 0.002 < getattr(s, "chord_residual", 0.0) < 0.20
        ):
            from ._alternating import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 60 <= s.n <= 106
            and s.budget < 1500 * s.population.size
            and s.remaining >= 245 * s.n
            and s.ne >= 0.01 * s.budget
            and 1.0e-10 < getattr(s, "chord_residual", 0.0) < 0.012
        ):
            from ._sketched import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 37 <= s.n <= 59
            and s.budget < 1500 * s.population.size
            and s.remaining >= 475 * s.n
            and s.ne >= 0.01 * s.budget
            and getattr(s, "chord_residual", 0.0) > 0.21
        ):
            from ._overlap import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 37 <= s.n <= 59
            and s.budget < 1500 * s.population.size
            and s.remaining >= 425 * s.n
            and s.ne >= 0.01 * s.budget
            and (
                getattr(s, "high_chain", False)
                or 0.0025 < getattr(s, "chord_residual", 0.0) < 0.2
            )
        ):
            from ._oblique_waves import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 37 <= s.n <= 59
            and s.budget < 1500 * s.population.size
            and s.remaining >= 425 * s.n
            and s.ne >= 0.01 * s.budget
            and 1.0e-10 < getattr(s, "chord_residual", 0.0) < 0.12
        ):
            from ._tangent_frame import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 8 <= s.n <= 36
            and s.budget < 1500 * s.population.size
            and s.remaining >= 460 * s.n
            and s.ne >= 0.01 * s.budget
            and 1.0e-10 < getattr(s, "chord_residual", 0.0) < 0.18
        ):
            from ._tangents import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 8 <= s.n <= 36
            and s.budget < 1500 * s.population.size
            and s.remaining >= 410 * s.n
            and s.ne >= 0.01 * s.budget
            and getattr(s, "chord_residual", 0.0) > (0.165 if s.n >= 18 else 0.22)
        ):
            from ._coupled_axes import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 8 <= s.n <= 36
            and s.budget < 1500 * s.population.size
            and s.remaining >= 285 * s.n
            and s.ne >= 0.01 * s.budget
            and getattr(s, "high_chain", False)
        ):
            from ._rippling import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and 9 <= s.n <= 36
            and s.budget < 1500 * s.population.size
            and s.remaining > 190 * s.n
            and s.ne >= 0.01 * s.budget
            and (
                getattr(s, "positive_trend", False)
                or (s.n <= 14 and 0.0012 < getattr(s, "chord_residual", 0) < 0.20)
                or (
                    s.n > 14
                    and 0.25 < getattr(s, "chord_residual", 0) < 0.34
                    and getattr(s, "chord_shape", (0.0, 0.0))[1] > 0.32
                )
            )
        ):
            from ._slanted_modes import explore

            with s.stage("motion"), s.numerics():
                s.attempt(s.remaining - s.population.size, explore)
            s.population.admit(s)
        if (
            s.population is not None
            and s.n >= 20
            and s.remaining > 205 * s.n
            and hasattr(s, "chord_shape")
        ):
            from ._motion import motion

            with s.stage("motion"), s.numerics():
                if (
                    41 <= s.n <= 106
                    and s.budget < 1500 * s.population.size
                    and getattr(s, "bent_ripple", False)
                ):
                    from ._crossing import explore

                    s.attempt(s.remaining - s.population.size, explore)
                from ._warm import early_mirror

                s.early_axis = bool(
                    s.attempt(min(0.21 * s.budget, 80 * s.n + 100), early_mirror)
                )
                if not s.early_axis and s.budget < 1500 * s.population.size:
                    from ._motion import inclined

                    def resume():
                        if limit is not None and arm is not None and not arm.stalled:
                            # Maintain the same opening if a dense ripple was rejected.
                            arm.initial_batches += 25
                            _opening(s, counters, arm=arm, limit=25)

                    if not s.attempt(
                        min(0.315 * s.budget, 110 * s.n + 3100), inclined, resume
                    ):
                        s.attempt(min(0.061 * s.budget, 88 * s.n), motion)
                        if getattr(s, "profile_pending", False) and s.n > 64:
                            from ._profile import fit as fit_profile

                            s.attempt(65 * s.n + 350, fit_profile, k=12)
                        if getattr(s, "deferred_amplitude", False):
                            from ._scatter import envelopes

                            s.attempt(54 * s.n + 80, envelopes)
                    elif getattr(s, "mixed_carrier", False):
                        from ._beat import recover

                        s.attempt(s.remaining - s.population.size, recover)
            s.population.admit(s)
        tasks = _groups(s)
        if (
            s.population is not None
            and 6 <= s.n <= 18
            and s.remaining > 420 * s.n
            and not tasks
        ):
            from ._seed import seed_local

            with s.stage("seeding"), s.numerics():
                s.attempt(168 * s.n, seed_local, tasks)
            s.population.admit(s)
    if not tasks and s.population is not None:
        if getattr(s, "quadratic_chord", False) and s.n >= 40:
            from ._polynomial import bounded

            with s.stage("quadratic"), s.numerics():
                if s.attempt(s.remaining, bounded):
                    s.population.admit(s)
        from ._ridges import explore as ridges

        ridges(s)
        if getattr(s, "fourth_wave", False) and not getattr(
            s, "initial_section", False
        ):
            from ._tilted import propose

            with s.stage("components"), s.numerics():
                if s.attempt(s.remaining - 30, propose):
                    s.population.admit(s)
    if (
        s.population is not None
        and tasks
        and (
            (
                len(tasks) > 4
                and tasks[-1].contrast > 0.0
                and sum(len(g.indices) == 1 for g in tasks) >= 2
            )
            or (len(tasks) > 1 and getattr(s, "quadratic_chord", False))
        )
    ):
        from ._polynomial import block_quadratic

        blocks = [g.indices for g in tasks]
        cost = 2 * s.n + 16 + sum(len(i) * (len(i) - 1) // 2 for i in blocks)
        if cost <= 0.15 * s.remaining:
            with s.stage("quadratic"), s.numerics():
                if s.attempt(cost, block_quadratic, blocks):
                    s.population.admit(s)
    if (
        not tasks
        and getattr(s, "dominant", False)
        and not getattr(s, "initial_section", False)
    ):
        from ._section import cross

        cap = s.n * (s.n + 1) // 2 + 4 * s.n + 16 + (s.n + 1) * min(36, (s.n - 3) // 2)
        if cap <= 0.6 * s.remaining:
            start = s.ne
            with s.stage("section"), s.numerics():
                s.section_fit = bool(s.attempt(cap, cross))
            s.section_calls = s.ne - start
            s.population.admit(s)
    s.extended = _extend(s, tasks)
    if s.extended or (
        tasks and s.population is not None and s.n >= 40 and len(tasks) > 3
    ):
        tasks = _masked(s, tasks)
    early = s.n >= 60 and s.budget < 400 * s.n
    if not tasks:
        from ._lift import explore as mixture

        if s.n > 64 and s.ne < 0.13 * s.budget:
            _prompt(s)

        if s.population is not None:
            from ._warm import mirror_try

            with s.stage("approach"), s.numerics():
                eager = False
                if not wide and 8 <= s.n <= 18 and s.remaining > 370 * s.n:
                    from ._sheet import bracket
                    from ._steep import noisy

                    eager = bool(s.attempt(18, noisy))
                    if not eager:
                        s.bracket_cache = s.attempt(311, bracket)
                        eager = s.bracket_cache is not None
                if (
                    eager
                    or getattr(s, "early_axis", False)
                    or (
                        not (
                            wide
                            and 8 <= s.n <= 18
                            and getattr(s, "prompt_used", False)
                            and s.ne < 0.01 * s.budget
                        )
                        and s.attempt(180 * s.n + 320, mirror_try)
                    )
                ):
                    s.population.admit(s)
                elif 6 <= s.n <= 18 and s.remaining > 370 * s.n:
                    from ._seed import parents

                    broaden = False
                    if 8 <= s.n and not wide and s.budget < 1500 * s.population.size:
                        from ._activity import ratios

                        waves = s.attempt(75, ratios)
                        if waves is not None:
                            b, _, _, e = np.median(waves, axis=0)
                            broaden = b > -5.75 and e < -8.0
                    if broaden:
                        s.attempt(129 * s.n, parents, 13, 0.12)
                        s.attempt(
                            63 * s.n,
                            bfgs,
                            economical=True,
                            working_set=True,
                            diagonal=0.12,
                        )
                    else:
                        s.attempt(213 * s.n, parents, 6 if wide else 8)
                    s.population.admit(s)
        if not getattr(s, "early_axis", False) and not (
            getattr(s, "prompt_used", False) and getattr(s, "jump_fit", False)
        ):
            mixture(s)
    if not tasks and early:
        from ._radial import explore as envelope

        envelope(s, arm)
    # Only a full-space hunt can reuse the opening covariance matrix.
    covariance = (
        arm
        if tasks and s.population is not None and s.n >= 5
        else _opening(s, counters, bool(tasks), arm)
    )
    if tasks:
        reserve = int(0.048 * s.remaining)
        if s.population is not None and reserve > 32 and (wide or 100 * s.ne >= s.end):
            at = s.ne
            with s.stage("partition"), s.numerics():
                s.affine_patches = bool(s.attempt(12, _affine.detect, len(tasks)))
                if s.affine_patches and tasks[0].contrast > 1.0e4 * tasks[-1].contrast:
                    from ._components import masked

                    if s.attempt(5, masked, tasks):
                        s.affine_patches = False
                if s.affine_patches:
                    groups = [g.indices for g in tasks]
                    merged = s.attempt(0.055 * s.remaining, _affine.merge, groups)
                    if merged and len(merged) == 1:
                        s.joint_search = True
                    elif merged and len(merged) < len(groups):
                        revised = s.attempt(
                            0.025 * s.remaining, _describe, merged, 1.56
                        )
                        if revised:
                            tasks = revised
                            s.regrouped = True
            if s.joint_search:
                _run(s, counters, covariance)
                sample(s)
                return
            if s.affine_patches:
                with s.stage("fit"), s.numerics():
                    s.attempt(s.remaining, _affine.explore, tasks)
                reserve = int(0.048 * s.remaining)
            else:
                # Allocate rejected probes to visits that can reuse an anchor.
                counters.probe_cost = s.ne - at
        rejected = 0
        if s.population is not None and not s.affine_patches:
            from ._harmonic import explore

            before = s.ne
            from ._passive import explore as active_blocks

            solved = active_blocks(s, tasks)
            if not solved:
                solved = explore(s, tasks)
            if not solved:
                from ._latent import explore as latent

                solved = latent(s, tasks)
            if not solved:
                from ._texture import explore as texture

                solved = texture(s, tasks)
            if not solved:
                from ._components import explore as components

                solved = components(s, tasks)
            if not solved:
                rejected = min(max(0, reserve - 32), s.ne - before)
                reserve -= rejected
        counters.groups += len(tasks)
        singles = sum(len(g.indices) == 1 for g in tasks)
        mass = sum(g.mass for g in tasks if len(g.indices) > 1)
        total = s.remaining - reserve + counters.probe_cost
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
        # Very short searches may make fewer visits than there were probes.
        probe_cost = counters.probe_cost - counters.reused
        if s.remaining > reserve - probe_cost + max(0.1 * total, 24 * s.n):
            _run(s, counters, covariance)
        elif s.remaining:
            _finish(s, probe_cost + rejected)
    else:
        if not early:
            from ._radial import explore as envelope

            envelope(s, arm)
        _run(s, counters, covariance, explore=s.population is not None)
    sample(s)


def sample(s):
    """Handle fixed coordinates, nonfinite regions or unspent local search calls."""
    with s.stage("sampling"):
        while s.remaining:
            size = min(s.remaining, max(1, 16384 // len(s.lower)))
            s.batch(s.rng.random((size, s.n)))


def scan_first(s, arm):
    rng = np.random.default_rng(118)
    if getattr(s, "wide_scan", False):
        for _ in range(5):
            v = 0.011
            x = s.x.copy()
            h = s.best
            noise = rng.choice([-1.0, 1.0], size=s.n)
            noise = np.where(np.abs(x - 0.5 + v * noise) > 0.5, -noise, noise)
            strength = np.abs(s.batch(x + v * noise[:, None] * s.eye) - h)
            if 2 <= np.count_nonzero(strength == 0.0) <= 0.8 * s.n:
                s.responsive = np.flatnonzero(strength > 0.0)
            for i in np.argsort(-strength):
                line(
                    s,
                    s.x,
                    s.best,
                    s.eye[i],
                    grid=4 if s.n > 16 else 7,
                    keep=1,
                    steps=4 if s.n > 16 else 6,
                )
        return
    for _ in range(4):
        ids = rng.permutation(s.n)
        for i in ids:
            line(s, s.x, s.best, s.eye[i], grid=4, keep=1, steps=4)
