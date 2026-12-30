"""Share the cost of validated models among blocks of very different scales."""

import numpy as np

from .._local import bfgs, curvature, line, polish, sweep
from .._structure import joint
from ._cusp import estimate, refine
from ._orientation import _rotations, normalized
from ._polynomial import quartic
from ._symmetry import locate


def eligible(s, tasks):
    if s.affine_patches or s.ne < 0.01 * s.budget:
        return False
    ordered = sorted((g for g in tasks if len(g.indices) > 1), key=lambda g: g.contrast)
    if len(ordered) < 2 or len(ordered[0].indices) < 5:
        return False
    mass = sum(g.allowance for g in tasks)
    return (
        ordered[0].contrast < 0.035 * ordered[1].contrast
        and sum(g.allowance >= 0.30 * mass for g in ordered) >= 2
    )


def _profile(s, *, revisit):
    """Learn directions from curvature and combine the best line displacements."""
    n = s.n
    if s.remaining < 2 * (n + 1) ** 2 + 30 * n:
        return False
    x = 0.5 + 0.23 * np.sin(
        1.217 * (np.arange(3) + 1)[:, None] * np.arange(1, n + 1)
        + np.arange(3)[:, None]
    )
    h = np.array([curvature(s, p, 8.0e-6)[0] for p in x[:2]])
    e, frame = _rotations(normalized(h))
    if e > 0.001:
        if s.remaining < (n + 1) ** 2 + 32 * n:
            return False
        h = np.concatenate((h, [curvature(s, x[2], 8.0e-6)[0]]))
        frame = joint(h, tolerance=0.003)
    c = np.full(n, 0.5)
    value = s.test(c)
    target = c.copy()
    for d in frame:
        x, _ = line(s, c, value, d, grid=55, keep=6, steps=10, radius=0.7)
        target += x - c
    # The box can truncate individual lines. Validate the joint proposal and
    # revisit from the best feasible location if there is room.
    s.test(target)
    if n < 20 or (revisit and s.remaining >= 70 * n):
        s.attempt(s.remaining, sweep, frame, radius=0.72, grid=51, steps=12, keep=4)
    s.attempt(
        min(s.remaining, 25 * n), polish, high=0.0005, low=1.0e-9, directions=frame
    )
    return True


def _section(s, g, budget):
    ids = g.indices
    block = s.section(ids, s.x, budget)
    block.x = s.x[ids].copy()
    block.point = block.x.copy()
    block.best = s.best
    return block


def _mirror(q, long_run, precise):
    n = q.n
    if long_run:
        k = max(12, min(n + 1, 24))
        density = 345
    else:
        k = 12
        density = min(
            365, int((q.remaining - k * (n + 1) ** 2 - 240 - 18 * n) / (1.97 * n))
        )
        if n >= 12:
            density = min(
                365, int((q.remaining - k * (n + 1) ** 2 - 300 - 39 * n) / (1.95 * n))
            )
    if density < 140:
        return False
    if not q.attempt(q.remaining, locate, k, density, precise=precise):
        return False
    q.attempt(q.remaining, bfgs)
    q.attempt(q.remaining, polish)
    return True


def model_blocks(s, groups):
    """Keep a batch per block for the subsequent conventional searches."""
    ordered = sorted(groups, key=lambda g: -g.contrast)

    def available():
        return max(0, s.remaining - s.population.size * len(groups))

    short = s.extended and s.budget < 1500 * s.population.size
    if short:
        # Give the two strongest blocks a chance to improve the incumbent
        # while the more expensive directional models are still unavailable.
        for g in ordered[:2]:
            n = len(g.indices)
            cap = min(available(), 18 * n)
            if cap > 0:
                q = _section(s, g, cap)
                q.attempt(q.remaining, bfgs)
    solved = set()
    for g in ordered[:-1]:
        n = len(g.indices)
        cost = 4 * n * n + 12 * n + 40
        if available() < cost:
            break
        q = _section(s, g, available())
        if q.attempt(cost, quartic):
            s.block_fits += 1
            solved.add(id(g))
            continue
        if n >= len(ordered[0].indices) and q.attempt(
            min(q.remaining, 3 * (n + 1) ** 2 + 255 * n), _profile, revisit=False
        ):
            s.profile_fits += 1
            solved.add(id(g))
            continue
        if q.remaining >= 8 * n * (n + 1) + 64 and q.attempt(
            11 * n * (n + 1) + 200, estimate, samples=10 if short else 16
        ):
            q.attempt(min(q.remaining, 300), refine)
            s.cusp_fits += 1
            solved.add(id(g))
    weak = ordered[-1]
    n = len(weak.indices)
    if (
        n >= max(len(t.indices) for t in ordered[:-1])
        and available() >= 2 * (n + 1) ** 2 + 50 * n
    ):
        q = _section(s, weak, available())
        if q.attempt(q.remaining, _profile, revisit=True):
            s.profile_fits += 1
            solved.add(id(weak))
    elif available() > 8 * (n + 1) ** 2 + 250 * n:
        q = _section(s, weak, available())
        if _mirror(q, s.budget >= 1500 * s.population.size, short):
            s.mirror_fits += 1
            solved.add(id(weak))
    if (
        s.extended
        and ordered[0].contrast > 1.0e6 * ordered[1].contrast
        and available() > 1500
    ):
        # Refine the dominant block in the updated, less noisy context.
        g = ordered[0]
        n = len(g.indices)
        q = _section(s, g, min(s.remaining // 2, (n + 1) ** 2 + 28 * n))
        q.attempt(q.remaining, bfgs, delta=2.0e-10)
    s.population.admit(s)
    return solved
