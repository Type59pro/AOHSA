"""Explore supporting planes around a promising corner of a convex function."""

import numpy as np

from .._search import UnreliableModel


def corner(s):
    # A neutral box-center trial is charged in addition to the random
    # initialization. Check linearity along rays only at a sharp improvement.
    if not np.isfinite(s.population.costs).all() or np.ptp(s.population.costs) <= 0:
        return
    x = np.full(s.n, 0.5)
    y = s.test(x)
    s.midpoint_value = y
    costs = s.population.costs
    if 12 <= s.n <= 96 and np.isfinite(y) and y - np.max(costs) > 256 * np.ptp(costs):
        from ._orbit import split

        if s.attempt(16 * s.n, split, y, np.median(costs)):
            s.population.admit(s)
        return
    if (
        s.n < 2
        or s.n > 64
        or not np.isfinite(y)
        or not np.isfinite(costs).all()
        or np.min(costs) - y < 0.025 * np.ptp(costs)
        or y >= np.min(costs)
    ):
        return
    h = 2.0**-19
    t = np.arange(1.0, 4.0)
    d = np.cos(2.32 * np.arange(s.n) + 0.1)
    y1, y2, y3 = s.batch(x + h * t[:, None] * d) - y
    if abs(y1) < 1.0e-11 * abs(y) or max(
        abs(2 * y1 - y2), abs(3 * y1 - y3)
    ) > 1.0e-7 * abs(y1):
        return
    solve(s, x, y)


def groups_at(s, x, y, h=2.0**-16):
    a = s.batch(x + h * s.eye) - y
    b = s.batch(x - h * s.eye) - y
    g = (a - b) * 0.5
    w = (a + b) * 0.5
    if min(w) <= 1.0e-12 * np.max(w) or np.max(abs(g)) < 1.0e-15:
        raise UnreliableModel
    sign = np.sign(-g)
    F = sign[:, None] * s.eye
    pending = list(np.argsort(-(w + abs(g))))
    groups = []
    while pending:
        i = pending.pop(0)
        if pending:
            d = s.batch(x + h * (F[i] - F[pending])) - y
            interaction = (
                w[i] + w[pending] + g[i] * sign[i] - g[pending] * sign[pending] - d
            )
            mask = interaction > 1.0e-5 * np.maximum(w[i], w[pending])
            groups.append([i, *np.array(pending)[mask]])
            pending = list(np.asarray(pending)[~mask])
        else:
            groups.append([i])
    return groups, F


def probe(s, x, y, E, z, step, measured=None):
    q = x + z @ E
    v = s.test(q) - y if measured is None else measured
    for h in [step, 0.125 * step, 0.015625 * step]:
        a = s.batch(q + h * E) - y - v
        if abs((s.test(q - h * np.sum(E, axis=0)) - y - v) + sum(a)) < 1.0e-8 * max(
            abs(a)
        ):
            break
    else:
        raise UnreliableModel
    return a / h, v - (a @ z) / h


def solve(s, x, y, step=2.0**-9):
    groups, F = groups_at(s, x, y)
    p = x.copy()
    for ids in groups:
        E = F[ids]
        m = len(ids)
        if m < 2 or m > 10:
            continue
        u = 0.39 * np.eye(m)[0]
        v = -0.39 * np.eye(m)[-1]
        # Intersect two supporting planes along a chord. A prediction
        # gap reveals another facet. Stop after spanning the block.
        first = probe(s, x, y, E, u, step)
        second = probe(s, x, y, E, v, step)
        grads = [first, second]
        sites = [u, v]
        tests = [(first, second)]
        while len(grads) < m + 1 and tests:
            a, b = tests.pop()
            delta = a[0] - b[0]
            t = (u @ delta + a[1] - b[1]) / ((u - v) @ delta)
            if not 0 < t < 1:
                raise UnreliableModel
            z = u + t * (v - u)
            model = z @ a[0] + a[1]
            value = s.test(x + z @ E) - y
            if abs(value - model) < 1.0e-8 * np.linalg.norm(delta):
                continue
            new = probe(s, x, y, E, z, step, value)
            grads.append(new)
            sites.append(z)
            tests.extend([(a, new), (new, b)])
        if len(grads) < m + 1:
            continue
        A, b = map(np.array, zip(*grads))
        step0 = np.linalg.solve(A[1:] - A[0], b[0] - b[1:])
        if np.max(abs(step0)) > 0.5:
            continue
        # Re-center each supporting plane on a short segment near
        # the intersection to avoid long extrapolation errors.
        D = (np.array(sites) - step0) * 0.00005
        values = s.batch(x + (step0 + D) @ E) - np.sum(A * D, axis=1)
        step0 += np.linalg.solve(A[1:] - A[0], values[0] - values[1:])
        candidate = p + step0 @ E
        value = s.test(candidate)
        if value <= s.best:
            p = candidate
    return p
