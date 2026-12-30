"""Recheck variable interactions when slopes are constant locally but vary across parents."""

import numpy as np

from .._structure import partition


def merge(s, groups):
    """Preserve an interaction detected by any of five reflected probe pairs."""
    components = [set(g) for g in groups]
    for j in range(5):
        # Alternate the box midpoint and the best point found so far.
        for ids in partition(s, center=s.x if j % 2 else 0.5):
            joined = set(ids)
            separate = []
            for part in components:
                if joined & part:
                    joined.update(part)
                else:
                    separate.append(part)
            components = separate + [joined]
    return [np.array(sorted(g)) for g in sorted(components, key=min)]


def detect(s, groups):
    """Check for distinct affine patches through previously evaluated parents."""
    readings = []
    retry = groups >= 4
    direction = np.cos(2.31 * np.arange(s.n) + 0.1)
    parents = s.population
    for k in np.argsort(-parents.costs)[:6]:
        x = parents.points[k]
        if np.any((x < 0.001) | (x > 0.999)):
            continue
        v = parents.costs[k]
        step = 0.00005 * direction
        low, high = s.batch([x - step, x + step])
        if not np.isfinite([v, low, high]).all():
            return False
        scale = max(abs(v), abs(low), abs(high), 1e-20)
        slope = high - low
        curve = (high - v) + (low - v)
        if not readings:
            s.initial_bend = abs(curve)
            s.bend_site = (x.copy(), step, v, curve)
        if abs(slope) < 1e-10 * scale or abs(curve) > 5e-13 * scale:
            if not readings:
                # A pair may cross a kink. Four planned group visits can
                # cover two rejected pairs through incumbent reuse.
                if retry and curve > 0.01 * abs(slope):
                    retry = False
                    continue
                return False
            continue
        if readings and abs(slope - readings[0]) > 1e-6 * max(
            abs(slope), abs(readings[0])
        ):
            return True
        readings.append(slope)
    return False


def surface(s, x, h):
    """Estimate a local slope only if opposite steps have consistent differences."""
    v = s.test(x)
    p = s.batch(x + h * s.eye)
    m = s.batch(x - h * s.eye)
    diff = p - m
    spread = np.max(abs(diff))
    if not np.isfinite(v + spread) or spread <= 1e-14 * max(abs(v), 1e-20):
        return
    if np.max(abs((p - v) + (m - v))) > max(1e-8 * spread, 4e-14 * abs(v)):
        return
    return v, diff / ((x + h) - (x - h))


def intersect(s, radius):
    """Try a common intersection of local planes without knowing the best value.

    Centering the slopes and intercepts eliminates the unknown common height.
    Explore poorly determined directions with the next sample. Each improvement
    requires a real evaluation and all probes count toward the section budget.
    """
    if not np.isfinite(s.best):
        return
    origin = np.clip(s.x, 0.01, 0.99)
    q = origin.copy()
    planes = []
    values = []
    r = radius
    last = 0
    rank = 0
    vt = s.eye
    for k in range(8 * s.n):
        h = r * 0.0016
        d = s.rng.uniform(-1, 1, s.n)
        if k > 1 and rank < s.n:
            d = vt[rank:].T @ (vt[rank:] @ d) + d * 0.013
        x = np.clip(q + r * d, 2 * h, 1 - 2 * h)
        area = surface(s, x, h)
        if area is None:
            continue
        v, g = area
        planes.append(g)
        values.append(g @ (x - origin) - v)
        if len(planes) < 2:
            continue
        a = np.asarray(planes)
        b = np.asarray(values)
        a -= a.mean(axis=0)
        b -= b.mean()
        u, sv, vt = np.linalg.svd(a, full_matrices=len(a) < s.n)
        rank = int((sv > 1e-7 * max(sv[0], np.linalg.norm(g))).sum())
        if rank > 0:
            q = np.clip(
                origin + vt[:rank].T @ ((u[:, :rank].T @ b) / sv[:rank]), 0.0, 1.0
            )
            if rank > last or rank == s.n:
                s.test(q)
                last = rank
            if rank == s.n:
                return True
        if (k + 1) % s.n == 0:
            r *= 0.65
    return False


def explore(s, tasks):
    """Rotate between groups across shrinking scales before the longer visits."""
    allowance = min(int(0.19 * s.remaining), 1000 * s.n)
    with s.allowance(allowance):
        for radius in (0.14, 0.024, 0.004, 0.00065, 0.0001, 0.000015):
            for group in tasks:
                ids = group.indices
                n = len(ids)
                if n < 2 or s.remaining < (2 * n + 1) * (n + 1) + 1:
                    continue
                section = s.section(ids, s.x, min(allowance // len(tasks), s.remaining))
                section.test(s.x[ids])
                section.attempt(section.remaining, intersect, radius)
    s.population.admit(s)
