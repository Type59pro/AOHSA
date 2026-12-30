"""Revisit competing line minima after the rest of the coordinates have moved."""

import numpy as np
from scipy.linalg import eig

from .._local import segment, unit
from .._search import UnreliableModel
from .._structure import joint


def _one_sided(s, x, h):
    """Estimate each mixed derivative once, reusing both axis values."""
    x = np.clip(x, 2 * h, 1 - 2 * h)
    base = s.test(x)
    axis = s.batch(x + h * s.eye)
    if not np.isfinite(base) or not np.isfinite(axis).all():
        raise UnreliableModel
    matrix = np.empty((s.n, s.n))
    for j in range(s.n):
        pairs = s.batch(x + h * (s.eye[: j + 1] + s.eye[j]))
        if not np.isfinite(pairs).all():
            raise UnreliableModel
        delta = (pairs - axis[: j + 1]) - (axis[j] - base)
        matrix[j, : j + 1] = matrix[: j + 1, j] = delta
    if not np.isfinite(matrix).all():
        raise UnreliableModel
    return matrix


def compact(s, anchor, h):
    """Use a pair of triangular stencils when three symmetric ones cannot fit."""
    matrices = [
        _one_sided(s, anchor + s.rng.normal(size=s.n) * 0.004, h) for _ in range(2)
    ]
    values, vec = eig(*matrices)
    if not np.isfinite(values).all() or abs(values.imag).max() > 1.0e-3:
        return joint(np.stack(matrices), tolerance=0.10)
    frame = unit(vec.real.T, axis=1)
    if np.linalg.cond(frame) > 30:
        raise UnreliableModel
    return frame


def _focus(s, x, w, u, h, loops):
    """Refit the competing valleys at progressively finer scales."""
    a, b = segment(x, w)
    if not len(u) or b - a < 2 * h:
        return np.empty(0)
    for _ in range(loops):
        u = np.clip(u, a + h, b - h)
        offsets = (u[:, None] + np.array([-h, 0.0, h])).ravel()
        z = s.batch(x + offsets[:, None] * w).reshape(-1, 3)
        if not np.isfinite(z).all():
            raise UnreliableModel
        left, mid, right = z.T
        gap = np.maximum((left - mid) + (right - mid), 1.0e-50)
        u += np.clip((left - right) * 0.5 / gap, -1.5, 1.5) * h
        h *= 0.1
    u = np.clip(u, a, b)
    s.batch(x + u[:, None] * w)
    # Express every location relative to the actual accepted point.
    return u - (s.x - x) @ w


def _scan(s, x, w, rad, grid, keep):
    a, b = segment(x, w)
    t = np.linspace(max(-rad, a), min(b, rad), grid)
    step = t[1] - t[0]
    if step < 1.0e-13:
        return np.empty(0), step
    y = s.batch(x + t[:, None] * w)
    if not np.isfinite(y).all():
        raise UnreliableModel
    ids = np.flatnonzero((y <= np.r_[y[1:], np.inf]) & (y <= np.r_[np.inf, y[:-1]]))
    ix = ids[y[ids].argsort()[:keep]]
    left = y[np.maximum(0, ix - 1)]
    right = y[np.minimum(grid - 1, ix + 1)]
    gap = np.maximum((left - y[ix]) + (right - y[ix]), 1.0e-40)
    return t[ix] + 0.5 * step * (left - right) / gap, step * 0.16


def revisit(s, frame):
    """Save line minima once, recheck them, then run a narrower sweep."""
    cache = {}
    for rad, grid, keep, steps in [
        (0.245, 61, 4, 3),
        (0.0004, 0, 4, 2),
        (0.15, 39, 3, 3),
    ]:
        for i in s.rng.permutation(len(frame)):
            w = frame[i]
            x = s.x
            u, h = _scan(s, x, w, rad, grid, keep) if grid else (cache[i], rad)
            cache[i] = _focus(s, x, w, u, h, steps)


def wide(s, frame, *, single=False):
    """Revisit distant minima before resolving close competing wells."""
    sweeps = [(0.21, 49, 2), (0.3, 33, 2), (0.095, 13, 1)]
    # Under a compact allowance, leave time for two spacing checks.
    if single:
        sweeps = [(0.19, 27, 1)]
    for rad, grid, steps in sweeps:
        for i in s.rng.permutation(s.n):
            x, w = s.x, frame[i]
            u, h = _scan(s, x, w, rad, grid, 2)
            _focus(s, x, w, u, h, steps)


def _check_skew(s, x, frame, scale, slope):
    """Revisit isolated asymmetric directions when most local shapes agree."""
    width = 0.0015 / scale
    delta = width[:, None] * frame
    # Subtract the linear part of the odd response at the larger step.
    odd = abs((s.batch(x + delta) - s.batch(x - delta)) - slope * width / 1e-5)
    if not np.isfinite(odd).all():
        return
    center = np.median(odd)
    outliers = np.flatnonzero(abs(odd - center) > 0.05 * center)
    if 0 < len(outliers) <= max(1, s.n // 16):
        for i in outliers:
            if s.remaining < 115 + 10 * s.n + 190:
                return
            start = s.x
            u, h = _scan(s, start, frame[i], 0.4, 85, 3)
            _focus(s, start, frame[i], u, h, 3)


def recheck_spacing(s, frame, *, check=False):
    """Estimate shared spacings of competing minima in curvature-scaled units."""
    n = s.n
    if s.remaining < 12 * n + 190:
        return
    x, value = s.x, s.best
    h = 1.0e-5
    a, b = s.batch(x + h * frame), s.batch(x - h * frame)
    curve = (a - value) + (b - value)
    mid = np.median(curve)
    if mid <= 0 or not np.isfinite(curve).all():
        return
    scale = np.sqrt(np.clip(curve / mid, 0.25, 4.0))
    if check and s.remaining >= 12 * n + 190:
        _check_skew(s, x, frame, scale, a - b)
    span = np.array(
        [min(-a, b) * z for (a, b), z in zip((segment(x, w) for w in frame), scale)]
    )
    # Only the compact private trajectory has room to seek more evidence.
    limit = 6 if s.population is None and n >= 70 else 3
    ids = np.argsort(-span)[:limit]
    fits = []
    for i in ids:
        if len(fits) == 2 and np.all(abs(fits[1] - fits[0]) < 0.05 * fits[0]):
            break
        if len(fits) > 2:
            values = np.stack(fits)
            center = np.median(values, axis=0)
            if np.sum(np.all(abs(values - center) < 0.04 * center, axis=1)) >= 2:
                break
            if s.remaining < 10 * n + 190:
                break
        w = frame[i] / scale[i]
        lo, hi = segment(x, w)
        t = np.linspace(max(-0.40, lo), min(0.40, hi), 103)
        y = s.batch(x + t[:, None] * w)
        if not np.isfinite(y).all():
            return
        ix = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])) + 1
        ix = ix[abs(t[ix]) > 2 * (t[1] - t[0])]
        if len(ix) < 3 or t[1] - t[0] < 1.0e-12:
            continue
        ix = ix[y[ix].argsort()[:7]]
        gap = (y[ix - 1] - y[ix]) + (y[ix + 1] - y[ix])
        u = t[ix] + 0.5 * (t[1] - t[0]) * (y[ix - 1] - y[ix + 1]) / gap
        span = t[1] - t[0]
        for f in [0.2, 0.025]:
            h = span * f
            left, cen, right = (
                s.batch(
                    x
                    + (u[:, None] + h * np.array([-1.0, 0.0, 1.0])).ravel()[:, None] * w
                )
                .reshape(-1, 3)
                .T
            )
            u += (
                0.5
                * h
                * np.clip(
                    (left - right) / np.maximum(1.0e-30, (left - cen) + (right - cen)),
                    -2.0,
                    2.0,
                )
            )
        v = s.batch(x + u[:, None] * w)
        fits.append(np.sort(abs(u[v.argsort()[:2]])))
    if len(fits) < 2:
        return
    dist = np.median(fits, axis=0)
    if np.sum(np.all(abs(np.stack(fits) - dist) < 0.04 * dist, axis=1)) < 2:
        return
    gaps = np.array([dist[0], dist[1], dist[1] - dist[0]])
    offsets = np.r_[gaps, -gaps]
    # Offer the best move along each axis and check it against the updated incumbent.
    for i in range(n):
        w = frame[i] / scale[i]
        x, value = s.x, s.best
        y = s.batch(x + offsets[:, None] * w)
        j = np.argmin(y)
        if y[j] >= value:
            continue
        _focus(s, x, w, offsets[[j]], 0.0003, 3)
