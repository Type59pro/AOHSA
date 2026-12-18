"""Probe jump directions and estimate a local step on a partly discrete surface."""

import numpy as np

from .._local import segment, sweep, unit
from .._search import UnreliableModel


def _boundary(s, x, direction):
    """Find a change in the level along a feasible segment, if there is one."""
    hi = min(segment(x, direction)[1], 0.65)
    if hi < 1e-6:
        return None
    left = s.test(x)
    right = s.test(x + hi * direction)
    if not np.isfinite(left + right) or left == right:
        return None
    lo = 0.0
    for _ in range(33):
        mid = 0.5 * (lo + hi)
        value = s.test(x + mid * direction)
        if value == left:
            lo = mid
        else:
            hi, right = mid, value
    return x + 0.5 * (lo + hi) * direction, left, right


def _normal(s, x, direction, left, right):
    """Estimate the normal by bracketing nearby crossings on parallel rays."""
    h, radius = 4e-6, 6.0
    for _ in range(3):
        position = np.zeros(s.n)
        starts = x + h * s.eye
        width = radius
        for _ in range(19):
            scores = s.batch(starts + (h * position)[:, None] * direction)
            if np.any((scores != left) & (scores != right)):
                break
            width *= 0.5
            position += np.where(scores == right, -width, width)
        else:
            if np.max(abs(position)) < radius - 1.5 * width:
                return unit(-position)
            radius *= 8
        h *= 0.4
    return None


def _frame(s):
    """Discard ambiguous crossings or normals inconsistent with earlier ones."""
    rows = []
    for _ in range(3 * s.n):
        d = s.rng.standard_normal(s.n)
        if rows:
            frame = np.stack(rows)
            d -= (frame @ d) @ frame
        direction = unit(d)
        x = np.clip(s.x + 0.03 * s.rng.standard_normal(s.n), 0.025, 0.975)
        change = _boundary(s, x, direction)
        if change is None:
            continue
        location, left, right = change
        normal = _normal(s, location, direction, left, right)
        if normal is None:
            continue
        if rows:
            component = normal - (frame @ normal) @ frame
            if np.linalg.norm(component) < 0.91:
                continue
            normal = unit(component)
        rows.append(normal)
        if len(rows) == s.n:
            return np.stack(rows)
    raise UnreliableModel


def _step(s, frame, x, radius):
    """Fit a quadratic in measured response coordinates.

    For each direction use its strongest interaction with a second one as
    a scale. Mixed differences cancel additive terms. A flat segment may
    therefore have zero displacement even at a nonzero physical distance.
    """
    n = s.n
    base = s.test(x)
    bounds = np.array([segment(x, w) for w in frame])
    half = 0.43 * np.minimum(-bounds[:, 0], bounds[:, 1])
    probes = np.minimum(half, radius)[:, None] * frame
    plus, minus = s.batch(x + probes), s.batch(x - probes)
    matrix = np.zeros((n, n))
    for j in range(1, n):
        diff = s.batch(x + probes[:j] + probes[j]) - plus[:j] - plus[j] + base
        matrix[j, :j] = matrix[:j, j] = diff
    peer = np.argmax(abs(matrix), axis=1)
    shifts = probes[peer]
    scale = matrix[np.arange(n), peer]
    if np.any(scale == 0):
        return None
    # The positive probe defines unit displacement. The negative one
    # can cross a different number of level sets.
    ratio = (s.batch(x - probes + shifts) - plus[peer] - minus + base) / scale
    if np.any(np.abs(ratio * (1 - ratio)) < 1e-4):
        return None
    diagonal = 2 * ((minus - base) - ratio * (plus - base)) / (ratio * (ratio - 1))
    linear = plus - base - 0.5 * diagonal
    np.fill_diagonal(matrix, diagonal)
    target = -np.linalg.solve(matrix, linear)
    if not np.isfinite(target).all():
        raise UnreliableModel

    # Bracket the requested displacement in the box and retain the
    # closest available response when the exact one cannot be attained.
    limits = np.array([segment(x + j, w) for j, w in zip(shifts, frame)])
    lo = np.maximum(bounds[:, 0], limits[:, 0])
    hi = np.minimum(bounds[:, 1], limits[:, 1])
    best = np.zeros(n)
    error = abs(target)
    for _ in range(19):
        step = 0.5 * (lo + hi)
        a = s.batch(x + step[:, None] * frame)
        b = s.batch(x + step[:, None] * frame + shifts)
        response = (b - a - plus[peer] + base) / scale
        left = response < target
        lo[left], hi[~left] = step[left], step[~left]
        improve = abs(response - target) < error
        best[improve] = step[improve]
        error = np.minimum(error, abs(response - target))
    s.test(x + best @ frame)
    return error.mean()


def cross(s, hunt):
    frame = _frame(s)
    hunt.basis, hunt.inverse = frame, frame.T
    hunt.counters.oriented += 1
    for k, radius in enumerate((0.39, 0.25, 0.1, 0.12, 0.39)):
        x = np.clip(s.x, 0.02, 0.98) if k else np.full(s.n, 0.5)
        if k == 2:
            x = np.clip(0.92 * s.x + 0.08 * s.rng.uniform(0.28, 0.72, s.n), 0.08, 0.92)
        err = s.attempt(s.remaining, _step, frame, x, radius)
        if (err is not None and err < 1e-6) or s.remaining < 2500:
            break
    for radius in (0.012, 0.003):
        s.attempt(s.remaining, sweep, frame, grid=19, steps=31, keep=1, radius=radius)
