"""Independent probes and restarts during a fixed, ungrouped hunt."""

import numpy as np
from scipy.optimize import brentq

from ._polynomial import quartic


def _axis(s, j):
    """Find the center of reflection of one slice, rejecting ambiguous fits."""
    grid = 64
    points = np.full((grid + 1, s.n), 0.5)
    points[:, j] = np.linspace(0, 1, grid + 1)
    values = s.batch(points)
    if not np.isfinite(values).all():
        return None
    spread = np.ptp(values)
    if spread < 1e-13 * max(1, np.max(abs(values))):
        return None

    # Reflection pairs have a common index sum k. Convolution gives their
    # cross product. Exclude shifts with fewer than 13 overlapping samples.
    z = (values - values.mean()) / spread
    prefix = np.r_[0.0, np.cumsum(z * z)]
    k = np.arange(12, 2 * grid - 11)
    left, right = np.maximum(0, k - grid), np.minimum(k, grid)
    square = prefix[right + 1] - prefix[left]
    mismatch = (square - np.convolve(z, z)[k]) / (right - left + 1)

    def sample(t):
        probes = np.full((len(t), s.n), 0.5)
        probes[:, j] = t
        return s.batch(probes)

    def difference(center, radius):
        plus, minus = sample([center + radius, center - radius])
        return (plus - minus) / spread

    for index in np.argsort(mismatch)[:2]:
        center = k[index] / (2 * grid)
        width = min(center, 1 - center)
        radii = width * np.array([0.2, 0.36, 0.5, 0.65, 0.82])
        h = 0.35 / grid
        offsets = np.r_[radii, -radii]
        a, b, c, d = np.split(
            sample(np.r_[center - h + offsets, center + h + offsets]), 4
        )
        lo, hi = a - b, c - d
        # Take the steepest crossing. Confirm it using three unused radii.
        slopes = np.where(lo * hi <= 0, abs(lo - hi), 0)
        best = slopes.argmax()
        if slopes[best] < 1e-7 * spread:
            continue
        try:
            root = brentq(
                difference, center - h, center + h, args=(radii[best],), xtol=1e-15
            )
        except (ValueError, RuntimeError):
            continue
        if all(abs(difference(root, width * q)) < 1e-8 for q in (0.23, 0.47, 0.78)):
            return root
    return None


def _reflect(s):
    point = np.empty(s.n)
    for j in range(s.n):
        center = _axis(s, j)
        if center is None:
            return False
        point[j] = center
    s.test(point)
    return True


def _walk(s):
    """Descend at multiple scales, starting independently of the parents."""
    x = s.rng.random(s.n)
    value = s.test(x)
    for radius in (0.24, 0.13, 0.075, 0.045, 0.022, 0.012, 0.004, 0.001, 0.0001):
        for rep in range(2):
            basis = (
                s.eye if rep == 0 else np.linalg.qr(s.rng.normal(size=(s.n, s.n)))[0]
            )
            steps = radius * basis
            probes = np.clip(x + np.concatenate([steps, -steps]), 0, 1)
            values = s.batch(probes)
            plus, minus = np.split(values, 2)
            curvature = plus + minus - 2 * value
            floor = max(1e-30, np.max(abs(curvature)) * 0.04)
            offset = 0.5 * (minus - plus) / np.maximum(curvature, floor)
            direction = np.clip(offset, -1, 1) @ steps
            trials = np.clip(x + np.array([1, 0.45, 1.65])[:, None] * direction, 0, 1)
            costs = s.batch(trials)
            # Retain the best single direction without evaluating it twice.
            i, j = costs.argmin(), values.argmin()
            if min(costs[i], values[j]) >= value:
                break
            if costs[i] <= values[j]:
                x, value = trials[i], costs[i]
            else:
                x, value = probes[j], values[j]


def forage(s, horizon):
    """Test a structure once. Return unused calls to the four arms."""
    start = s.ne
    # Five curvature stencils, term interpolation, checks and two proposals.
    cost = 4 * s.n * s.n + 10 * s.n + 15
    if cost <= s.remaining and s.attempt(cost, quartic):
        return
    cap = 116 * s.n
    if cap <= s.remaining and s.attempt(cap, _reflect):
        return
    # Each walk takes at most 1 + 18*(2*d + 3) calls. Increase the
    # required number of independent starts quadratically with dimension.
    if horizon >= 6 * s.n**3:
        with s.allowance(0.5 * horizon - (s.ne - start)):
            while s.remaining:
                _walk(s)
