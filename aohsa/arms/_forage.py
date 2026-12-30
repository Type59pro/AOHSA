"""Independent probes and restarts during a fixed, ungrouped hunt."""

import numpy as np
from scipy.optimize import brentq

from ._polynomial import quartic


def advance(s):
    """Bring forward some fixed line samples when orientation is too costly."""
    if s.remaining < max(116 * s.n + 1000, 150 * s.n):
        return
    if 4 * s.n * s.n + 10 * s.n + 15 < 0.8 * s.remaining:
        from ._polynomial import _slice

        s.degree_line = _slice(s)
        s.forward_calls += 7
        y = s.degree_line[1]
        if np.max(abs(np.diff(y, n=5))) <= 1.0e-10 * np.ptp(y):
            return
    slopes = []
    s.advanced = {}
    # Visit separated intervals on the same 65-point grid as _axis.
    for a in (21, 51, 7, 60, 1, 35, 13, 29):
        x = np.full((3, s.n), 0.5)
        x[:, 0] = np.arange(a, a + 3) / 64.0
        y = s.batch(x)
        s.advanced.update(zip(range(a, a + 3), y))
        s.forward_calls += 3
        if not np.isfinite(y).all():
            return
        tol = 128 * np.finfo(float).eps * max(abs(y).max(), 1.0e-28)
        d = np.diff(y)
        if d[1] - d[0] < -2 * tol:
            return
        if abs(d[1] - d[0]) <= tol and abs(d[0]) > 32 * tol:
            slopes.append(d[0])
            if len(slopes) > 1 and np.ptp(slopes) > 128 * tol:
                s.pending_slice = False
                s.early_fit = True
                return


def _axis(s, j):
    """Find the center of reflection of one slice, rejecting ambiguous fits."""
    grid = 64
    points = np.full((grid + 1, s.n), 0.5)
    points[:, j] = np.linspace(0, 1, grid + 1)
    if j == 0 and s.advanced:
        values = np.empty(grid + 1)
        missing = np.ones(grid + 1, dtype=bool)
        for i, cost in s.advanced.items():
            values[i] = cost
            missing[i] = False
        values[missing] = s.batch(points[missing])
        s.recovered_calls += len(s.advanced)
        s.advanced = None
    else:
        values = s.batch(points)
    if not np.isfinite(values).all():
        return None
    if j == 0 and s.population is not None:
        from ._fractional import curved

        s.curved_slice = curved(values)
    if s.pending_slice and j == 0:
        # Convex piecewise-linear data have resolved constant first
        # differences, with nonnegative jumps at the breakpoints.
        diff = np.diff(values)
        tol = 128 * np.finfo(float).eps * max(abs(values).max(), 1.0e-28)
        curvature = np.diff(diff)
        run = (abs(curvature) <= tol) & (abs(diff[:-1]) > 32 * tol)
        count = run.sum()
        s.linear_slice = bool(
            np.min(curvature) >= -2 * tol
            and count >= 5
            and (np.ptp(diff[1:][run]) > 128 * tol or count >= 50)
        )
    spread = np.ptp(values)
    if spread < 1e-13 * max(1, np.max(abs(values))):
        return None

    if (
        j == 0
        and s.population is not None
        and s.budget < 1500 * s.population.size
        and s.n >= 40
    ):
        # Share the reflection grid with the local budget controller.
        curvature = np.diff(values, n=2)
        variation = np.diff(curvature)
        if np.sum(abs(curvature)) > 1.0e-12 * spread:
            from ._polynomial import stable

            # A positive slice alone can coexist with negative curvature
            # elsewhere. Use the entire grid to reject uneven local bends.
            s.smooth_model = bool(
                curvature.min() > 0.60 * curvature.max()
                and np.max(abs(np.diff(curvature, n=3))) < 1.0e-8 * spread
                and stable(values[2:63:10])
            )
            s.axis_change = np.sum(abs(variation)) / np.sum(abs(curvature))
            s.quadratic_slice = bool(
                np.max(abs(variation)) < 1.0e-10 * spread and curvature.mean() > 0
            )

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
    if getattr(s, "deferred_metric", False):
        from ._polynomial import eligible, verify

        if eligible(s) and verify(s):
            return
    cap = 116 * s.n
    if cap <= s.remaining and s.attempt(cap, _reflect):
        return
    if getattr(s, "curved_slice", False):
        from ._fractional import attempt

        if attempt(s):
            return
    if getattr(s, "quadratic_slice", False):
        from ._polynomial import bounded

        before = s.ne
        s.box_fit = bool(s.attempt(s.remaining, bounded))
        s.box_probes = s.ne - before
        if s.box_fit:
            return
    elif getattr(s, "smooth_model", False):
        from ._polynomial import eligible, verify

        if eligible(s) and verify(s):
            return
    # Each walk takes at most 1 + 18*(2*d + 3) calls. Increase the
    # required number of independent starts quadratically with dimension.
    if horizon >= 6 * s.n**3:
        with s.allowance(0.5 * horizon - (s.ne - start)):
            while s.remaining:
                _walk(s)
