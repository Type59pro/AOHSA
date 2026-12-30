"""Budgeted restarts around a newly discovered central minimum."""

import numpy as np

from .._local import bfgs
from ._covariance import Covariance


def _tilted(s):
    """Estimate an affine tilt from opposite pairs before comparing equal radii."""
    center, value = s.x.copy(), s.best
    h = 0.001
    high, low = s.batch(center + h * s.eye), s.batch(center - h * s.eye)
    if s.best < value or not np.isfinite(high + low).all():
        return
    slopes = (high - low) / (2 * h)
    radial = (high + low) * 0.5 - value
    if min(radial) <= 0 or np.ptp(radial) > 1.0e-6 * max(radial):
        return
    _shells(s, slopes)


def _shells(s, slopes=None):
    """Look for a lower sector of an apparently radial basin."""
    size = s.population.size
    center = s.x.copy()
    radius = 0.15 * np.sqrt(s.n)
    for _ in range(1 + s.remaining // size):
        if s.remaining < max(size, 35 * s.n):
            return
        delta = s.rng.uniform(-1.0, 1.0, (2 * size, s.n))
        delta *= radius / np.maximum(
            np.linalg.norm(delta, axis=1, keepdims=True), 1e-35
        )
        delta = delta[np.abs(delta).max(axis=1) <= 0.5][:size]
        if len(delta) < max(2, size // 2):
            continue
        points = center + delta
        values = s.batch(points)
        if not np.isfinite(values).all() or not np.array_equal(s.x, center):
            return
        if slopes is not None:
            values = values - delta @ slopes
        median = np.median(values)
        noise = 2048 * np.finfo(float).eps * max(abs(median), abs(s.best), 1e-12)
        tolerance = max(1e-6 * abs(median - s.best), noise)
        if np.median(abs(values - median)) > tolerance:
            return
        best = values.argmin()
        if values[best] < median - tolerance:
            # Refine on a private path so a higher starting value can improve
            # away from the center. The parent records every evaluation.
            local = s.section(np.arange(s.n), center, min(s.remaining, 145 * s.n))
            local.test(points[best])
            local.attempt(local.remaining, bfgs)
            if not np.array_equal(s.x, center):
                return


def _distant(s, history):
    points = s.rng.uniform(0.08, 0.92, (10, s.n))
    visited = np.asarray(history[-6:] + [s.x])
    distances = np.linalg.norm(points[:, None] - visited, axis=2)
    return points[distances.min(axis=1).argmax()]


def disperse(s, counters):
    """Move to an unvisited region and release stalled visits early."""
    size = s.population.size
    history = []
    repeated = False
    for _ in range(70):
        if s.remaining < 20 * size:
            return
        trapped = np.all(s.x == 0.5)
        arm = Covariance()
        arm._initialize(s)
        arm.sigma = 0.21
        arm.damping *= 0.72
        if trapped:
            arm.center = _distant(s, history)
        at, old = s.ne, s.best
        width = max(12, s.n // 2)
        limit = 220 * size
        if repeated:
            limit = int(limit * 0.72)
        idle = 0
        with s.stage("population"):
            while s.ne - at < limit and s.remaining:
                point = arm.center.copy()
                before = s.best
                amount = min(width * size, limit - (s.ne - at), s.remaining)
                start = s.ne
                s.attempt(amount, arm, None)
                if start == s.ne:
                    break
                scale = arm.sigma * np.sqrt(max(1e-60, np.trace(arm.matrix)))
                motion = np.linalg.norm(arm.center - point)
                idle = idle + 1 if s.best >= before else 0
                stalled = idle >= 4 and motion < 0.21 * 0.07 * np.sqrt(s.n)
                if idle and (scale < 1e-6 * np.sqrt(s.n) or stalled):
                    break
        calls = s.ne - at
        if not calls:
            return
        s.starts.append(calls)
        s.arm_counts[1] += calls
        counters.visits[1] += 1
        counters.gains[1] += int(s.best < old)
        counters.resets[1] += 1
        close = any(
            np.linalg.norm(arm.center - p) < 0.21 * np.sqrt(s.n) for p in history[-5:]
        )
        history.append(arm.center.copy())
        repeated = s.best >= old and (close or trapped)
