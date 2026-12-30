"""Wide coordinate moves and smoothed gradients on rough, unstructured objectives."""

import numpy as np

from .._local import sweep


def _difference(s, x, direction, step, *, screen=False, center=None):
    points = x + step * direction
    if screen:
        # Smooth prefixes rarely justify a second scale. Keep the original
        # evaluation order and require the full stencil for any positive.
        v = s.batch(points[:4])
        if not np.isfinite(v).all():
            return None
        floor = 256 * np.finfo(float).eps * max(1.0e-25, abs(v).max())
        # Retain the fifth point for curvature changes above the noise
        # threshold of the full test, even on very steep slopes.
        threshold = min(32 * floor, 1.0e-5 * np.ptp(v))
        if abs(np.diff(v, n=3)[0]) <= threshold:
            return None
        v = np.concatenate((v, s.batch(points[4:])))
    elif center is not None:
        # Snapshot the known center before either neighbor can improve it.
        v = np.insert(s.batch(points[[0, 1, 3, 4]]), 2, center)
    else:
        v = s.batch(points)
    if not np.isfinite(v).all():
        return 0.0, 0.0, 0.0, 0.0, np.inf
    floor = 256 * np.finfo(float).eps * max(1.0e-25, abs(v).max())
    if screen:
        s.central_cost = v[2]
        s.radial_probe = bool(abs(v - v[::-1]).max() <= 1e-7 * np.ptp(v))
    second = np.diff(v, n=2)
    if screen:
        s.curved_well = bool(
            v[2] < min(v[1], v[3])
            and abs(v - v[::-1]).max() < 0.012 * np.ptp(v)
            and min(second[0], second[-1]) > 0.001 * np.ptp(v)
        )
        # A tilted cone is affine on either open half of the chord.
        s.tilted_probe = bool(
            not s.radial_probe
            and v[2] < min(v[1], v[3])
            and max(abs(second[0]), abs(second[-1])) < 1.0e-4 * np.ptp(v)
        )
    third = np.diff(second)
    if screen:
        s.bent_chord = bool(abs(third).max() > max(32 * floor, 1.0e-5 * np.ptp(v)))
    return abs(np.diff(third)[0]), abs(third).max(), abs(second).max(), np.ptp(v), floor


def rough(s):
    """Confirm small-scale irregularity where a restart would begin."""
    d = np.arange(s.n)
    t = np.arange(-2, 3)[:, None]
    direction = t * np.cos(1.964 * d + 0.53)
    coarse = _difference(s, 0.5, direction, 1.0e-5, screen=s.n >= 24)
    if coarse is None:
        return False
    a, b, c, spread, noise = coarse
    if a > max(noise, 0.005 * spread):
        # Preserve the original two-scale evidence on strong signals.
        fine, _, _, scale, floor = _difference(s, 0.5, direction, 1.0e-7)
        if fine > max(floor, 1.0e-5 * scale):
            return True
    elif max(a, 0.5 * b) <= max(0.4 * c, 1.0e-4 * spread, 32 * noise):
        return False
    if s.x is None or s.remaining < 5:
        return False
    # A steep slope can mask high differences. Check a second direction at
    # the incumbent and keep the stencil inside the box near a boundary.
    anchor = np.clip(s.x, 2.0e-7, 1.0 - 2.0e-7)
    cross = t * np.cos(1.476 * d + 1.38)
    value = s.best if s.n >= 24 and np.array_equal(anchor, s.x) else None
    a, b, _, spread, noise = _difference(s, anchor, cross, 1.0e-7, center=value)
    return bool(max(a, 0.5 * b) > max(8 * noise, 1.0e-5 * spread))


def _descent(s, h):
    """Approximate directional slopes over a finite interval and update BFGS."""
    n = s.n
    x, value = s.x, s.best
    inverse = np.eye(n)
    prev = None
    step = None
    for _ in range(10 * n + 8):
        if s.remaining < 2 * n + 8:
            return
        a, b = s.batch(x + h * s.eye), s.batch(x - h * s.eye)
        grad = (a - b) / (2 * h)
        if not np.isfinite(grad).all():
            return
        if prev is not None:
            y = grad - prev
            r = step @ y
            if r > 1.0e-16:
                v = inverse @ y
                inverse += (1 + y @ v / r) * np.outer(step, step) / r - (
                    np.outer(step, v) + np.outer(v, step)
                ) / r
        else:
            inverse *= 0.04 / max(np.linalg.norm(grad), 1e-18)
        d = -inverse @ grad
        d /= max(1.0, max(abs(d)) / 0.24)
        t = np.array([2.0, 1.0, 0.55, 0.24, 0.11, 0.055, 0.02, 0.006])
        trials = x + t[:, None] * d
        costs = s.batch(trials)
        if costs.min() >= value:
            return
        j = np.argmin(costs)
        prev = grad
        step = np.clip(trials[j], 0, 1) - x
        x = x + step
        value = costs[j]


def windows(s):
    """Grant up to four short visits, returning unused calls on weak progress."""
    step = int(0.20 * s.remaining) // 4
    if step < 2 * s.n + 10:
        return
    previous = 0.0
    failures = 0
    for _ in range(4):
        old, start = s.best, s.ne
        s.attempt(step, explore)
        rate = (old - s.best) / max(1, s.ne - start)
        failures = failures + 1 if rate <= previous else 0
        if failures >= 2:
            break
        previous = 0.25 * (previous + rate)


def explore(s):
    cap = s.remaining
    for h in (0.12, 0.05, 0.015, 0.004, 0.001, 0.0003):
        if s.remaining < 2 * s.n + 10:
            break
        s.attempt(
            min(s.remaining, cap * 0.23),
            sweep,
            s.eye,
            grid=31,
            keep=1,
            steps=14,
            radius=h * 4,
        )
        s.attempt(min(s.remaining, cap * 0.25), _descent, h)
