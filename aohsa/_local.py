"""Bounded local probes for the four arms."""

import math

import numpy as np

from ._search import Search, UnreliableModel


def unit(x, *, axis=None):
    length = np.linalg.norm(x, axis=axis, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 1e-50)):
        raise UnreliableModel
    return x / length


def segment(x, direction):
    """Return the interval t for which x + t * direction is in the unit box."""
    moving = abs(direction) > 1e-18
    if not moving.any() or np.any(abs(x[~moving] - 0.5) > 0.5):
        raise UnreliableModel
    left = -x[moving] / direction[moving]
    right = (1.0 - x[moving]) / direction[moving]
    return np.minimum(left, right).max(), np.maximum(left, right).min()


def line(s: Search, x, value, direction, *, grid=65, radius=3.0, keep=3, steps=12):
    """Sample a line and refine the best brackets by safeguarded interpolation."""
    lo, hi = segment(x, direction)
    lo, hi = max(-radius, lo), min(radius, hi)
    if hi - lo < 1e-14:
        return x, value
    t = np.linspace(lo, hi, grid)
    i = t.searchsorted(0.0)
    samples = x + t[:, None] * direction
    costs = np.r_[s.batch(samples[:i]), value, s.batch(samples[i:])]
    t = np.insert(t, i, 0.0)
    valleys = np.flatnonzero(
        (costs <= np.r_[math.inf, costs[:-1]]) & (costs <= np.r_[costs[1:], math.inf])
    )
    best = costs.argmin()
    point = np.clip(x + t[best] * direction, 0.0, 1.0)
    score = costs[best]
    for i in valleys[costs[valleys].argsort()[:keep]]:
        indices = [max(i - 1, 0), i, min(i + 1, grid)]
        a, b, c = t[indices]
        ya, yb, yc = costs[indices]
        for _ in range(steps):
            left, right = b - a, c - b
            if max(left, right) < 1e-12:
                break
            # Infinite samples bound the bracket but cannot define a
            # parabola. Fall back to an interior golden-section probe.
            delta = 0.0
            if math.isfinite(ya) and math.isfinite(yb) and math.isfinite(yc):
                denom = left * (yc - yb) + right * (ya - yb)
                if denom > 0.0 and np.isfinite(denom):
                    delta = ((ya - yb) * right**2 - (yc - yb) * left**2) / (2 * denom)
            if (
                abs(delta) < 1e-8 * max(left, right)
                or not -0.95 * left < delta < 0.95 * right
            ):
                delta = 0.381966 * (-left if left > right else right)
            u = b + delta
            trial = np.clip(x + u * direction, 0.0, 1.0)
            y = s.test(trial)
            if y < score:
                point, score = trial, y
            if y < yb:
                if u < b:
                    c, yc = b, yb
                else:
                    a, ya = b, yb
                b, yb = u, y
            elif u < b:
                a, ya = u, y
            else:
                c, yc = u, y
    return point, score


def sweep(s, directions, **kwargs):
    x, value = s.x, s.best
    for j in s.rng.permutation(len(directions)):
        x, value = line(s, x, value, directions[j], **kwargs)


def curvature(s, x, h, *, dense=False):
    """Central gradient and Hessian using symmetric directional differences."""
    x = np.clip(x, 2 * h, 1 - 2 * h)
    value = s.test(x)
    plus, minus = s.batch(x + h * s.eye), s.batch(x - h * s.eye)
    if not (
        math.isfinite(value) and np.isfinite(plus).all() and np.isfinite(minus).all()
    ):
        raise UnreliableModel
    diagonal = (plus - value) + (minus - value)
    matrix = np.diag(diagonal)
    for j in range(1, s.n):
        d = h * (s.eye[:j] + s.eye[j])
        a = s.batch(x + d)
        b = s.batch(x - d)
        if dense:
            d = h * (s.eye[:j] - s.eye[j])
            mixed = ((a - s.batch(x + d)) + (b - s.batch(x - d))) / 4
        else:
            mixed = ((a - value) + (b - value) - diagonal[j] - diagonal[:j]) / 2
        matrix[j, :j] = matrix[:j, j] = mixed
    if not np.isfinite(matrix).all():
        raise UnreliableModel
    return matrix / h**2, (plus - minus) / (2 * h), x, value


def gradient(s, x, h):
    pos = np.minimum(x + h * s.eye, 1.0)
    neg = np.maximum(x - h * s.eye, 0.0)
    return (s.batch(pos) - s.batch(neg)) / (pos.diagonal() - neg.diagonal())


def bfgs(s, *, delta=2e-8):
    """Projected inverse BFGS with an optional curvature-based starting metric."""
    n = s.n
    inverse = previous = old_grad = None
    if s.remaining > n * (n + 2) + 10:
        hessian, grad, x, _ = curvature(s, s.x, 2e-5)
        vals, basis = np.linalg.eigh(hessian)
        floor = max(1e-20, np.max(abs(vals)) * 1e-8)
        inverse = (basis / np.maximum(abs(vals), floor)) @ basis.T
        move = -inverse @ grad
        s.test(x + move / max(1.0, np.max(abs(move)) / 0.25))
    x, value = s.x, s.best
    for _ in range(6 * n + 10):
        grad = gradient(s, x, delta)
        if not np.isfinite(grad).all():
            return
        if inverse is None:
            inverse = s.eye * (0.03 / max(1e-30, np.linalg.norm(grad)))
        if previous is not None:
            step = x - previous
            change = grad - old_grad
            sy = step @ change
            if sy > 1e-30:
                t = inverse @ change
                inverse += (
                    (1 + change @ t / sy) * np.outer(step, step)
                    - np.outer(step, t)
                    - np.outer(t, step)
                ) / sy
        previous, old_grad = x, grad
        direction = -inverse @ grad
        direction /= max(1.0, np.max(abs(direction)) / 0.15)
        slope = grad @ direction
        if slope >= 0 or not np.isfinite(slope):
            return
        factor = 1.0
        for _ in range(20):
            trial = np.clip(x + factor * direction, 0, 1)
            cost = s.test(trial)
            if cost < value:
                x, value = trial, cost
                break
            factor *= max(
                0.1, min(0.5, -0.5 * factor * slope / (cost - value - factor * slope))
            )
        else:
            return


def polish(s, high=1e-4, low=1e-13, *, cycles=2, directions=None):
    """Try joint parabolic corrections on successively finer symmetric grids."""
    basis = s.eye if directions is None else directions
    x, value = s.x, s.best
    h = high
    while h > low:
        for _ in range(cycles):
            plus, minus = s.batch(x + h * basis), s.batch(x - h * basis)
            if not (
                math.isfinite(value)
                and np.isfinite(plus).all()
                and np.isfinite(minus).all()
            ):
                raise UnreliableModel
            curve = (plus - value) + (minus - value)
            denom = np.maximum(curve, np.max(abs(curve)) * 1e-4 + 1e-50)
            offset = np.clip(0.5 * (minus - plus) / denom, -2, 2) @ basis
            for scale in (1.0, 0.5, 1.75):
                s.test(x + h * offset * scale)
            distance = np.linalg.norm(x - s.x)
            x, value = s.x, s.best
            if distance < 0.1 * h:
                break
        h *= 0.25
