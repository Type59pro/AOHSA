"""Validate low-dimensional structure before paying for a dense local model."""

import numpy as np

from .._search import UnreliableModel
from ._polynomial import _bounded_minimum, constrained


def radial(s, d, t, y, degree):
    """Recognize powers of positive quadratic forms by the parallelogram law."""
    e = np.sin(1.981 * np.arange(s.n) + 0.8)
    D = np.stack([e, (d + e) / 2, (d - e) / 2])
    keep = t != 0.0
    V = s.batch((0.5 + t[keep, None] * D[:, None, :]).reshape(-1, s.n)).reshape(
        len(D), -1
    )
    M = np.vstack([y, np.insert(V, len(t) // 2, y[len(t) // 2], axis=1)])
    P = np.polynomial.polynomial.polyvander(t, degree)
    coef = np.linalg.lstsq(P, M.T, rcond=None)[0]
    if not np.isfinite(coef).all() or np.any(coef[-1] <= 0):
        return
    if np.max(abs(P @ coef - M.T)) > 1.0e-9 * np.ptp(M):
        return
    values = coef[-1] ** (2.0 / degree)
    if abs(values[0] + values[1] - 2.0 * (values[2] + values[3])) > 2.0e-7 * max(
        values
    ):
        return
    # The third derivative of each axial restriction vanishes at its
    # symmetry center, independently of a quadratic background.
    s.exact_fourth = False
    t = np.linspace(-0.5, 0.5, degree + 1)
    P = np.polynomial.polynomial.polyvander(t, degree)
    Y = s.batch((0.5 + t[t != 0.0, None] * s.eye[:, None, :]).reshape(-1, s.n)).reshape(
        s.n, -1
    )
    Y = np.insert(Y, degree // 2, M[0, M.shape[1] // 2], axis=1)
    C = np.linalg.solve(P, (Y - Y[:, [degree // 2]]).T)
    if np.any(C[-1] <= 0):
        return
    if degree == 4:
        delta = -C[3] / (4 * C[4])
    else:
        delta = np.zeros(s.n)
        for _ in range(10):
            residual = C[3] + delta * (
                4 * C[4] + delta * (10 * C[5] + 20 * C[6] * delta)
            )
            slope = 4 * C[4] + delta * (20 * C[5] + 60 * C[6] * delta)
            if np.any(slope <= 0):
                return
            delta -= residual / slope
    if not np.isfinite(delta).all() or np.max(abs(delta)) > 0.505:
        return
    x = np.clip(0.5 + delta, 0.0, 1.0)
    x[x < 1.0e-7] = 0.0
    x[x > 1.0 - 1.0e-7] = 1.0
    value = s.test(x)
    if not value <= s.best:
        return
    h = 1.0e-6
    near = s.batch(x + np.vstack([s.eye, -s.eye]) * h)
    if (
        near.min() < value - 1.0e-12 * np.ptp(M)
        and s.remaining > s.n * (s.n + 3) // 2 + 16 * s.n
    ):
        s.attempt((s.n + 3) * s.n // 2 + 90 * s.n, constrained)
    return True


def wave(Y, t):
    # Third differences remove all terms of a quadratic restriction.
    # A sinusoidal remainder obeys a second-order linear recurrence.
    T = np.diff(Y, n=3, axis=1)
    mid = T[:, 1:-1]
    mix = (T[:, :-2] + T[:, 2:]) / 2
    scale = np.linalg.norm(mid, axis=1)
    if np.any(scale < 1.0e-7 * np.ptp(Y, axis=1)) or np.any(scale <= 0):
        raise UnreliableModel
    w = (mix * mid).sum(1) / scale**2
    if np.any(abs(w) > 0.988) or np.any(
        np.linalg.norm(mix - w[:, None] * mid, axis=1) > 2.0e-7 * scale
    ):
        raise UnreliableModel
    freq = np.arccos(w) / (t[1] - t[0])
    return freq


def periodic(s):
    """Remove verified one-dimensional oscillations before a bounded fit."""
    n = s.n
    if s.remaining < n * (n - 1) // 2 + 14 * n + 50:
        return
    t = np.linspace(-0.48, 0.48, 13)
    X = 0.5 + t[:, None] * s.eye[0]
    first = s.batch(X)
    wave(first[None, :], t)
    Y = np.vstack(
        [
            first,
            s.batch((0.5 + t[:, None] * s.eye[1:, None, :]).reshape(-1, n)).reshape(
                n - 1, -1
            ),
        ]
    )
    if not np.isfinite(Y).all():
        return
    freq = wave(Y, t)
    terms = np.column_stack([np.ones(len(t)), t, t * t])
    F = np.array(
        [
            np.linalg.lstsq(
                np.column_stack([terms, np.cos(w * t), np.sin(w * t)]), y, rcond=None
            )[0]
            for y, w in zip(Y, freq)
        ]
    )
    coef = F[:, 1:]
    H = np.diag(2 * coef[:, 1])
    i, j = np.triu_indices(n, 1)
    h = t[-2]
    pairs = s.batch(0.5 + h * (s.eye[i] + s.eye[j]))
    y0 = first[len(t) // 2]
    H[i, j] = H[j, i] = (pairs - Y[i, -2] - Y[j, -2] + y0) / h**2
    # Off-grid probes check for aliases and non-additive oscillations.
    D = np.random.default_rng(813).uniform(-0.44, 0.44, (6, n))
    val = s.batch(0.5 + D)
    pred = y0 + D @ coef[:, 0] + 0.5 * np.sum((D @ H) * D, axis=1)
    pred += (np.cos(D * freq) - 1) @ coef[:, 2] + np.sin(D * freq) @ coef[:, 3]
    if np.max(abs(pred - val)) > 1.0e-7 * np.ptp(val):
        return
    s.test(_bounded_minimum(H, coef[:, 0]))
    return True
