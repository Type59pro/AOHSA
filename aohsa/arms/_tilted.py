"""Resolve a strong fourth power above coupled valleys and harmonic ridges.

Estimate the normal by cubic contrasts. A generalized eigenproblem on
the tangent plane then separates constant curvature from waves and
a polynomial term. Infer sparse cubic couplings by simultaneous offsets.
All proposals are verified on the scalar objective.
"""

import numpy as np
import scipy.linalg as la

from .._local import curvature
from .._search import UnreliableModel
from ._congruence import Slice
from ._ridges import diffmat, valley


def plane(s, seed=361):
    n = s.n
    base = np.full(n, 0.5)
    v = np.random.default_rng(seed).choice([-0.29, 0.29], (6, n))
    t = np.array([-1.0, -0.5, 0.5, 1.0])

    def values(x, v):
        return s.batch(
            (x[:, None, :] + t[None, :, None] * v[:, None, :]).reshape(-1, n)
        ).reshape(-1, 4)

    def cubic(z):
        return ((z[:, 3] - z[:, 0]) - 2 * (z[:, 2] - z[:, 1])) / 1.5

    z = values(base[None, :], v) - s.test(base)
    quart = ((z[:, 0] + z[:, 3]) - 4 * (z[:, 1] + z[:, 2])) / 1.5
    k = quart.argmax()
    if quart[k] <= 0:
        raise UnreliableModel
    u = v[k][None, :]
    a = cubic(z)[k]
    c = a / (4 * quart[k])
    g = (cubic(values(base + 0.19 * s.eye, u)) - a) / (0.19 * 4 * quart[k])
    fit = np.linalg.norm((v @ g) ** 4 - quart / quart[k])
    d = g / np.linalg.norm(g)
    x = base - c * np.sign(g) / np.sum(abs(g))
    if fit > 0.05 or max(abs(x - 0.5)) > 0.32:
        raise UnreliableModel
    P = np.linalg.qr(d[:, None], mode="complete")[0].T[1:]
    return d, x, P, fit


def pair(s, x, P, h=1.9e-5, seed=937):
    rng = np.random.default_rng(seed)
    z = np.full(len(P), 0.5)
    v = rng.uniform(-0.19, 0.19, len(P)) @ P
    v *= min(1.0, 0.85 * min(np.minimum(x, 1 - x) / np.maximum(abs(v), 1.0e-15)))
    H, g, _, _ = curvature(Slice(s, P.T, x), z, h)
    K = curvature(Slice(s, P.T, x + v), z, h)[0]
    return H, g, K


def directions(H, K):
    a, V = la.eig(K, H)
    good = np.linalg.norm(V.real, axis=0) >= np.linalg.norm(V.imag, axis=0)
    V = np.where(good, V.real, V.imag)
    V = V / np.linalg.norm(V, axis=0)
    return a, V.T


def tags(s, p, H, K, P, a, V, h=0.0181):
    B = V @ P
    t = h * np.arange(-3, 4)
    Y = s.batch((p + t[:, None, None] * B).reshape(-1, s.n)).reshape(len(t), -1)
    scores = np.linalg.norm(np.diff(Y, n=5, axis=0), axis=0)
    use = np.where(scores > max(scores) * 0.018)[0]
    rest = np.where(scores <= max(scores) * 0.018)[0]
    if len(use) < 2 or len(rest) < 3:
        raise UnreliableModel
    j = np.argsort(abs(a[rest] - 1))
    w = abs(a[rest[j]] - 1)
    split = 1 + np.argmax(w[1:] / np.maximum(w[:-1], 1.0e-10))

    Q = np.linalg.qr(V[rest[j[:split]]].T)[0].T
    if split > len(rest) - 2:
        raise UnreliableModel
    # polynomial kernel projected away from all measured periodic modes
    R = V[use]
    T = np.vstack([R, Q]) @ H
    U = np.linalg.qr(T.T, mode="complete")[0].T[len(T) :]
    return Q, U, R, Y[:, use], t


def phases(s, p, R, Y, t, extra=4):
    h = t[1] - t[0]
    a = h * np.arange(4, 4 + extra)
    P = s.batch((p + np.r_[-a[::-1], a][:, None, None] * R).reshape(-1, s.n)).reshape(
        2 * extra, -1
    )
    Y = np.vstack([P[:extra], Y, P[extra:]])
    t = np.r_[-a[::-1], t, a]
    K = np.diff(Y, n=3, axis=0)
    L = K[1:-1]
    B = 0.5 * (K[:-2] + K[2:])
    cos = np.sum(L * B, axis=0) / np.sum(L * L, axis=0)
    freq = np.arccos(cos) / h
    T = freq[:, None] * t
    D = np.stack(
        [np.ones_like(T), 0 * T + t, 0 * T + t * t, np.cos(T), np.sin(T)], axis=-1
    )
    M = (np.linalg.pinv(D) @ (Y - Y.mean(axis=0)).T[:, :, None])[:, :, 0]
    _, g, c, u, v = M.T
    A = np.hypot(u, v)
    mid = -0.5 * g / c
    phi = np.arctan2(-v, -u)
    z = (phi + 2 * np.pi * np.rint((mid * freq - phi) / (2 * np.pi))) / freq
    return z, freq, A * freq**2 + 2 * c


def sparse(s, c, value, basis, codes=5, seed=733):
    n = len(c)
    pos, neg, far, rev = (
        s.batch(c + t * basis) - value for t in [1.0, -1.0, 2.0, -2.0]
    )
    even = (pos + neg) / 2
    odd = (pos - neg) / 2
    fourth = ((far + rev) / 2 - 4 * even) / 12
    diagonal = ((far - rev) / 2 - 2 * odd) / 6
    linear = odd - diagonal
    square = np.diag(even - fourth)
    cubic = np.diag(diagonal)
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.72, 0.72, (codes, n))
    B = c + X @ basis
    y = s.batch(B)
    F = s.batch((B[:, None, :] + np.vstack([basis, -basis])).reshape(-1, n)).reshape(
        codes, 2, n
    )
    M = (
        0.5 * (F[:, 0] + F[:, 1])
        - y[:, None]
        - even
        - 3.0 * X * diagonal
        - 6.0 * X**2 * fourth
    )
    # Estimate off-diagonal support using random simultaneous offsets.
    T = X / np.linalg.norm(X, axis=0)
    K = np.abs(M.T @ T)
    np.fill_diagonal(K, 0.0)
    use = K.argmax(axis=1)
    sel = np.zeros((n, n), dtype=bool)
    sel[np.arange(n), use] = True
    frac = K.max(axis=1) / np.maximum(np.linalg.norm(M, axis=0), 1.0e-25)
    extra = np.flatnonzero(
        (frac < 0.999955) & (np.linalg.norm(M, axis=0) > 0.00001 * max(abs(fourth)))
    )
    sel[extra] = True
    i, j = np.triu_indices(n, 1)
    pp = s.batch(c + basis[i] + basis[j]) - value - pos[i] - pos[j]
    square[i, j] = square[j, i] = pp / 2
    loc = np.where(sel[i, j] | sel[j, i])[0]
    i = i[loc]
    j = j[loc]
    pp = pp[loc]
    mp = s.batch(c - basis[i] + basis[j]) - value - neg[i] - pos[j]
    pm = s.batch(c + basis[i] - basis[j]) - value - pos[i] - neg[j]
    cubic[i, j] = (pp + mp) / 2
    cubic[j, i] = (pp + pm) / 2
    square[i, j] = square[j, i] = -(mp + pm) / 4
    return linear, square, cubic, fourth


def adjust(s, x, v, h=0.0000002):
    g, d = diffmat(s, x, v[None, :], h, True)
    return x - v * (g / d)[0]


def tune(s, x, p, v, M, V, W, r, freq, k, c, B, h1, co, steps=6):
    D = h1 * B.T @ W
    _, b, C, d = co
    T = np.linalg.solve(B, c / h1)

    def hessian(z):
        A = z[:, None] * C
        return 2 * (b + A + A.T + np.diag(C @ z + 6 * d * z * z))

    for j in range(steps):
        x = adjust(s, x, v)
        g = diffmat(s, x, np.vstack([D, r, V]), 0.000002)
        u, w, y = np.split(g, [len(D), len(D) + len(r)])
        dt = -np.linalg.solve(hessian(T), u)
        x = x + dt @ D - (w / k) @ r - np.linalg.solve(M, y) @ V
        T = T + dt
        if j == 0:
            B = np.vstack(
                [
                    np.zeros(s.n),
                    r * (2 * np.pi / freq)[:, None],
                    -r * (2 * np.pi / freq)[:, None],
                ]
            )
            L = s.batch(x + B)
            c = L[1:].reshape(2, -1)
            e = c.min(axis=0) < L[0]
            x = x + ((1 - 2 * c.argmin(axis=0)) * e * (2 * np.pi / freq)) @ r
        s.test(x)


def untangle(s, p, P, a, D, H, K, bound=2.1e-05):
    # A repeated ratio can mix two otherwise separate axes. Probe just
    # the ambiguous pair at a fresh anchor before classifying the modes.
    i, j = np.triu_indices(len(a), 1)
    gap = abs(a[i] - a[j]) / (1.0 + abs(a[i]) + abs(a[j]))
    good = (abs(a[i] - 1) > 0.0004) & (abs(a[j] - 1) > 0.0004) & (gap < bound)
    rng = np.random.default_rng(8913)
    chosen = set()
    for r in np.argsort(np.where(good, gap, np.inf))[:6]:
        if not good[r]:
            break
        if i[r] in chosen or j[r] in chosen:
            continue
        u = [i[r], j[r]]
        A = la.orth(D[u].T).T
        if len(A) < 2:
            continue
        q = rng.uniform(-0.13, 0.13, len(P)) @ P
        q *= min(1.0, 0.8 * min(np.minimum(p, 1 - p) / np.maximum(abs(q), 1.0e-13)))
        M = curvature(Slice(s, (A @ P).T, p + q), np.full(2, 0.5), 0.000128)[0]
        X = A @ H @ A.T
        Y = A @ K @ A.T
        L = X if min(la.svdvals(X)) > min(la.svdvals(Y)) else Y
        b, Z = directions(L, M)
        if max(abs(b.imag)) > 1.0e-7 or np.linalg.cond(Z) > 5.0:
            continue
        T = Z @ A
        if np.trace(abs(T @ D[u].T)) < np.trace(abs(T[::-1] @ D[u].T)):
            T = T[::-1]
        D[u] = T
        chosen.update(u)


def propose(s, retry=False):
    if not (8 <= s.n <= 110 and s.remaining > 2.53 * s.n**2 + 14 * s.n):
        return
    v, p, P, fit = plane(s)
    if fit < 5.0e-12 and getattr(s, "chord_residual", 0.0) < 1.0e-10:
        from ._section import cross

        if s.attempt(min(s.remaining, 1.25 * s.n**2 + 500), cross):
            s.initial_section = True
            return True
    H, g, K = pair(
        s, p, P, 0.000105 if s.n >= 72 else 4.9e-5, seed=839 if retry else 937
    )
    a, D = directions(H, K)
    if s.n >= 70:
        untangle(s, p, P, a, D, H, K)
    Q, L, T, Y, t = tags(s, p, H, K, P, a, D)
    V = Q @ P
    W = L @ P
    r = T @ P
    z, freq, k = phases(s, p, r, Y, t)
    if not np.all(np.isfinite(z)) or min(freq) < 6.0:
        raise UnreliableModel
    c, B, h1, co = valley(s, W, p, details=True)
    M = Q @ H @ Q.T
    base = p - np.linalg.solve(M, Q @ g) @ V + c @ W
    if max(abs(base - 0.5)) < 0.476:
        # A small error in the nonperiodic slopes can introduce whole-period
        # errors. Re-estimate them on a common, lower energy background.
        periods = (2 * np.pi / freq)[:, None] * r
        slope, d = diffmat(s, base, periods, 1.0, True)
        mid = -slope / d * 2 * np.pi / freq
        available = np.max(abs(base - 0.5) + abs(periods), axis=1) < 0.499
        z = z + np.where(
            available, np.rint((mid - z) * freq / (2 * np.pi)) * 2 * np.pi / freq, 0.0
        )
    x = p - np.linalg.solve(M, Q @ g) @ V + z @ r + c @ W
    if max(abs(x - 0.5)) > 0.497:
        if not retry and s.n <= 30 and s.remaining > 5 * s.n**2 + 120 * s.n:
            # A nearly repeated eigenvalue can merge part of the valley
            # with a quadratic mode. Recompute from an independent slice.
            return propose(s, True)
        raise UnreliableModel
    s.test(x)
    tune(s, x, p, v, M, V, W, r, freq, k, c, B, h1, co)
    if s.remaining > 1.5 * s.n**2 + 22 * s.n:
        from .._local import bfgs

        s.attempt(2 * s.n**2 + 60 * s.n, bfgs, delta=3.0e-10)
    return True
