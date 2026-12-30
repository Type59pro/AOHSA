"""Locate repeated troughs on a slanted, anisotropic quadratic.

Remove most of the quadratic trend before estimating the low-dimensional
space in which the gradient varies nonlinearly. Recompare close minima
from a shared stationary point to reduce interference across directions.
"""

import numpy as np

from .._local import curvature
from .._search import UnreliableModel
from .._structure import joint
from ._congruence import Slice


def centers(s, h, count=2, seed=835, check=12):
    rng = np.random.default_rng(seed)
    n = s.n
    X = []
    for j in range(check):
        x = 0.5 + rng.uniform(-0.115, 0.115, n)
        v = rng.choice([-1.0, 1.0], (3, n)) * 0.8
        t = np.arange(-2, 3) * h
        y = s.batch((x + t[:, None, None] * v).reshape(-1, n)).reshape(5, -1)
        score = np.max(abs(np.diff(y, n=3, axis=0)))
        X.append((score, x))
    order = sorted(X, key=lambda p: p[0])
    return np.array([x for v, x in order[:count]])


def corner(s, x, h=0.00014):
    n = s.n
    y = s.test(x)
    p, m = s.batch(x + h * np.vstack([s.eye, -s.eye])).reshape(2, -1)
    S = h * s.eye
    i, j = np.triu_indices(n, 1)
    H = np.diag(p + m - 2 * y)
    H[j, i] = H[i, j] = (s.batch(x + S[i] + S[j]) - p[i]) - (p[j] - y)
    return H / h**2, (p - m) / (2 * h), y


def precondition(s, h=0.00023, seed=382, check=12):
    x = centers(s, h, 1, seed, check)[0]
    H, g, _y = corner(s, x, h)
    a, U = np.linalg.eigh(H)
    top = a.max()
    I = a > top * 3.1e-5
    Q = U[:, I].T
    p = x - ((Q @ g) / a[I]) @ Q
    p = 0.5 + ((p - 0.5) @ Q.T) @ Q
    for j in range(50):
        if max(abs(p - 0.5)) < 0.365:
            break
        m = np.clip(p, 0.19, 0.81)
        p = m + ((p - m) @ Q.T) @ Q
    f = s.test(p)
    return p, Q, U[:, ~I].T, f


def residuals(s, p, U, H, g, count, seed=761, h=2.0e-8):
    n = s.n
    rng = np.random.default_rng(seed)
    T = rng.normal(size=(count, len(U))) @ U
    T *= np.minimum(
        0.083,
        0.94 / np.maximum(0.01, np.max(np.where(T > 0, T / (1.0 - p), -T / p), axis=1)),
    )[:, None]
    C = np.vstack([np.zeros(n), np.eye(n)])
    F = s.batch((p + T[:, None, :] + h * C[None, :, :]).reshape(-1, n)).reshape(
        len(T), n + 1
    )
    A = (F[:, 1:] - F[:, 0, None]) / h - 0.5 * h * np.diag(H)
    R = A - (g + T @ H)
    _, v, B = np.linalg.svd(R, full_matrices=True)
    ratio = v[:-1] / np.maximum(v[1:], v[0] * 1.0e-12)
    k = 1 + np.argmax(ratio[1:]) + 1
    return B[:k], B[k:], v


# Discard offsets close to a discontinuity before spending a full
# subspace Hessian. Use fourth differences to reject crossings.
def sound(s, x, Z, rng, h=0.00018):
    T = rng.choice([-1.0, 1.0], size=(3, len(Z))) @ Z
    t = np.arange(-2, 3) * h
    Y = s.batch((x + t[:, None, None] * T).reshape(-1, s.n)).reshape(5, -1)
    C = np.linalg.norm(np.diff(Y, n=4, axis=0))
    return C / np.maximum(np.linalg.norm(np.diff(Y, n=2, axis=0)), 1.0e-22)


def separate(s, p, H, g, P, V, h=0.000036, seed=731, count=2):
    A = V @ H @ V.T
    C = V @ H @ P.T
    Z = P - np.linalg.solve(A, C).T @ V
    x = p - (np.linalg.solve(A, V @ g) @ V)
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(738)
    L = [Z @ H @ Z.T]
    n = len(P)
    for i in range(count + 6):
        d = rng.normal(size=n) @ Z
        d *= min(0.048, 0.8 / max(np.where(d > 0, d / (1.0 - p), -d / p)))
        if i < 6 and sound(s, p + d, Z, rng2) > 0.008:
            continue
        f = Slice(s, Z.T, p + d)
        K = curvature(f, np.full(n, 0.5), h)[0]
        L.append(K)
        if len(L) > count:
            break
    W = joint(L, tolerance=0.1) @ Z
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    return x, W, V, A


def profile(s, y, w, num=113, top=0.616):
    lo = min(
        top, 0.999 * min(np.where(w > 0, y, 1.0 - y) / np.maximum(abs(w), 1.0e-16))
    )
    hi = min(
        top, 0.999 * min(np.where(w > 0, 1.0 - y, y) / np.maximum(abs(w), 1.0e-16))
    )
    t = np.linspace(-lo, hi, num)
    r = t[1] - t[0]

    def value(t):
        return s.batch(y + t.reshape(-1, 1) * w).reshape(t.shape)

    a = value(t)
    ids = np.flatnonzero((a < np.roll(a, 1)) & (a < np.roll(a, -1)))[0:]
    ids = ids[(ids > 0) & (ids < num - 1)]
    if not len(ids):
        raise UnreliableModel
    ids = ids[np.argsort(a[ids])[:8]]
    b = t[ids]
    Y = np.stack([a[ids - 1], a[ids], a[ids + 1]], axis=1)
    for i in range(3):
        if i:
            r *= 0.24
            Y = value(b[:, None] + r * np.array([-1.0, 0.0, 1.0]))
        u, m, v = Y.T
        b = b + 0.5 * r * np.clip(
            (u - v) / np.maximum(1.0e-18, u + v - 2 * m), -1.0, 1.0
        )
    v = value(b)
    return b, v


def correct(s, x, V, A, W, h0=3.0e-6, rounds=3):
    for it in range(rounds):
        h = h0 * (0.35**it)
        B = np.vstack([V, W])
        up, dn = s.batch(x + h * np.vstack([B, -B])).reshape(2, -1)
        f = s.test(x)
        g = (up - dn) / (2 * h)
        k = (up[-len(W) :] + dn[-len(W) :] - 2 * f) / h**2
        delta = np.linalg.solve(A, g[: len(V)]) @ V
        delta += (
            np.clip(g[len(V) :] / np.maximum(k, 1.0e-3 * np.max(k)), -0.006, 0.006) @ W
        )
        x = x - delta
    s.test(x)
    return x


def combine(s, y, W, V, A, Z):
    t = np.array([b[v.argmin()] for b, v in Z])
    x = y + t @ W
    x = correct(s, x, V, A, W)
    base = s.test(x)
    updated = t.copy()
    for j, ((b, v), w) in enumerate(zip(Z, W)):
        use = (v < min(v) + 10.0) & (abs(b - t[j]) > 0.003)
        if not np.any(use):
            continue
        b = b[use]
        L = x + (b - t[j])[:, None] * w
        z = s.batch(L)
        k = np.argmin(z)
        if z[k] < base:
            updated[j] = b[k]
    x = x + (updated - t) @ W
    x = correct(s, x, V, A, W)
    return x


def pad(s, y, W, cap=0.42):
    if max(abs(y - 0.5)) <= cap:
        return y
    B = np.linalg.qr(W.T)[0]
    for i in range(50):
        y = y + ((np.clip(y, 0.20, 0.80) - y) @ B) @ B.T
        if max(abs(y - 0.5)) < 0.347:
            break
    if max(abs(y - 0.5)) > 0.49:
        raise UnreliableModel
    return y


def broad(s):
    rng = np.random.default_rng(2265)
    n = s.n
    t = np.linspace(-0.43, 0.43, 11)
    D = rng.uniform(-1.0, 1.0, (8, n))
    Y = (
        s.batch(0.5 + (t[None, :, None] * D[:, None, :]).reshape(-1, n))
        .reshape(len(D), -1)
        .T
    )
    P = np.polynomial.polynomial.polyvander(t, 4)
    coef = np.linalg.lstsq(P, Y, rcond=None)[0]
    q = np.linalg.norm(Y - P @ coef, axis=0)
    return np.median(q / np.maximum(abs(coef[-1]), 1.0e-18)) > 0.006


def hunt(s):
    n = s.n
    if n < 6 or n > 110 or s.remaining < 2.55 * n**2 + 10 * n or not broad(s):
        return
    from ._carrier_planes import fast, resolve

    if fast(s):
        return resolve(s)
    p, Q, U, _ = precondition(s)
    if len(Q) < 0.38 * n or len(U) < 2 or max(abs(p - 0.5)) > 0.48:
        return
    # A discontinuity at the reference point corrupts every residual.
    # Check a small stencil before buying the full Hessian.
    rng = np.random.default_rng(1687)
    if sound(s, p, s.eye, rng) > 0.00009:
        rng2 = np.random.default_rng(988)
        for _ in range(6):
            v = p + rng2.uniform(-0.004, 0.004, len(U)) @ U
            if max(abs(v - 0.5)) < 0.48 and sound(s, v, s.eye, rng) < 0.00009:
                p = v
                break
    H, g, _, _ = curvature(s, p, 0.000076)
    P, V, _v = residuals(s, p, U, H, g, min(int(0.35 * n) + 4, n))
    if len(P) > len(U) or len(V) < 2:
        return
    y, W, V, A = separate(s, p, H, g, P, V)
    y = pad(s, y, W)
    Z = [profile(s, y, w, num=113, top=0.731) for w in W]
    combine(s, y, W, V, A, Z)
    return True
