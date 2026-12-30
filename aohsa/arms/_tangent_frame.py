"""Accelerated deflation for nearly orthogonal rough valleys.

Reuse the derivative at the common center to remove the quadratic
background. Fit the rough directions inside the smooth valley, using
two independent displacements to avoid weak response along any one line.
"""

import numpy as np
import scipy.linalg as la
from .._search import UnreliableModel
from ._congruence import Slice
from . import _rippling as rp, _tangents as tg, _slanted_modes as sl, _symmetry as sy


def rays4(s, n, trials=3, seed=132, h=0.00007, sc=0.47, wide=1.2):
    rng = np.random.default_rng(seed)
    d = s.n
    T = []
    peaks = []
    a = s.test(np.full(d, 0.5))
    g0 = s.batch(0.5 + h * s.eye) - a
    retries = 2
    for j in range(n + retries):
        A = np.array(T).reshape(-1, d)
        P = np.linalg.qr(A.T)[0].T
        v = rng.normal(size=d)
        for i in range(trials):
            v = rp.unit(v - (P @ v) @ P)
            w = np.clip(v * np.sqrt(d) * (3.0 if i else wide), -1.0, 1.0)
            w -= P.T @ (P @ w)
            w = np.clip(w, -1.0, 1.0) * sc
            X = 0.5 + np.array([1.0, -1.0])[:, None] * w
            y = s.batch(X)
            u = w if y[0] > y[1] else -w
            x = 0.5 + np.array([1.0, 0.5])[:, None] * u
            a = np.r_[max(y), s.test(x[1])]
            M = (
                s.batch((x[:, None, :] + h * s.eye).reshape(-1, d)).reshape(2, -1)
                - a[:, None]
            )
            z = M[0] - 2 * M[1] + g0
            v = rp.unit(z)
        T.append(v)
        peaks.append(la.norm(z - P.T @ (P @ z)))
        if len(peaks) > 1 and peaks[-1] < 0.0004 * np.median(peaks[:-1]):
            # Deflation may send the random start back into an existing
            # axis. Confirm loss of signal before declaring completion.
            if retries and len(A) > 2:
                retries -= 1
                T.pop()
                peaks.pop()
                continue
            return A
    raise UnreliableModel


def estimate(
    s,
    x,
    r=20,
    seed=184,
    h=1.4e-12,
    stride=1.7e-9,
    tol=1.0e-11,
    steps=None,
    threshold=0.042,
):
    d = s.n
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(2, d))
    j0 = rng.normal(size=(r, 2))
    X = x + j0 @ v * stride
    y = s.batch(X)
    Q = np.linalg.qr(np.column_stack([np.ones(r), j0]))[0]
    P = np.eye(r) - Q @ Q.T

    def g(U, H):
        Y = s.batch(
            (X[:, None, :] + U * np.asarray(H).reshape(-1, 1)).reshape(-1, d)
        ).reshape(r, -1)
        return P @ ((Y - y[:, None]) / H)

    F = g(s.eye, h)
    z, a, V = la.svd(F, full_matrices=False)
    m = int(np.count_nonzero(a > threshold * a[0]))
    if not 1 <= m <= min(r - 5, d - 5):
        raise UnreliableModel
    K = V[:m]
    A = F @ K.T
    for j in range(6 if steps is None else len(steps)):
        R = la.null_space(K).T
        if steps is not None:
            H = np.full(d - m, steps[j])
        elif j == 0:
            H = np.full(d - m, 9.0e-11)
        B = g(R, H)
        C = la.lstsq(A, B)[0]
        step = C @ R
        K = K + step
        K = K / la.norm(K, axis=1)[:, None]
        if la.norm(C) < tol:
            break
        H = np.clip(
            2.7e-12 / np.maximum(la.norm(C, axis=0), 1.0e-12),
            H,
            np.minimum(H * 24, 3.0e-4),
        )
    return K


def estimate5(s, z, E, count=12, k=12, seed=109):
    H = tg.samples(s, z, E, count=count, seed=seed, h=0.000051, width=0.29)
    V = sy._recover(H, 12, project=True)
    if V is None:
        raise UnreliableModel
    V = sy._refine(V, H)
    t = Slice(s, s.eye, z)
    est, D, Z = sl.locate(t, 0.83 * E.T, V, H, k)
    return 0.83 * est, V, Z


def rough5(s, z, K, h=1.47e-11, k=4):
    D = tg.rough(s, z, K, k, h)
    a, b, c = la.svd(D, full_matrices=False)
    return a @ c


def clean(s, x, C, H, B, R, D):
    a = tg.focus(s, x, H, r=0.087, k=151)
    F = np.vstack([H, R, B])
    for u, h in [(C, 0.0001), (F, 0.000051), (F, 2.1e-6), (C, 1.0e-6), (F, 4.0e-7)]:
        v = s.test(a)
        y, w = s.batch(a + h * np.vstack([u, -u])).reshape(2, -1) - v
        dr = -0.5 * h * (y - w) / np.maximum(y + w, 1.0e-18)
        a = a + np.clip(dr, -h * 8, h * 8) @ u
    return tg.local(s, a, D, [1.0e-11, 5.0e-13])


def fields(s, W, x):
    z, C, N, a = tg.anchor(s, W, x)
    q = Slice(s, N.T, z)
    K = estimate(q, np.full(q.n, 0.5))
    R = la.orth(K.T).T @ N
    U = la.null_space(K).T @ N
    y, w, Q, g = rp.measures(s, z, U, h=0.000062)
    F = rp.features(s, y, Q, w, g)
    mask = F[:, 5] < F[:, 2] - 6
    if np.sum(mask) != 1:
        raise UnreliableModel
    B = Q[mask][0]
    L = F[:, 2]
    center = np.max(L[~mask])
    E = Q[(~mask) & (L < center - 0.56)]
    H = Q[(~mask) & (L >= center - 0.56)]
    if len(E) < 5 or not len(H):
        raise UnreliableModel
    return z, C, R, E, B, H


def explore(s):
    if not tg.feature(s):
        return False
    T = rays4(s, s.n // 2, trials=4)
    W, t, k, j, _ = rp.order(s, T, 0.043)
    x = 0.5 + la.lstsq(W, k - t)[0]
    if np.max(abs(x - 0.5)) > 0.435:
        x = 0.5 + (x - 0.5) * 0.435 / np.max(abs(x - 0.5))
    z, C, K, E, B, R = fields(s, W, x)
    v, w = tg.ras(s, z, B, R)
    q = z + v * B + w @ R
    D = rough5(s, z, K)
    est, V, Z = estimate5(s, z, E)
    H = V @ E
    p = q + est @ H
    y = tg.choose(s, z, p, D, num=131)
    x = tg.local(s, y, D)
    clean(s, x, C, H, B, R, D)
    return True
