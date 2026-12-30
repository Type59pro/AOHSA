"""Find a tilted chain in the presence of non-smooth periodic components.

An ascent ray amplifies the highest homogeneous degree. Interpolate
directional gradients to identify the chain. Separately, regress slope
differences along a tangent space, enlarging the transverse step only
as the sensitivity there falls. This leaves the smoother terms accessible.
"""

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
from .._local import curvature, polish
from .._search import Search, UnreliableModel
from . import (
    _jumps as jp,
    _carrier_planes as cp,
    _congruence as cg,
    _fold as ff,
    _ridges as ri,
)
from ._oblique import feasible
from ._radial import sharpen


def unit(v):
    return v / np.linalg.norm(v)


def find(s, up, seed=132, trials=5, h=0.00005, sc=0.47, poly=False):
    rng = np.random.default_rng(seed)
    d = s.n
    T = []
    peaks = []
    for j in range(up):
        A = np.array(T).reshape(-1, d)
        P = np.linalg.qr(A.T)[0].T
        v = rng.normal(size=d)
        for i in range(trials):
            v = unit(v - (P @ v) @ P)
            if i:
                w = np.clip(v * np.sqrt(d) * 3.0, -1.0, 1.0)
                w -= P.T @ (P @ w)
                w = np.clip(w, -1.0, 1.0) * sc
            else:
                w = v * (sc / np.max(abs(v)))
            X = 0.5 + np.array([1.0, -1.0])[:, None] * w
            y = s.batch(X)
            u = w if y[0] > y[1] else -w
            if poly:
                x = 0.5 + np.array([1.0, 0.4, -0.2])[:, None] * u
                a = s.batch(x)
                M = (
                    s.batch((x[:, None, :] + h * s.eye).reshape(-1, d)).reshape(3, -1)
                    - a[:, None]
                )
                z = M[0] - 2 * M[1] + M[2]
            else:
                z = s.batch(0.5 + u + h * s.eye) - np.max(y)
            v = unit(z)
        T.append(v)
        peaks.append(la.norm(z - P.T @ (P @ z)))

        if len(peaks) >= (3 if poly else 2) and peaks[-1] < 0.0015 * np.median(
            peaks[:-1]
        ):
            return A
    raise UnreliableModel


def angles(T, top=0.447):
    n, d = T.shape
    B = np.linalg.pinv(T).T
    V = B * (0.6 * top / np.max(abs(B), axis=1))[:, None]
    H = np.sign(T) * top
    for _ in range(25):
        V += 0.17 * (H - V)
        A = V @ T.T
        V -= (A - np.diag(np.diag(A))) @ B
        V = np.clip(V, -top, top)
    return V


def order(s, T, h=0.04):
    r, d = T.shape
    V = angles(T)
    t = np.cos(np.arange(8) * np.pi / 7)
    X = 0.5 + t[None, :, None] * V[:, None, :]
    Y = s.batch(X.reshape(-1, d)).reshape(r, 8)
    F = s.batch((X[:, :, None, :] + h * np.eye(d)).reshape(-1, d)).reshape(r, 8, d)
    G = (F - Y[:, :, None]) / h
    H = np.linalg.inv(np.polynomial.polynomial.polyvander(t, 7))
    L, R = (H @ G)[:, [-1, -2]].transpose(1, 0, 2)
    W = L / (8 * (np.einsum("ij,ij->i", L, V) / 8) ** 0.875)[:, None]
    for _ in range(4):
        A = V @ W.T
        U = L / 8.0 - (A**7) @ W + np.diag(A)[:, None] ** 7 * W
        W = U / (np.einsum("ij,ij->i", U, V) ** 0.875)[:, None]
    A = V @ W.T
    B = (R - 28 * h * (A**6) @ (W * W)) @ np.linalg.pinv(W)
    eye = np.eye(r)
    M = np.einsum("pa,ib->piab", A**6, eye) + 6 * np.einsum(
        "pi,ia,pb->piab", A**5, eye, A
    )
    C = np.linalg.solve(M.reshape(r * r, -1), B.ravel()).reshape(r, r)
    t = np.diag(C) / 8.0
    np.fill_diagonal(C, 0.0)
    i, j = linear_sum_assignment(-abs(C))
    u = np.zeros(r)
    u[j] = -C[i, j] / 4
    sg = np.sign(u)
    return W * sg[:, None], t * sg, np.median(abs(u)), j, C


def chain(s, poly=False, radius=0.043):
    T = find(
        s,
        2 * s.n // 3,
        trials=5,
        h=0.00005,
        poly=poly,
        seed=57 if poly and s.n < 19 else 132,
    )
    W, t, k, j, C = order(s, T, radius)
    strengths = np.abs(C[np.arange(len(C)), j])
    if (
        len(W) == 2
        and s.n <= 14
        and np.ptp(strengths) > 0.02 * np.mean(strengths)
        and radius > 0.03
    ):
        W, t, k, j, C = order(s, T, 0.026)
    if (
        len(W) > 2
        and min(strengths) < 0.48 * np.median(strengths)
        and s.remaining > 285 * s.n
    ):
        # One missing link can leave the last two offsets undetermined.
        T = find(s, 2 * s.n // 3, trials=6, h=0.00005, poly=poly, seed=327)
        W, t, k, j, C = order(s, T, radius)
    x = 0.5 + la.lstsq(W, k - t)[0]
    if np.max(abs(x - 0.5)) > 0.435:
        x = 0.5 + (x - 0.5) * 0.435 / np.max(abs(x - 0.5))
    return W, x


def learn(s, x, r=16, seed=184, h=5.0e-13, stride=7.0e-8, tol=1.0e-9):
    d = s.n
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d)
    X = x + (np.arange(r) - 0.5 * r)[:, None] * stride * v
    y = s.batch(X)
    Q = np.linalg.qr(np.polynomial.chebyshev.chebvander(np.linspace(-1.0, 1.0, r), 2))[
        0
    ]
    P = np.eye(r) - Q @ Q.T

    def g(U, H):
        Y = s.batch(
            (X[:, None, :] + U * np.asarray(H).reshape(-1, 1)).reshape(-1, d)
        ).reshape(r, -1)
        return P @ ((Y - y[:, None]) / H)

    F = g(s.eye, h)
    z, a, V = la.svd(F, full_matrices=False)
    m = int(np.count_nonzero(a > 0.093 * a[0]))
    if m < 1 or m >= min(s.n - 3, r - 4):
        raise UnreliableModel
    K = V[:m]
    A = F @ K.T
    for j in range(8):
        R = la.null_space(K).T
        if j == 0:
            H = np.full(d - m, 1.5e-11)
        B = g(R, H)
        C = la.lstsq(A, B)[0]
        step = C @ R
        K = K + step
        K = K / np.linalg.norm(K, axis=1)[:, None]
        if la.norm(C) < tol:
            break
        H = np.clip(3.5e-12 / np.maximum(la.norm(C, axis=0), 1.0e-12), H, H * 13)
    return K


def parts(s, radius=0.043):
    W, x = chain(s, radius=radius)
    K = learn(s, x)
    K = la.orth(K.T).T
    U = la.null_space(np.vstack([W, K])).T
    return W, x, K, U


def measures(s, x, U, h, seed=473):
    rng = np.random.default_rng(seed)
    x = x + rng.uniform(-0.021, 0.021, len(U)) @ U
    f = cg.Slice(s, U.T, x)
    H, g, _, _ = curvature(f, np.full(f.n, 0.5), h)
    D, b, _, _ = curvature(f, np.full(f.n, 0.5), 2 * h)
    H = (4 * H - D) / 3
    w, V = la.eigh(H)
    Q = V.T @ U
    g = V.T @ ((4 * g - b) / 3)
    return x, w, Q, g


def features(s, x, Q, w, g):
    T = np.arange(-8.0, 9.0)
    Y = s.batch((x + Q[:, None, :] * T[:, None] * 0.0078).reshape(-1, s.n)).reshape(
        len(Q), -1
    )
    D = s.batch((x + Q[:, None, :] * T[:, None] * 0.00043).reshape(-1, s.n)).reshape(
        len(Q), -1
    )
    features = [abs(w), abs(g)]
    for F in [Y, D]:
        B = np.linalg.qr(np.polynomial.chebyshev.chebvander(T / 8, len(T) - 1))[0]
        C = (F - F[:, [8]]) @ B
        features.extend([la.norm(C[:, i:], axis=1) for i in [1, 2, 3, 5, 8, 12]])
    return np.log10(np.maximum(np.stack(features, axis=1), 1.0e-15))


def make(s, cor=True, radius=0.043):
    W, x, K, U = parts(s, radius)
    y, w, Q, g = measures(s, x, U, 0.00005)
    v = features(s, y, Q, w, g)
    L = v[:, 2]
    ix = v[:, 7] < L - 4.15
    if not np.any(ix):
        raise UnreliableModel
    L = L - min(L[ix])
    X = Q[L < -0.19]
    R = Q[(L >= -0.19) & (L < 0.51)]
    S = Q[L >= 0.51]
    if min(len(X), len(R), len(S)) < 1:
        raise UnreliableModel
    if cor:
        Z = np.vstack([X, R, S])
        q = cg.Slice(s, Z.T, y)
        I = np.eye(len(Z))
        a = len(X)
        C = [I[:a].T] + [z[:, None] for z in I[a:]]
        D = cg.correct(q, C, again=False, hs=0.085)
        if D is None and radius > 0.04 and s.remaining > 15500:
            # A failed separation can be caused by an accidental
            # degeneracy. Estimate the chain again on a narrower stencil.
            return make(s, cor=True, radius=0.029)
        if D is not None:
            M = np.column_stack(D).T @ Z
            i, j, k = len(X), len(R), len(S)
            X, R, S = M[:i], M[i : i + j], M[i + j :]
            # Enforce orthogonality
            a, _, b = la.svd(np.vstack([S, R, X]), full_matrices=False)
            M = a @ b
            S, R, X = M[:k], M[k : k + j], M[k + j :]
    return W, x, K, X, R, S


def wells(s, x, S, count=151, width=0.93):
    def side(T):
        lim = np.where(T > 0, 1.0 - x, x)
        return np.minimum(
            width, np.min((lim - 0.002) / np.maximum(1.0e-16, abs(T)), axis=1)
        )

    b = side(S)
    a = -side(-S)
    T = np.linspace(a, b, count).T
    Y = s.batch((x + T[:, :, None] * S[:, None, :]).reshape(-1, s.n)).reshape(
        len(S), -1
    )
    Z = []
    for u, t, y in zip(S, T, Y):
        seeds, h = ff.shortlist(t, y)
        if not len(seeds):
            raise UnreliableModel
        r = seeds[:6]
        y = s.batch(x + r[:, None] * u)
        for mag in [0.27, 0.041, 0.005, 0.0005]:
            q = h * mag
            p, m = s.batch(x + np.r_[r + q, r - q][:, None] * u).reshape(2, -1)
            z = r - 0.5 * q * np.clip(
                (p - m) / np.maximum(1.0e-15, p + m - 2 * y), -2.0, 2.0
            )
            w = s.batch(x + z[:, None] * u)
            r = np.where(w < y, z, r)
            y = np.minimum(w, y)
            j = np.argsort(y)[:3]
            r, y = r[j], y[j]
        Z.append(r[np.argmin(y)])
    return np.array(Z)


def anchor(s, W, x, K, X, R, S):
    z = wells(s, x, S)
    v = x - 0.5 + z @ S
    p = feasible(0.5 + v, np.vstack([X, R, K]), 0.159)
    if max(abs(p - 0.5)) > 0.448:
        p = 0.5 + v * min(1.0, 0.429 / max(abs(v)))
    T = np.linspace(-0.061, 0.061, 33)
    Y = s.batch((p + T[:, None, None] * R).reshape(-1, s.n)).reshape(len(T), len(R))
    r, h, w = ri.shiftwave(Y, T)
    return 0.5 + v + (r + R @ (p - 0.5 - v)) @ R


def jump(s, K, x, cycles=12):
    q = Search(
        lambda z: s.test(x + (z - 0.5) @ K),
        len(K),
        (np.zeros(len(K)), np.ones(len(K))),
        s.remaining,
        519,
    )
    q.test(np.full(q.n, 0.5))
    status = q.attempt(q.remaining, jp.jump, cycles)
    return x + (q.x - 0.5) @ K, status


def sharpened(s, y, X):
    q = Search(
        lambda z: s.test(y + (z - 0.5) @ X),
        len(X),
        (np.zeros(len(X)), np.ones(len(X))),
        s.remaining,
        945,
    )
    q.test(np.full(len(X), 0.5))
    q.attempt(1500, sharpen)
    return y + (q.x - 0.5) @ X


def prep(s, y, X, K):
    p = feasible(y, np.vstack([X, K]), 0.208)
    z = p + cp.trace(s, p, X, cap=5) @ X
    z = feasible(z, K, 0.125)
    return sharpened(s, z, X)


def fit(s, p, W, K, X, R, S):
    T = np.vstack([S, R])
    for h in [1.0e-6, 1.0e-7]:
        a = s.test(p)
        y, z = s.batch(p + np.vstack([T, -T]) * h).reshape(2, -1) - a
        step = -0.5 * h * (y - z) / np.maximum(y + z, 1.0e-13)
        p = p + np.clip(step, -h * 12, h * 12) @ T
    s.test(p)
    return p


def center(s, x, U, h=0.00072):
    n = len(U)
    D = np.r_[U, -U] * h
    V = np.vstack([np.zeros(s.n), 0.052 * D])
    P = x + V[:, None, :] + D
    M = x + V[:, None, :] + 0.5 * D
    Y = s.batch(np.vstack([P, M]).reshape(-1, s.n)).reshape(2, len(V), 2, n)
    Z = Y[0, :, 0] - Y[0, :, 1] - 2 * (Y[1, :, 0] - Y[1, :, 1])
    a, b = np.split(Z[1:], 2)
    move = np.linalg.solve((a - b).T, -Z[0]) * (0.104 * h)
    return x + np.clip(move, -h, h) @ U


def fine(s, x, X, K):
    q = Search(
        lambda z: s.test(x + (z - 0.5) @ np.vstack([X, K])),
        len(X) + len(K),
        (np.zeros(len(X) + len(K)), np.ones(len(X) + len(K))),
        s.remaining,
        952,
    )
    q.test(np.full(q.n, 0.5))
    q.attempt(q.remaining, polish, high=3.0e-9, low=1.5e-15, cycles=8)
    return x + (q.x - 0.5) @ np.vstack([X, K])


def final(s, p, W, X, K, R, S):
    U = W - (W @ K.T) @ K
    U = U / la.norm(U, axis=1)[:, None]
    offset = 0.00013 * X[0]
    p = p + offset
    for step in [0.00235, 0.00117, 0.00052]:
        p = center(s, p, U, h=step)
    p = fit(s, p - offset, W, K, X, R, S)
    if s.n >= 18 and s.remaining > 2200:
        p = fit(s, p, W, K, X, R, S)
    p = sharpened(s, p, X)
    return fine(s, p, X, K)


def screen(s):
    n = s.n
    r = np.cos(np.pi / 16 * np.arange(17))
    v = np.random.default_rng(911).choice([-1.0, 1.0], (5, n))
    y = s.batch((0.5 + 0.48 * r[:, None, None] * v).reshape(-1, n)).reshape(17, -1)
    C = np.polynomial.chebyshev.chebfit(r, y, 16)
    idx = np.argmax(C[8])
    a = C[:, idx]
    noise = max(np.max(abs(a[9:])), 1.0e-14 * np.ptp(y[:, idx]))
    if not (
        a[8] > max((10 if s.n < 15 else 105) * noise, 0.00031 * np.max(abs(a[1:])))
    ):
        return False
    u = v[idx] * np.sign(y[0, idx] - y[-1, idx])
    x = 0.5 + 0.42 * u
    D = abs(s.batch(x + 0.003 * s.eye) - s.test(x))
    if np.percentile(D, 40) < 0.014 * max(D):
        return False
    if a[8] > 4.0e5 * noise:
        return False
    return True


def level(s, p, X, K):
    # Cancel the leading even cusp with two symmetric curvature radii.
    U = la.null_space(np.vstack([K, X])).T
    m = len(U)
    if m < 1:
        return
    h = 1.4e-05
    y = s.test(p)
    a, b = s.batch(p + h * np.vstack([U, -U])).reshape(2, m) - y
    if la.norm(a - b) < 2.0e-4 * la.norm(a + b):
        return
    for i in range(16 if m < 10 else 10):
        if s.remaining < 2 * (m * m + m + 1) + 450:
            break
        q = cg.Slice(s, U.T, p)
        H, g, _, _ = curvature(q, np.full(m, 0.5), h)
        M, t, _, _ = curvature(q, np.full(m, 0.5), h * 2)
        C = 2 * M - H
        rhs = (4 * g - t) / 3
        e, V = la.eigh(C)
        u = (V.T @ rhs) / np.maximum(e, 1.0e-9 * max(abs(e)))
        delta = V @ u
        p = p - delta @ U / max(1.0, la.norm(delta) / 0.009)
        p = sharpened(s, p, X)
        p = fine(s, p, X, K)
        if la.norm(delta) < 1.0e-9:
            break
        h = max(2.5e-6, h * 0.54)


def explore(s):
    if not screen(s):
        return False
    W, x, K, X, R, S = make(s)
    y = anchor(s, W, x, K, X, R, S)
    z = prep(s, y, X, K)
    t = fit(s, z, W, K, X, R, S)
    w, status = jump(s, K, t, 12)
    r = final(s, w, W, X, K, R, S)
    if s.remaining > 1600:
        level(s, r, X, K)
    return True
