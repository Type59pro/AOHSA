"""Learn a non-orthogonal frame of periodic and radial valleys.

Use differences of slopes along a line to track the rough directions,
and fit the smoother subspace with a generalized eigenproblem at
multiple anchors. Mixed secants correct small leaks between modes
before the one-dimensional and radial searches.
"""

import numpy as np
import scipy.linalg as la

from .._local import curvature
from .._search import UnreliableModel
from . import _carrier_planes as cp
from . import _ridges as ri
from . import _rippling as rp
from . import _tangents as tg
from ._congruence import Slice
from ._oblique import feasible


def feature(s, cut=0.001):
    n = s.n
    r = np.cos(np.pi / 16 * np.arange(17))
    v = np.random.default_rng(911).choice([-1.0, 1.0], (4, n))
    y = s.batch((0.5 + 0.48 * r[:, None, None] * v).reshape(-1, n)).reshape(17, -1)
    C = np.polynomial.chebyshev.chebfit(r, y, 16)
    a = C[:, np.argmax(C[8])]
    noise = max(np.max(abs(a[9:])), 1.0e-14 * np.ptp(y))
    if a[8] < max(20000 * noise, cut * np.max(abs(a[1:]))):
        return False
    x = 0.5 + np.random.default_rng(921).uniform(-0.016, 0.016, n)
    g = abs(s.batch(x + 0.00013 * s.eye) - s.test(x))
    return np.count_nonzero(g <= 0.0001 * max(g)) <= s.n // 36


def pencil(M):
    a, V = la.eig(M[0], M[1])
    D = V.real.T.copy()
    D[a.imag < 0] = V.imag.T[a.imag < 0]
    return D / la.norm(D, axis=1)[:, None]


def accuracy(
    s,
    x,
    L,
    W,
    h=4.5e-13,
    stride=7.0e-8,
    r=17,
    num=8,
    seed=184,
    thr=0.08,
    balanced=False,
):
    d = len(L)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d)
    X = x + (np.arange(r) - 0.5 * r)[:, None] * stride * (v @ L)
    y = s.batch(X)
    Q = np.linalg.qr(np.polynomial.chebyshev.chebvander(np.linspace(-1.0, 1.0, r), 2))[
        0
    ]
    P = np.eye(r) - Q @ Q.T

    def g(U, H):
        Y = s.batch(
            (X[:, None, :] + U * np.asarray(H).reshape(-1, 1)).reshape(-1, s.n)
        ).reshape(r, -1)
        return P @ ((Y - y[:, None]) / H)

    F = g(L, h)
    _z, a, V = la.svd(F, full_matrices=False)
    m = int(np.count_nonzero(a > thr * a[0]))
    if balanced and 2 * m > r - 3:
        m = min((r - 3) // 2, m)
    if not 1 <= m <= min(r - 4, d - 6):
        raise UnreliableModel
    K = V[:m]
    A = F @ K.T
    for j in range(num):
        R = la.null_space(K).T
        if j == 0:
            H = np.full(d - m, 1.5e-11)
        if j == 1:
            K = la.orth(K.T).T
            R = la.null_space(K).T
            J = K @ L
            a1 = g(J, 2.0e-13)
            a2 = g(J, -2.0e-13)
            A = 0.5 * (a1 + a2)
            err = la.norm(a1 - a2, axis=1)
            weight = np.clip(
                np.median(err) * 1.5 / np.maximum(err, 1.0e-16), 0.005, 1.0
            )
            A *= weight[:, None]
            H[:] = 9.0e-11
        B = g(R @ L, H)
        C = la.lstsq(A, B * weight[:, None] if j >= 1 else B)[0]
        K = K + C @ R
        K = K / la.norm(K, axis=1)[:, None]
        H = np.clip(3.0e-12 / np.maximum(la.norm(C, axis=0), 1.0e-12), H, H * 16)
    return la.orth(K.T).T @ L, la.null_space(K).T @ L


def measured(s, x, U, k=3, h=0.000024, seed=848, amp=0.097, rich=False):
    rng = np.random.default_rng(seed)
    m = len(U)
    hits = []
    costs = []
    for attempt in range(k + 12):
        t = rng.uniform(-amp, amp, m) @ U
        y = x + t
        V = rng.choice([-1.0, 1.0], (7, m)) @ U * 0.8
        u = s.test(y)
        a, b, c, d = (
            s.batch(y + h * np.vstack([V, -V, 2 * V, -2 * V])).reshape(4, -1) - u
        )
        err = la.norm(a + b - 0.25 * (c + d)) / la.norm(a + b)

        if err > 0.002:
            continue
        q = Slice(s, U.T, y)
        A = curvature(q, np.full(m, 0.5), h)[0]
        if rich:
            A = (4 * A - curvature(q, np.full(m, 0.5), h * 2)[0]) / 3
        hits.append(A)
        costs.append(y)
        if len(hits) == k:
            break
    if len(hits) != k:
        raise UnreliableModel
    return np.stack(hits), costs


def align(M, U, cut=0.00004):
    m = len(U)
    _a, b, V = la.svd(M.reshape(-1, m), full_matrices=False)
    N = V[b > cut * b[0]]
    I = V[len(N) :] @ U
    B = N @ U
    H = N @ M @ N.T
    if len(B) < 5:
        raise UnreliableModel
    D = pencil(H)
    return D @ B, B, I, H, b


def whiten(H, Q, k, rnd=3):
    p, _d = Q.shape
    for _ in range(rnd):
        M = Q @ H @ Q.T
        n = la.norm(M, axis=(1, 2))
        M = M / n[:, None, None]
        e = np.arange(k)
        i, j = np.triu_indices(k, 1)
        D = np.zeros((p, p))
        a = M[:, i, i]
        b = M[:, j, j]
        val = M[:, i, j]
        G = np.stack([b, a], axis=-1).transpose(1, 0, 2)
        step = -(np.linalg.pinv(G) @ val.T[:, :, None])[:, :, 0]
        D[i, j] = step[:, 0]
        D[j, i] = step[:, 1]
        R = M[:, k:, k:]
        w = p - k
        I = np.eye(w)
        A = np.concatenate(
            [np.broadcast_to(R, (k, *R.shape)), M[:, e, e].T[:, :, None, None] * I],
            axis=-1,
        ).reshape(k, -1, 2 * w)
        y = M[:, :k, k:].transpose(1, 0, 2).reshape(k, -1)
        u = -(np.linalg.pinv(A) @ y[:, :, None])[:, :, 0]
        D[:k, k:] = u[:, :w]
        D[k:, :k] = u[:, w:].T
        Q = Q + D @ Q
        Q = Q / la.norm(Q, axis=1)[:, None]
        orthogonal = la.orth(Q[k:].T).T
        if len(orthogonal) != p - k:
            raise UnreliableModel
        Q[k:] = orthogonal
    return Q


def split(H, P, B, R, S):
    Z = np.setdiff1d(np.arange(len(P)), np.r_[R, S])
    Q = np.vstack([P[R], P[S], la.orth(P[Z].T).T])
    m = len(R) + len(S)
    if len(Q) != len(B) or min(len(R), len(S), len(Q) - m) < 2:
        raise UnreliableModel
    J = whiten(H, Q @ B.T, m, 4) @ B
    return np.split(J, [len(R), m])


def link(B, K, M, Y):
    P = la.lstsq(M.reshape(-1, len(B)), Y.reshape(-1, len(K)))[0]
    return la.orth((K - P.T @ B).T).T


def express(s, y, S, R, X, K, scale=1.0):
    a, b, c, d = map(len, (S, R, X, K))
    k = a + b
    n = k + c
    T = np.vstack([S, R, X, K])
    t = np.repeat([0.0055, 0.011, 0.00068, 0.016], [a, b, c, d]) * scale
    v = s.test(y)
    D = t[:, None] * T
    V = s.batch(y + D) - v
    r, j = np.triu_indices(k, 1)
    g, yx = np.indices((k, c)).reshape(2, -1)
    u, w = np.indices((n, d)).reshape(2, -1)
    i = np.r_[r, g, u]
    j = np.r_[j, k + yx, n + w]
    C = np.zeros((n, n + d))
    C[i, j] = ((s.batch(y + D[i] + D[j]) - v) - V[i] - V[j]) / (t[i] * t[j])
    B = 1.0e-6 * T[:k]
    G = (s.batch(y + B) - s.batch(y - B)) / 2.0e-6
    C[np.arange(k), np.arange(k)] = (
        (s.batch(y + D[:k] + B) - s.batch(y + D[:k] - B)) / 2.0e-6 - G
    ) / t[:k]
    Z = y + np.vstack([np.zeros(s.n), D[k:n]])
    A = 5.0e-7 * np.vstack([X, -X])
    F = s.batch((Z[:, None, :] + A).reshape(-1, s.n)).reshape(c + 1, 2, c)
    P = (F[:, 0] - F[:, 1]) / 1.0e-6
    C[k:n, k:n] = (P[1:] - P[:1]) / t[k:n, None]
    return C


def repair(s, x, S, R, X, K, k=3, seed=811, scale=1.0):
    n = len(S) + len(R)
    m = len(X)
    j = n + m
    rng = np.random.default_rng(seed)
    Z = x + rng.uniform(-0.032, 0.032, (k, s.n))
    H = np.stack([express(s, z, S, R, X, K, scale=scale) for z in Z])
    V = np.zeros((j + len(K), j))
    a, b = np.triu_indices(n, 1)
    r = np.arange(n)
    G = np.stack([H[:, a, a], H[:, b, b]], axis=-1)
    d = (np.linalg.pinv(G.transpose(1, 0, 2)) @ H[:, a, b].T[:, :, None])[:, :, 0]
    V[b, a] = d[:, 0]
    V[a, b] = d[:, 1]
    D = H[:, n:j, n:j]
    P = H[:, r, r].T[:, :, None, None] * np.eye(m)
    M = np.concatenate([P, np.broadcast_to(D, (n, k, m, m))], axis=-1).reshape(
        n, -1, 2 * m
    )
    y = H[:, :n, n:j].transpose(1, 0, 2).reshape(n, -1)
    G = (np.linalg.pinv(M) @ y[:, :, None])[:, :, 0]
    V[n:j, :n] = G[:, :m].T
    V[:n, n:j] = G[:, m:]
    V[j:, :n] = (
        np.sum(H[:, r, r, None] * H[:, :n, j:], axis=0)
        / np.sum(H[:, r, r] ** 2, axis=0)[:, None]
    ).T
    V[j:, n:j] = la.lstsq(D.reshape(-1, m), H[:, n:j, j:].reshape(-1, len(K)))[0].T
    T = np.vstack([S, R, X, K])
    Q = T - V @ T[:j]
    Q = Q / la.norm(Q, axis=1)[:, None]
    return np.split(Q, [len(S), n, j])


def interpolate(s, p, S, R, delta=0.000017):
    Q = np.vstack([S, R])
    y = s.test(p)
    a, b = s.batch(p + np.vstack([Q, -Q]) * delta).reshape(2, -1) - y
    x = -0.5 * delta * (a - b) / np.maximum(1.0e-14, a + b)
    return p + np.clip(x, -delta * 4, delta * 4) @ Q


def hessian_axes(C, X):
    a, U = la.eigh(C)
    if min(a) <= 0:
        raise UnreliableModel
    return np.sqrt(np.median(a) / a)[:, None] * (U.T @ X)


def point(s, p, Z, h=1.0e-6, rounds=6):
    for k in range(rounds):
        r = s.test(p)
        D = s.batch(p + h * np.vstack([Z, -Z])).reshape(2, -1) - r
        a, b = D
        step = 0.5 * h * (b - a) / np.maximum(a + b, 1.0e-18)
        n = la.norm(step)
        if n > 1.6 * h:
            step *= h / n
        p = p + step @ Z
        h = h * (0.13 if n < 0.22 * h else 0.91)
        if h < 1.0e-13:
            break
    return p


def fast(s, x, D, A, num=109):
    t = np.linspace(-0.06, 0.06, 17)
    Y = s.batch((x + t[:, None, None] * D).reshape(-1, s.n)).reshape(len(t), -1)
    v = np.array([ri.shiftwave(Y[:, i : i + 1], t)[0][0] for i in range(len(D))])
    w = rp.wells(s, x, A, count=num)
    return v, w


def solve(s, x, A, D, F, T, num=109):
    r, h = fast(s, x, D, A, num)
    y = x + r @ D + h @ A
    z = feasible(y, np.vstack([F, T]), 0.224)
    p = z + cp.trace(s, z, F, cap=3) @ F
    p = feasible(p, T, 0.126)
    if not hasattr(s, "echo_metric") or s.echo_metric.shape != (len(F), len(F)):
        raise UnreliableModel
    H = hessian_axes(s.echo_metric, F)
    p = point(s, p, H, 0.00027, 13)
    p = interpolate(s, p, A, D)
    b, _status = rp.jump(s, T, p, 8)
    b = interpolate(s, b, A, D, 4.0e-7)
    b = point(s, b, H, 5.0e-8, 8)
    s.test(b)
    return True


def explore(s):
    if not feature(s):
        return False
    W, x = rp.chain(s)
    L = la.null_space(W).T
    x = feasible(x, L, 0.203)
    K, U = accuracy(s, x, L, W, h=4.0e-13, r=16, num=7)
    M, sites = measured(s, x, U, h=0.000022)
    P, B, I, H, _b = align(M, U)
    if len(I):
        raise UnreliableModel
    t = np.arange(-6.0, 7.0) * 0.0093
    Y = s.batch((x + t[:, None, None] * P).reshape(-1, s.n)).reshape(len(t), -1)
    A = np.max(abs(Y - Y[6]), axis=0)
    q = A / max(A)
    i = np.where(q > 0.09)[0]
    # Verify the sinusoidal recurrence before treating an intermediate
    # response as an isolated wave. A leaked stiff mode can be just as large.
    w = np.diff(Y, 3, axis=0)
    mid = w[1:-1]
    interp = 0.5 * (w[:-2] + w[2:])
    c = np.sum(mid * interp, axis=0) / np.maximum(1.0e-150, np.sum(mid * mid, axis=0))
    err = la.norm(interp - mid * c, axis=0) / np.maximum(1.0e-100, la.norm(mid, axis=0))
    j = np.where((q > 0.009) & (q <= 0.09) & (err < 0.02))[0]
    A, D, F = split(H, P, B, i, j)
    Y = np.array([tg.cross(s, y, B, K, 0.000022) for y in sites])
    T = link(B, K, H, Y)
    A, D, F, T = repair(s, x, A, D, F, T)
    return solve(s, x, A, D, F, T, num=129)
