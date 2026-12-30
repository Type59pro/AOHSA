"""Conditional reflection for a coupled set of nearly separable directions.

First remove the high frequency subspace. A projected eigendecomposition
reveals the smoother modes. Interactions survive subtraction at translated
anchors, enabling the detection of otherwise hidden reflection axes.
"""

import numpy as np
import scipy.linalg as la
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from .._search import UnreliableModel
from . import _rippling as rp, _crossing as cr, _carrier_planes as cp, _ridges as ri
from ._oblique import feasible


def screen(s):
    rng = np.random.default_rng(921)
    x = 0.5 + rng.uniform(-0.016, 0.016, s.n)
    G = abs(s.batch(x + s.eye * 0.00013) - s.test(x))
    if (
        np.count_nonzero(G < (7.0e-6 if s.n < 15 else 0.00005) * max(G)) > s.n // 36
        or max(G) == 0
    ):
        return False
    t = np.arange(-5.0, 6.0)
    v = rng.normal(size=(5, s.n))
    A = s.batch((x + 5.0e-9 * t[:, None, None] * v).reshape(-1, s.n)).reshape(11, -1)
    # Extremely strong fine-scale oscillations are incompatible with
    # a low-rank rough component. Leave their budget to the periodic fit.
    contrast = np.median(la.norm(np.diff(A, 2, axis=0), axis=0)) / max(G)
    if s.n <= 16 and contrast > 0.002:
        s.high_chain = False
        return False
    return contrast > 1.0e-6 and (s.n < 70 or contrast < 0.0008)


def labels(s, K, Q, seed=845):
    rng = np.random.default_rng(seed)
    n = s.n
    x = 0.5 + rng.uniform(-0.027, 0.027, (4, n))
    p = rng.uniform(-0.12, 0.12, (4, len(K))) @ K
    T = np.vstack([np.zeros(n), 0.075 * Q])
    W = np.vstack([x, x + p])
    Y = s.batch((W[:, None, :] + T).reshape(-1, n)).reshape(8, -1)
    a, b = np.split(Y[:, 1:] - Y[:, [0]], 2)
    return la.norm(a - b, axis=0), la.norm(a, axis=0)


def shape(s, h=0.00005, seed=114, R=16):
    x = 0.5 + np.random.default_rng(seed).uniform(-0.027, 0.027, s.n)
    K = la.orth(rp.learn(s, x, r=R).T).T
    if len(K) > 3:
        raise UnreliableModel
    U = la.null_space(K).T
    y, w, Q, g = rp.measures(s, x, U, h)
    a, b = labels(s, K, Q)
    hi = a > 0.004 * max(a)
    if not (1 <= np.sum(hi) <= 3):
        raise UnreliableModel
    f = rp.features(s, y, Q, w, g)
    L = f[:, 2]
    inactive = (f[:, 4] < L - 3.5) & ~hi
    active = ~(inactive | hi)
    cusp = (f[:, 11] > L - 2.68) & active
    if np.any(cusp) and np.ptp(L[cusp]) > 1.0:
        # A phase change in a high-amplitude smooth wave can look
        # locally as sharp as an oscillatory carrier.
        cusp &= L < min(L[cusp]) + 1.0
    other = active & ~cusp
    if not np.any(other):
        raise UnreliableModel
    small = L < np.min(L[other]) + 0.5
    result = Q[hi], K, Q[cusp], Q[other & small], Q[other & ~small], Q[inactive]
    if min(map(len, result)) < 1:
        raise UnreliableModel
    return result


def tail(s, H, K, seed=374, h=2.5e-6):
    if len(H) == 1:
        return H[0], None
    d = s.n
    rng = np.random.default_rng(seed)
    n = len(H)
    A = rng.uniform(-0.24, 0.24, (7, n)) @ H
    B = rng.uniform(-0.21, 0.21, (8, len(K))) @ K
    P = 0.5 + A[:, None, :] + B
    Y = s.batch((P[:, :, None, :] + h * np.vstack([H, -H])).reshape(-1, d)).reshape(
        len(A), len(B), 2, n
    )
    X = (Y[:, :, 0] - Y[:, :, 1]) / (2 * h)
    X -= X.mean(axis=1, keepdims=True)
    U, S, V = np.linalg.svd(X, full_matrices=False)
    v = np.linalg.svd(V[:, :2].reshape(-1, n), full_matrices=False)
    return v[2][0] @ H, v[1]


def other(s, H, K, u, seed=843, h=2.0e-6):
    n = len(H)
    T = la.null_space((H @ u)[None, :]).T @ H
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.22, 0.22, (10, n - 1)) @ T
    B = rng.uniform(-0.14, 0.14, (2, len(K))) @ K
    z = np.linspace(-0.187, 0.187, 10)
    P = 0.5 + z[None, :, None, None] * u + A[:, None, None, :] + B
    q = s.batch(
        (P[:, :, :, None, :] + h * np.vstack([T, -T])).reshape(-1, s.n)
    ).reshape(len(A), len(z), 2, 2, len(T))
    G = ((q[:, :, 1, 0] - q[:, :, 0, 0]) - (q[:, :, 1, 1] - q[:, :, 0, 1])) / (2 * h)
    U, S, V = np.linalg.svd(G, full_matrices=False)
    d, a, b = la.svd(U.transpose(1, 0, 2).reshape(len(z), -1), full_matrices=False)
    base = d[:, 0]
    W = G - (G.transpose(0, 2, 1) @ base)[:, None, :] * base[:, None]
    R, q0, V = la.svd(W.reshape(-1, len(T)), full_matrices=False)
    return V[::-1] @ T, q0


def axes(s, H, K, h=2.5e-6):
    if len(H) == 1:
        return H
    u, l = tail(s, H, K, h=h)
    V, e = other(s, H, K, u, h=h)
    return np.vstack([V, u])


def mirror(s, u, v, count=409):
    R = min(0.92, np.min((0.499 - abs(v)) / np.maximum(1.0e-16, abs(u))))
    if R < 0.08:
        raise UnreliableModel
    T = np.linspace(-R, R, count)

    def fun(t):
        X = 0.5 + t[:, None] * u
        p, m = s.batch(np.vstack([X + v, X - v])).reshape(2, -1)
        return p - m

    y = fun(T)
    spl = CubicSpline(T, y)
    g = np.linspace(-R, R, count * 6)
    z = spl(g)
    z -= np.mean(z)
    n = len(g)
    a = np.arange(int(0.064 * n), n - int(0.064 * n))
    lo = np.maximum(0, 2 * a + 1 - n)
    hi = np.minimum(n, 2 * a + 1)
    w = np.r_[0.0, np.cumsum(z * z)]
    e = w[hi] - w[lo]
    c = np.fft.irfft(np.fft.rfft(z, 2 * n) ** 2, 2 * n)[2 * a]
    score = 1.0 - c / np.maximum(1.0e-25, e) + 0.026 * (1.0 - e / w[-1])
    i = a[np.argmin(score)]
    offsets = np.linspace(0.075, 0.955, 81) * (R - abs(g[i]) - 0.003)
    f = lambda x: np.linalg.norm(spl(x + offsets) - spl(x - offsets))
    t = minimize_scalar(
        f, bounds=(g[i - 2], g[i + 2]), method="bounded", options={"xatol": 1.0e-12}
    ).x
    tt = t
    offsets = np.linspace(0.072, 0.94, 11) * (R - abs(t) - 0.003)

    def res(c):
        p, m = fun(np.r_[c + offsets, c - offsets]).reshape(2, -1)
        return p - m

    for h in [0.00012, 0.000008, 0.0000007]:
        z = res(t)
        b = (res(t + h) - z) / h
        t -= np.clip((b @ z) / (b @ b), -0.0007, 0.0007)
    return t, tt, min(score)


def centers(s, H, K, count=409, seed=187):
    rng = np.random.default_rng(seed)
    Z = []
    for U, V in ((H, K), (K, H)):
        a = rng.uniform(0.077, 0.167, len(V)) * rng.choice([-1.0, 1.0], len(V))
        v = a @ V
        Z.extend([mirror(s, u, v, count) for u in U])
    return np.array(Z)


def meet(s, H, K, m, seed, r, d):
    rng = np.random.default_rng(seed)
    U = np.vstack([H, K])
    P = rng.normal(size=(2, m, len(H))) @ H
    Q = rng.normal(size=(2, m, len(K))) @ K
    D = (P[:, None] + Q).reshape(4, m, s.n) * r

    def calc(x):
        b = s.batch((x + np.vstack([D, -D])).reshape(-1, s.n)).reshape(2, 4, m)
        a = (b[:, 0] - b[:, 1]) - (b[:, 2] - b[:, 3])
        c = s.batch((x + D[None] + d * U[:, None, None, :]).reshape(-1, s.n)).reshape(
            len(U), 4, m
        )
        g = ((c[:, 0] - c[:, 1]) - (c[:, 2] - c[:, 3]) - a[0]) / d
        delta = la.lstsq(2 * g.T, a[1] - a[0])[0]
        return x + delta @ U, la.norm(delta)

    return calc


def refine(s, x, H, K, seed=843, num=2):
    U = np.vstack([H, K])
    for i, (r, h) in enumerate(
        [
            (0.0024, 2.0e-7),
            (0.0008, 5.0e-8),
            (0.000076, 1.0e-8),
            (0.000004, 7.0e-10),
            (0.0000002, 3.0e-11),
            (0.00000001, 2.0e-12),
        ]
    ):
        f = meet(s, H, K, num * len(U) + 2, seed + i, r, h)
        y, w = f(x)
        if w < 0.12 * r:
            x = y
    return x


def tighten(s, p, H, K, X, R, S, I):
    p = rp.sharpened(s, p, X)
    T = np.vstack([R, S])
    for h in [2.0e-5, 2.0e-6, 2.0e-7]:
        a = s.test(p)
        u, v = s.batch(p + h * np.vstack([T, -T])).reshape(2, -1) - a
        step = -0.5 * h * (u - v) / np.maximum(u + v, 1.0e-14)
        p = p + np.clip(step, -h * 4, h * 4) @ T
    p = refine(s, p, H, K)
    return p


def lift(s, p, H, K, X, R, S, I, dr=0.032, close=True, cap=5):
    offset = dr * np.cos(0.35 + np.arange(len(H)) * 2.45) @ H
    a = p + offset
    u = feasible(a, np.vstack([X, I]), 0.205)
    z = u + cp.trace(s, u, X, cap=cap, close=close) @ X - offset
    return feasible(z, I, 0.20)


def exact(s, p, H, K, X, R, S, I):
    h = 1.0e-10
    y = s.test(p)
    a = s.batch(p + h * H) - y
    j = np.argmax(a)
    u = H[j]
    x, h = cr.snap(s, p, u, h=6.0e-13, rounds=9)
    rng = np.random.default_rng(716)
    s.batch(
        x
        + rng.normal(size=(220, s.n))
        * rng.uniform(0.2, 3.0, (220, 1))
        * np.finfo(float).eps
    )
    return x


def pressure(s, p, H, K, X, R, S, I):
    V = H[0]
    for h, offset in [
        (6.0e-8, 0.000003),
        (3.0e-9, 4.0e-7),
        (1.0e-10, 5.0e-8),
        (6.0e-12, 1.0e-8),
        (2.0e-12, 1.0e-8),
    ]:
        anchor = p + np.array([1.0, -1.0])[:, None] * offset * V
        a = (
            s.batch(
                (anchor[:, None, :] + h * np.vstack([X, -X, np.zeros(s.n)])).reshape(
                    -1, s.n
                )
            )
            .reshape(2, -1)
            .mean(0)
        )
        r, t = np.split(a[:-1] - a[-1], 2)
        c = np.median(r + t)
        if c > 0:
            p = p + np.clip(h * (t - r) / c, -h, h) @ X
    return p


def select(s, H, K, X, R, S, I, z, probe=2):
    v = rp.wells(s, np.full(s.n, 0.5), S) @ S
    T = np.linspace(-0.061, 0.061, 33)
    Y = s.batch((0.5 + T[:, None, None] * R).reshape(-1, s.n)).reshape(len(T), len(R))
    r, h, w = ri.shiftwave(Y, T)
    y = 0.5 + v + z @ np.vstack([H, K]) + r @ R
    cand = []
    for dr, close in [(0.032, True), (-0.076, False), (0.062, True)][:probe]:
        try:
            p = lift(s, y, H, K, X, R, S, I, dr=dr, close=close)
        except UnreliableModel:
            continue
        cand.append(p)
    if not cand:
        return lift(s, y, H, K, X, R, S, I, dr=0.062, close=True)
    return cand[np.argmin(s.batch(cand))]


def explore(s):
    if not screen(s):
        return False
    try:
        A, B, X, R, S, I = shape(s)
    except UnreliableModel:
        if s.n > 15:
            raise
        A, B, X, R, S, I = shape(s, seed=258)
    H = axes(s, A, B)
    K = axes(s, B, A, h=1.0e-5)[::-1]
    z = centers(s, H, K, count=377)[:, 0]
    modes = H, K, X, R, S, I
    p = select(s, *modes, z, probe=3 if s.n <= 14 else 2)
    p = tighten(s, p, *modes)
    if len(X) == 2 and s.remaining > 11000:
        # A tilted cusp has a first-order even increment. Trigger a wide
        # search in the plane only if the local minimum still looks smooth.
        y = s.test(p)
        t = np.array([1.0, -1.0, 2.0, -2.0])
        samples = (
            s.batch((p + 1.0e-6 * t[:, None, None] * X).reshape(-1, s.n)).reshape(4, -1)
            - y
        )
        if la.norm(samples[2] + samples[3]) > 3.0 * la.norm(samples[0] + samples[1]):
            from ._even_blocks import grid

            u = feasible(p, np.vstack([X, I]), 0.168)
            v = grid(s, u, X, 0.91, 63)
            v = grid(s, v, X, 0.034, 51)
            v = grid(s, v, X, 0.0021, 13)
            p = tighten(s, v, *modes)
    p = pressure(s, p, *modes)
    exact(s, p, *modes)
    if s.n <= 14:
        # Re-estimate slopes crosswise from both sides of a sharp cusp.
        T = np.vstack([R, S])
        V = np.vstack([T, -T, np.zeros(s.n)])
        off = 0.0001 * H[0]
        for h in (0.0001, 2.0e-5, 2.0e-6):
            P = p + np.array([off, -off])
            a = s.batch((P[:, None, :] + h * V).reshape(-1, s.n)).reshape(2, -1).mean(0)
            r, t = np.split(a[:-1] - a[-1], 2)
            step = -0.5 * h * (r - t) / np.maximum(r + t, 1.0e-14)
            p = p + np.clip(step, -h * 3, h * 3) @ T
            if h != 2.0e-5:
                y = refine(s, p, H, K)
                exact(s, pressure(s, y, *modes), *modes)
    return True
