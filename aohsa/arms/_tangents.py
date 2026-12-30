"""Separate a narrow quadratic valley, a periodic texture and smooth modes.

A stiff quadratic term would swamp even the steepest gradients. Third
differences permit fitting a high-degree chain first. Derivative variation on
a line near the valley reveals a rough subspace. Mixing the tangential
and transverse curvatures then gives directions on which to recover
individual periods. Reflection is measured at offset anchors so a radial
crest cannot masquerade as the center of a single narrow valley.
"""

import numpy as np
import scipy.linalg as la
from scipy.sparse.csgraph import connected_components
from scipy.interpolate import CubicSpline
from .._search import UnreliableModel
from .._local import curvature, segment
from .._structure import joint
from ._oblique import feasible
from ._congruence import Slice
from . import (
    _rippling as rp,
    _congruence as cg,
    _slanted_modes as sl,
    _symmetry as sy,
    _ridges as ri,
    _texture as tx,
)


def feature(s):
    if hasattr(s, "chord_shape"):
        allowed = 0.002 if s.n <= 14 and getattr(s, "high_chain", False) else 0.001
        if s.chord_shape[1] > allowed:
            return False
    else:
        u = np.cos(1.719 * np.arange(s.n) + 0.73)
        gap = s.batch(0.5 + np.arange(-3.0, 4.0)[:, None] * 0.0072 * u)
        if la.norm(np.diff(gap, 3)) > 0.002 * la.norm(np.diff(gap)):
            return False

    n = s.n
    r = np.cos(np.pi / 16 * np.arange(17))
    v = np.random.default_rng(911).choice([-1.0, 1.0], (4, n))
    y = s.batch((0.5 + 0.48 * r[:, None, None] * v).reshape(-1, n)).reshape(17, -1)
    C = np.polynomial.chebyshev.chebfit(r, y, 16)
    a = C[:, np.argmax(C[8])]
    noise = max(np.max(abs(a[9:])), 1.0e-14 * np.ptp(y))
    if a[8] < max(20000 * noise, 1.0e-6 * np.max(abs(a[1:]))):
        return False
    x = 0.5 + np.random.default_rng(921).uniform(-0.016, 0.016, n)
    g = abs(s.batch(x + 0.00013 * s.eye) - s.test(x))
    return min(g) > 0.00003 * max(g)


def anchor(s, W, x, h=0.052):
    U = la.null_space(W).T
    y = feasible(x, U, 0.212)
    if max(abs(y - 0.5)) > 0.5 - h * 1.5:
        y = 0.5 + (y - 0.5) * (0.49 - h * 1.5) / max(abs(y - 0.5))
    H, g, _, _ = curvature(Slice(s, U.T, y), np.full(len(U), 0.5), h)
    a, b = la.eigh(H)
    ok = a > 0.03 * a[-1]
    C = b[:, ok].T @ U
    if not 1 <= len(C) < s.n - 3:
        raise UnreliableModel
    t = np.vstack([W / la.norm(W, axis=1)[:, None], C])
    N = la.null_space(t).T
    z = y - ((b[:, ok].T @ g) / a[ok]) @ C
    z = feasible(z, N, 0.17)
    return z, C, N, a


def estimate(s, x, r=15, seed=184, h=1.4e-12, stride=1.7e-9, tol=1.0e-11):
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
    m = int(np.count_nonzero(a > 0.042 * a[0]))
    if m < 1 or m > min(d - 4, r - 4):
        raise UnreliableModel
    K = V[:m]
    A = F @ K.T
    for j in range(8):
        R = la.null_space(K).T
        if j == 0:
            H = np.full(d - m, 5.0e-11)
        B = g(R, H)
        C = la.lstsq(A, B)[0]
        step = C @ R
        K = K + step
        K = K / la.norm(K, axis=1)[:, None]
        if la.norm(C) < tol:
            break
        H = np.clip(
            1.7e-12 / np.maximum(la.norm(C, axis=0), 1.0e-12),
            H,
            np.minimum(H * 24, 3.0e-4),
        )
    return la.orth(K.T).T


def cross(s, y, U, J, h):
    p, m = np.split(s.batch(y + h * np.vstack([U, -U])), 2)
    q, r = np.split(s.batch(y + h * np.vstack([J, -J])), 2)
    T = (U[:, None] + J).reshape(-1, s.n)
    a, b = np.split(s.batch(y + h * np.vstack([T, -T])), 2)
    return (
        (a + b).reshape(len(U), len(J)) - (p + m)[:, None] - (q + r) + 2 * s.test(y)
    ) / (2 * h * h)


def hessians(s, z, U, J, k=6, h=6.6e-5, seed=439):
    rng = np.random.default_rng(seed)
    V = rng.uniform(-0.275, 0.275, (k, len(U))) @ U
    X = (
        z
        + V
        * np.minimum(
            1.0, np.min(np.where(V > 0, (0.997 - z) / V, (0.003 - z) / V), axis=1)
        )[:, None]
    )
    L = []
    Y = []
    for x in X:
        q = Slice(s, U.T, x)
        A = curvature(q, np.full(q.n, 0.5), h)[0]
        B = curvature(q, np.full(q.n, 0.5), 2 * h)[0]
        L.append((4 * A - B) / 3)
        P = cross(s, x, U, J, h)
        M = cross(s, x, U, J, 2 * h)
        Y.append((4 * P - M) / 3)
    return np.array(L), np.array(Y)


def spaces(L, k=0, p=0.84):
    n = len(L[0])
    loss, M, S = cg.commute(L, n, p)
    if n < 5:
        raise UnreliableModel
    if not k:
        k = 3 + np.argmax(loss[3:] / np.maximum(loss[2:-1], 1.0e-15))
    lam, V = cg.bases(M, S, k, seed=992)
    Z = np.linalg.solve(S, V)
    pred = np.einsum("ki,lik->kl", np.linalg.inv(Z), M[:k] @ Z).real
    d = la.norm(pred[:, None, :] - pred, axis=2)
    ng, labels = connected_components(d < 0.12)
    groups = []
    for i in range(ng):
        B = V[:, labels == i]
        U, a, _ = la.svd(np.column_stack([B.real, B.imag]), full_matrices=False)
        groups.append(U[:, : B.shape[1]].T)
    return sorted(groups, key=lambda Y: -len(Y)), loss


def decomp(L, U):
    P, b = spaces(L)
    if len(P) < 3 or len(P[0]) < 2 or not all(len(g) == 1 for g in P[1:]):
        raise UnreliableModel
    E = P[0] @ U
    raw = np.vstack(P[1:])
    H = np.einsum("ij,pjk,ik->pi", raw, L, raw)
    i = np.argmin(np.ptp(H, axis=0))
    return E, raw[i] @ U, np.delete(raw, i, axis=0) @ U


def ras(s, z, B, R, h=0.004):
    t = np.arange(-14.0, 15.0) * h
    D = np.vstack([B, R])
    Y = s.batch((z + t[:, None, None] * D).reshape(-1, s.n)).reshape(len(t), -1)
    y = Y[:, 0]
    c = np.polynomial.polynomial.polyfit(t, y, 2)
    zb = -0.5 * c[1] / c[2]
    return zb, np.array(
        [ri.shiftwave(Y[:, i : i + 1], t)[0][0] for i in range(1, len(D))]
    )


def samples(s, z, E, count=14, seed=109, h=0.000051, width=0.25):
    q = Slice(s, E.T, z)
    n = q.n
    rng = np.random.default_rng(seed)
    V = rng.uniform(-width, width, (count, n))
    P = V @ E
    X = (
        0.5
        + V
        * np.minimum(
            1.0, np.min(np.where(P > 0, (0.99 - z) / P, (0.01 - z) / P), axis=1)
        )[:, None]
    )
    H = np.array([curvature(q, x, h)[0] for x in X])
    H = (4 * H - np.array([curvature(q, x, 2 * h)[0] for x in X])) / 3
    return H


def rough(s, z, D, k=4, h=2.1e-11):
    q = Slice(s, D.T, z)
    n = len(D)
    X = 0.5 + np.random.default_rng(331).uniform(-0.037, 0.037, (k, n))
    H = np.array([curvature(q, x, h)[0] for x in X])
    H = (4 * H - np.array([curvature(q, x, 2 * h)[0] for x in X])) / 3
    M = joint(H, tolerance=0.3)
    return M @ D


def tighter(s, z, C, W, K, E, h=0.045):
    F = la.null_space(np.vstack([W, K])).T
    V = la.orth(F.T @ (F @ C.T)).T
    if not len(V):
        raise UnreliableModel
    H = curvature(Slice(s, V.T, z), np.full(len(V), 0.5), h)[0]
    L = cross(s, z, E, V, h)
    return E - la.solve(H, L.T).T @ V


def step(s, z, E, k=13, m=13, r=0.58):
    if 2 < len(E) < 5:
        raise UnreliableModel
    t = Slice(s, s.eye, z)
    if len(E) == 2:
        return sl.small(t, r * E.T) * r, None, None
    H = samples(s, z, E, count=k)
    V = sy._recover(H, min(13, k))
    if V is None:
        raise UnreliableModel
    est, D, Z = sl.locate(t, r * E.T, V, H, m)
    return est * r, V, Z


def choose(s, z, y, D, num=257):
    rows = np.array([y])
    for v in D:
        lo, hi = segment(z, v)
        lo, hi = max(lo, -1.04), min(hi, 1.04)
        if hi <= lo:
            raise UnreliableModel
        t = np.linspace(lo, hi, num)
        f = s.batch(z + t[:, None] * v)
        idx = f.argsort()
        a = []
        for j in idx:
            if all(abs(t[j] - u) > 0.153 for u in a):
                a.append(t[j])
            if len(a) >= 5 or f[j] - min(f) > 0.26 * np.ptp(f):
                break
        poss = [
            tx.close(s, z, v, u, t[1] - t[0], f[np.argmin(abs(t - u))], 4) for u in a
        ]
        b, e = np.array(poss).T
        b = b[e <= min(e) + 0.143 * np.ptp(f)]
        rows = (rows[:, None, :] + b[:, None] * v).reshape(-1, s.n)
        if len(rows) > 512:
            rows = rows[np.argsort(np.max(abs(rows - 0.5), axis=1))[:512]]
    return rows[np.argmin(np.max(abs(rows - 0.5), axis=1))]


def local(s, p, D, steps=(0.022, 0.0011, 5.0e-5, 2.4e-6, 1.1e-7, 4.7e-9, 2.0e-10)):
    val = s.test(p)
    for h in steps:
        for v in D:
            t, val = tx.close(s, p, v, 0.0, h, val, cycles=5)
            p = p + t * v
    return p


def low(s, p, A):
    q = Slice(s, s.eye, p)
    u = sl.small(q, 0.175 * A.T, count=23)
    return p + 0.175 * u @ A


def smooth(s, p, V, steps):
    for h in steps:
        q = Slice(s, V.T, p)
        H, g, _, _ = curvature(q, np.full(q.n, 0.5), h)
        move = -la.solve(H, g)
        if la.norm(move) < 0.012:
            p = p + move @ V
    return p


def tight(s, p, A, B, R, C, K, W):
    V = la.null_space(np.vstack([K, W])).T
    Q = la.orth(V.T @ (V @ C.T)).T
    M = np.vstack([B, R, A])
    p = smooth(s, p, Q, [0.00027, 7.0e-6])
    p = smooth(s, p, A, [0.00008, 5.0e-6, 1.0e-6])
    p = smooth(s, p, M, [0.000004, 0.0000006])
    return p


def focus(s, p, V, r=0.087, k=291):
    j = len(V)
    rng = np.random.default_rng(351)
    y = rng.uniform(0.018, 0.048, j) * rng.choice([-1.0, 1.0], j)
    a = p + y @ V - y[:, None] * V
    t = np.linspace(-r, r, k)
    Y = s.batch((a + t[:, None, None] * V).reshape(-1, s.n)).reshape(k, -1)
    spl = CubicSpline(t, Y)
    off = np.linspace(0.001, 0.034, 46)
    U = np.linspace(-0.05, 0.05, 1501)
    D = spl(U[:, None] + off) - spl(U[:, None] - off)
    b = la.norm(D, axis=1)
    return p + U[b.argmin(0)] @ V


def explore(s):
    if not feature(s):
        return False
    W, x = rp.chain(s, True)
    if not np.all(la.norm(W, axis=1) > 0):
        W, x = rp.chain(s, False)
        if not np.all(la.norm(W, axis=1) > 0):
            raise UnreliableModel
    z, C, N, a = anchor(s, W, x)
    K = estimate(s, z)
    U = la.null_space(np.vstack([W, C, K])).T
    J = la.null_space(np.vstack([W, C, U])).T
    if len(U) < 5 or not len(J) or len(U) > 21:
        raise UnreliableModel
    L, Y = hessians(s, z, U, J)
    M = la.lstsq(L.reshape(-1, len(U)), Y.reshape(-1, len(J)))[0].T
    T = J - M @ U
    E, B, R = decomp(L, U)
    zb, zr = ras(s, z, B, R)
    base = z + zb * B + zr @ R
    D = rough(s, z, T)
    A = tighter(s, z, C, W, K, E)
    est, V, _ = step(s, z, A, k=15, m=19, r=0.64)
    if V is None:
        V = np.eye(len(A))
    p = base + est @ V @ A
    y = choose(s, z, p, D)
    y = local(s, y, D)
    x = focus(s, y, V @ A) if len(A) > 2 else low(s, y, A)
    y = tight(s, x, A, B, R, C, K, W)
    local(s, y, D, [2.0e-11, 1.0e-12, 5.0e-14])
    return True
