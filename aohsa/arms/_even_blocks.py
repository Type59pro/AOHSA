"""Balance an even, stiff block in the presence of two oscillatory terms.

Symmetric offsets cancel the bias from an even but non-smooth component.
Refine small eigenspaces when near-collisions can mix independent waves.
"""

import numpy as np

from .._local import curvature
from .._search import Search, UnreliableModel
from ._carrier_planes import rotate, trace
from ._congruence import Slice
from ._oblique import feasible
from ._radial import sharpen
from ._ridges import diffmat, shiftwave


def stabilize(s, p, Q, b, h=0.037, T=5):
    rng = np.random.default_rng(71)
    for i in range(T):
        W = np.linalg.qr(rng.normal(size=(len(b),) * 2))[0]
        v = h * np.sqrt(len(Q))
        g = diffmat(s, p, W @ Q, v)
        delta = (g @ W) / b
        if max(abs(delta)) > 1.0:
            break
        p = p - delta @ Q
    return p


def rough(s, p, R, y, t, cap=7):
    z, _, w = shiftwave(y, t)
    u = 2 * np.pi / w
    z = z - np.rint(z / u) * u
    r = z + np.arange(-cap, cap + 1)[:, None] * u
    Y = s.batch((p + r[:, :, None] * R).reshape(-1, s.n)).reshape(len(r), -1)
    k = np.argmin(Y, axis=0)
    D = np.column_stack([np.ones(len(t)), t, t * t, np.cos(t * w), np.sin(t * w)])
    C = np.linalg.lstsq(D, y - y.mean(axis=0), rcond=None)[0]
    amplitude = np.median(np.linalg.norm(C[3:], axis=0))
    return p + r[k, np.arange(len(R))] @ R, w, amplitude


def refine(s, p, a, B, maxgap=450, h=0.000046):
    from scipy.sparse.csgraph import connected_components

    N = np.flatnonzero(abs(a) < max(abs(a)) * 5.2e-6)
    A = a[N]
    links = (abs(A[:, None] - A) < maxgap) & (np.maximum(abs(A[:, None]), abs(A)) > 220)
    m, ids = connected_components(links)
    B = B.copy()
    for t in range(m):
        J = N[ids == t]
        if not 2 <= len(J) <= 7:
            continue
        D = B[J]
        f = Slice(s, D.T, p)
        c = np.full(len(D), 0.5)
        H = curvature(f, c, h)[0]
        K = curvature(f, c, 2 * h)[0]
        M = (4 * H - K) / 3
        vals, V = np.linalg.eigh(M)
        B[J] = V.T @ D
        a[J] = vals
    return B


def split(s, p, a, B, h=0.0009):
    n = s.n
    x = 0.108 if n < 14 else 0.059
    bv = s.batch(p + x * np.vstack([B, -B])).reshape(2, -1)
    g = (bv[0] - bv[1]) / (2 * x)
    b = bv.sum(axis=0) - 2 * s.test(p)
    b = b / (x * x)
    i = np.where(b > np.max(b) * 3.0e-7)[0]
    if n < 14 and len(i) < 2:
        rough = np.flatnonzero(b > np.max(b) * 1e-08)
        if len(rough) >= 2:
            i = np.argsort(-b)[:2]
    if len(i) < 2 or len(i) > n // 4:
        raise UnreliableModel
    J = np.setdiff1d(np.arange(n), i)
    t = h * np.arange(-4, 5)
    V = s.batch((p + t[:, None, None] * B[J]).reshape(-1, n)).reshape(len(t), -1)
    c = np.max(abs(np.diff(V, n=5, axis=0)), axis=0)
    j = J[np.argsort(c)[-len(i) :]]
    L = np.setdiff1d(J, j)
    m = 0.017 * np.arange(-5, 6)
    U = s.batch((p + m[:, None, None] * B[L]).reshape(-1, n)).reshape(len(m), -1)
    w = np.sum(abs(np.diff(U, n=4, axis=0)), axis=0)
    z = np.argsort(w)
    k = L[z[len(i) :]]
    flat = L[z[: len(i)]]
    return i, j, k, flat, b, g, U[:, z[len(i) :]], m


def clarify(s, p, R, a, t, Y, gap=690):
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(741)
    m, ids = connected_components(abs(a[:, None] - a) < gap)
    for t0 in range(m):
        J = np.where(ids == t0)[0]
        if not 2 <= len(J) <= 7:
            continue
        D = R[J]
        center = p + rng.uniform(-0.029, 0.029, len(D)) @ D
        H = curvature(Slice(s, D.T, center), np.full(len(D), 0.5), 0.00026)[0]
        _v, U = np.linalg.eigh(H)
        R[J] = U.T @ D
        Y[:, J] = s.batch((p + t[:, None, None] * R[J]).reshape(-1, s.n)).reshape(
            len(t), -1
        )
    return R, Y


def incline(s, p, U, V, a, step=0.0014, seed=349, count=4, h=0.0000022, h1=0.000013):
    n = len(U)
    rng = np.random.default_rng(seed)
    T = step * rng.normal(size=(count + n, n))
    X = p + np.vstack([np.zeros(s.n), T @ U])
    A = np.vstack([U * h, -U * h, np.zeros(s.n), V * h1])
    Y = s.batch((X[:, None, :] + A).reshape(-1, s.n)).reshape(len(X), -1)
    G = (Y[:, :n] - Y[:, n : 2 * n]) * 0.5 / h
    D = (Y[:, 2 * n + 1 :] - Y[:, 2 * n, None]) / h1
    C = G[1:] - G[0]
    L = D[1:] - D[0]
    E = np.column_stack(
        [np.linalg.lstsq(C - z * T, l, rcond=1.0e-9)[0] for z, l in zip(a, L.T)]
    )
    return rotate(U, V, E)


def mend(s, y, Q, b, R, f, W, amplitude, rounds=2):
    period = 2 * np.pi / f
    step = 0.00018
    for j in range(rounds):
        for i in range(4):
            g, _ = diffmat(s, y, R, step, True)
            delta = np.clip(g / (f * f * amplitude), -0.12 * period, 0.12 * period)
            y = y - delta @ R
        t = period * np.arange(-2, 3)
        Y = s.batch((y + t[:, None, None] * R).reshape(-1, s.n)).reshape(len(t), -1)
        y = y + t[np.argmin(Y, axis=0)] @ R
        y = feasible(y, W)
        y = stabilize(s, y, Q, b, h=0.023, T=3)
    return y


def balance(s, p, Q, b, h=0.037, T=2, seed=118):
    n = len(Q)
    if n >= 8:
        return stabilize(s, p, Q, b, h=h, T=T)
    rng = np.random.default_rng(seed)
    V = np.sqrt(b.min() / b)[:, None] * Q
    D = rng.uniform(-1.0, 1.0, (3 * n + 8, n)) @ V
    D *= np.minimum(
        0.129, 0.92 * np.minimum(p, 1.0 - p)[None, :] / np.maximum(abs(D), 1.0e-15)
    ).min(axis=1)[:, None]
    for j in range(T):
        step = 0.00000044
        X = p + step * np.vstack([np.zeros(s.n), V])
        P = X[:, None, :] + D[None, :, :]
        N = X[:, None, :] - D[None, :, :]
        Z = (s.batch(P.reshape(-1, s.n)) - s.batch(N.reshape(-1, s.n))).reshape(
            len(X), -1
        )
        J = (Z[1:] - Z[0]) / step
        shift = np.linalg.lstsq(J.T, Z[0], rcond=1.0e-10)[0]
        p = p - shift @ V
    return p


def sync(s, x, X, R, Q, b, niters=7, step=0.035):
    for j in range(niters):
        # projected truncated Newton for smooth waves near zero
        g, d = diffmat(s, x, R, 0.00062, True)
        r = -g / np.maximum(d, np.median(d) * 0.65)
        y = x + np.clip(r, -0.009, 0.009) @ R
        # adjust the stiff offset by wide opposite displacements
        y = balance(s, y, Q, b, h=step, T=2)
        # balance isotropic cusp near the carrier origin
        h = max(0.00000000000035, 0.00068 * (0.038**j))
        g, d = diffmat(s, y, X, h, True)
        _, dd = diffmat(s, y, X, h * 2, True)
        a = -g / np.median(dd * 2)
        if max(abs(a)) > h * 1.5:
            a = -g / np.median(d)
        x = y + a @ X
        s.test(x)


def grid(s, z, V, width, count):
    t = np.linspace(-width, width, count)
    D = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
    C = z + D @ V
    C = C[np.max(abs(C - 0.5), axis=1) < 0.498]
    if not len(C):
        raise UnreliableModel
    return C[np.argmin(s.batch(C))]


def recover(s, p, Q, k):
    d = s.n
    # A gentler offset avoids rotating a large near-degenerate cluster.
    scale, delta = (0.00029, 2.5e-05) if len(Q) > 12 else (0.00041, 0.000021)
    x = p + (scale * (k.max() / k) ** 0.22) @ Q
    D = np.linalg.qr(Q.T, mode="complete")[0].T
    H, _, _, _ = curvature(Slice(s, D.T, x), np.full(d, 0.5), delta)
    a, B = np.linalg.eigh(H)
    p = x
    B = refine(s, p, a, B.T @ D)
    i, j, k, flat, b, _, Y, t = split(s, p, a, B)
    b = b[i]
    v = np.r_[i, flat, k]
    xx, W = incline(s, p, B[j], B[v], a[v], step=0.0011, count=4)
    # A large shift invalidates the first-order rotation. Re-estimate it
    # on the small set of directions involved in the largest rotations.
    weight = np.linalg.norm(xx @ B[v].T, axis=0)
    if np.linalg.norm(weight) > 0.218 and s.remaining > 62 * s.n:
        fix = np.argsort(weight)[-6:]
        xx, W[fix] = incline(s, p, xx, W[fix], a[v[fix]], step=0.00081, count=3)
    Q = W[: len(i)]
    Z = W[len(i) : len(i) + len(flat)]
    R = W[len(i) + len(flat) :]
    # A harmonic direction can look flat at a single inflection.
    # Rotate this cluster after changing phase, then measure the chord again.
    near = np.flatnonzero(abs(a[k]) < 0.004 * np.max(abs(a[k])))
    if len(near):
        D = np.vstack([R[near], Z])
        dx = np.random.default_rng(28).uniform(-0.03, 0.03, len(D)) @ D
        A = curvature(Slice(s, D.T, p + dx), np.full(len(D), 0.5), 0.00017)[0]
        b0, V = np.linalg.eigh(A)
        order = np.argsort(-abs(b0))
        C = V[:, order].T @ D
        R[near] = C[: len(near)]
        Z = C[len(near) :]
        Y[:, near] = s.batch((p + t[:, None, None] * R[near]).reshape(-1, d)).reshape(
            len(t), -1
        )
    R, Y = clarify(s, p, R, a[k], t, Y)
    y = feasible(stabilize(s, p, Q, b, h=0.026, T=1), np.vstack([Z, xx, R]))
    y = stabilize(s, y, Q, b, h=0.023, T=6)
    if len(Q) < 8:
        y = balance(s, y, Q, b, T=10)
    y, f, amp = rough(s, y, R, Y, t)
    y = feasible(y, np.vstack([Z, xx]))
    z = stabilize(s, y, Q, b, h=0.023, T=6)
    z = mend(
        s, z, Q, b, R, f, np.vstack([Z, xx]), amp, rounds=(2 if len(Q) > 12 else 3)
    )
    if len(Q) < 8:
        z = balance(s, z, Q, b, T=14 if len(Q) <= 4 else 6)
    if len(Q) == 2:
        z = grid(s, z, xx, 0.84, 65)
        c = grid(s, z, xx, 0.027, 57)
    else:
        c = z + trace(s, z, xx, cap=4, close=True) @ xx
    c = feasible(c, Z, clip=0.14)
    if len(Q) <= 4:
        c = balance(s, c, Q, b, T=12)
    if max(abs(c - 0.5)) > 0.49:
        raise UnreliableModel
    r = Search(
        lambda z: s.test(c + (z - 0.5) @ xx),
        len(xx),
        (np.zeros(len(xx)), np.ones(len(xx))),
        s.remaining,
        18,
    )
    r.test(np.full(len(xx), 0.5))
    r.attempt(970, sharpen)
    c = c + (r.x - 0.5) @ xx
    sync(s, c, xx, R, Q, b, niters=26 if d <= 65 else 11, step=0.018)
    return True
