"""Separate fast radial oscillations, smoother waves and a sharp envelope.

Use measured gradient variations to remove the common quadratic part.
In a tilted frame use Hessian congruences, in a nearly orthogonal frame
refine the active subspaces from directional changes of the gradient.
"""

import numpy as np

from .._local import curvature
from .._search import Search, UnreliableModel
from ._congruence import identify
from ._oblique import axisfit, choose_lines, feasible, pencil, snaps
from ._projected import contract, observations, spherefit
from ._radial import radial, sharpen
from ._ridges import common, diffmat, shiftwave


def fast(s, h=0.00028):
    rng = np.random.default_rng(1971)
    D = rng.choice([-1.0, 1.0], (24, s.n))
    C = rng.uniform(0.31, 0.69, (len(D), s.n))
    t = h * np.arange(-4, 5)
    Y = s.batch(
        (C[:, None, :] + D[:, None, :] * t[None, :, None]).reshape(-1, s.n)
    ).reshape(len(D), -1)
    R = np.stack([np.linalg.norm(np.diff(Y, k, axis=1), axis=1) for k in [2, 3, 4, 6]])
    T = R[1:] / np.maximum(1.0e-28, R[:-1])
    return (
        np.median(T[0]) > (2e-07 if s.n < 14 else 4.0e-7)
        and np.median(T[1]) > 0.28
        and np.std(R[0]) > 0.42 * np.mean(R[0])
        and np.median(T[0]) < 1.8e-4
    )


def sketch(s, count=None, seed=748, inspect=False):
    rng = np.random.default_rng(seed)
    n = s.n
    if count is None:
        count = max(12, n // 5 + 4)
    D = rng.uniform(-0.17, 0.17, (count, n))
    h = 0.000005
    t = 0.5 + np.vstack([np.zeros(n), D])
    E = np.vstack([np.zeros(n), s.eye])
    y = s.batch((t[:, None, :] + h * E).reshape(-1, n)).reshape(len(t), -1)
    g = (y[:, 1:] - y[:, :1]) / h
    C = g[1:] - g[0]
    J = D @ C.T
    eig, V = np.linalg.eigh((J + J.T) * 0.5)
    use = eig > eig[-1] * 2.0e-6
    if not np.any(use):
        raise UnreliableModel
    S = V[:, use].T @ C / np.sqrt(eig[use, None])
    _, a, U = np.linalg.svd(S, full_matrices=False)
    if not a[0] > 0:
        raise UnreliableModel
    active = a[a > a[0] * 0.0023]
    ratios = active[1:4] / active[:3] if len(active) > 3 else np.array([])
    geometric = len(active) == 1 or (
        ratios.size >= 3 and np.ptp(ratios) < 0.024 and ratios[0] < 0.84
    )
    threshold = 5.0e-6 if inspect and geometric else 7.0e-6
    I = a**2 > threshold * a[0] ** 2
    Q = U[I]
    k = a[I] ** 2
    grad = g[0] - 0.5 * h * (k @ (Q * Q))
    x = 0.5 - ((Q @ grad) / k) @ Q
    for i in range(40):
        if max(abs(x - 0.5)) < 0.34:
            break
        z = np.clip(x, 0.23, 0.77)
        x = z + ((x - z) @ Q.T) @ Q
    if max(abs(x - 0.5)) > 0.45:
        raise UnreliableModel
    return (x, Q, k, geometric) if inspect else x


def classes(s, p, a, B):
    T = np.array([0.0007, 0.008])[:, None] * np.arange(-3, 4)
    Y = s.batch((p + T[:, :, None, None] * B).reshape(-1, s.n)).reshape(len(T), -1, s.n)
    v = np.max(abs(np.diff(Y[0], n=6, axis=0)), axis=0)
    w = np.max(abs(np.diff(Y[1], n=4, axis=0)), axis=0)
    idx = np.argsort(v)
    j = 1 + np.argmax(v[idx[1:]] / np.maximum(1.0e-6 * max(v), v[idx[:-1]]))
    fast = idx[j:]
    rest = idx[:j]
    if len(rest) < 3:
        raise UnreliableModel
    n = np.argsort(w[rest])
    k = 1 + np.argmax(
        w[rest[n[1:]]] / np.maximum(w[rest[n[:-1]]], 1.0e-7 * max(w[rest]))
    )
    slow = rest[n[k:]]
    rem = rest[n[:k]]
    if len(rem) < 2:
        raise UnreliableModel
    n = np.argsort(abs(a[rem]))
    j = 1 + np.argmax(
        np.minimum(abs(a[rem[n[1:]]]), 8.0e6) / np.maximum(abs(a[rem[n[:-1]]]), 1.0e-16)
    )
    high = rem[n[j:]]
    weak = rem[n[:j]]
    if (
        len(fast) + 2 == len(slow)
        and len(high) == 2 * len(weak)
        and len(fast) + 1 == len(weak)
    ):
        # Test the apparent slower waves once more at a wider phase.
        t = 0.00234 * np.arange(-3.0, 4.0)
        u = s.batch((p + t[:, None, None] * B[slow]).reshape(-1, s.n)).reshape(
            len(t), -1
        )
        c = np.abs(np.diff(u, 6, axis=0))[0]
        i = np.argmax(c)
        if c[i] > np.median(c) * 3.0:
            fast = np.r_[fast, slow[i]]
            slow = np.delete(slow, i)
    return fast, slow, high, weak


def rotate(U, V, E):
    from scipy.linalg import expm

    M = np.zeros((len(U) + len(V),) * 2)
    M[: len(U), len(U) :] = E
    D = expm(M - M.T) @ np.vstack([U, V])
    return D[: len(U)], D[len(U) :]


def incline(s, p, U, V, a, step=0.0014, seed=349, count=4, h=0.0000022, h1=0.000009):
    n = len(U)
    rng = np.random.default_rng(seed)
    T = step * rng.normal(size=(count + n, n))
    X = p + np.vstack([np.zeros(s.n), T @ U])
    A = np.vstack([U * h, V * h1])
    Y = s.batch((X[:, None, :] + np.vstack([A, -A])).reshape(-1, s.n)).reshape(
        len(X), 2, -1
    )
    G = (Y[:, 0] - Y[:, 1]) * 0.5
    C = (G[1:, :n] - G[0, :n]) / h
    L = (G[1:, n:] - G[0, n:]) / h1
    E = np.column_stack(
        [np.linalg.lstsq(C - z * T, l, rcond=1.0e-9)[0] for z, l in zip(a, L.T)]
    )
    return rotate(U, V, E)


def polish_modes(s, y, R, Q, k):
    V = np.vstack([R, Q])
    g, d = diffmat(s, y, V, 0.000013, True)
    h = np.r_[d[: len(R)], k]
    step = g / h
    return y - step @ V, h


def correlate(s, y, W, V, a, k, h=0.0000027, step=0.002):
    X = y + step * np.vstack([np.zeros(s.n), W])
    P = X[:, None, :] + h * np.vstack([np.zeros(s.n), V])
    F = s.batch(P.reshape(-1, s.n)).reshape(len(X), -1)
    G = (F[:, 1:] - F[:, :1]) / h
    E = (G[1:] - G[0]) / (step * (a[:, None] - k))
    return rotate(W, V, E)


def beams(s, x, U, seed=764, cap=3):
    """Intersect feasible rays, weighting well-resolved gradients more heavily."""
    n = len(U)
    r = Search(
        lambda z: s.test(x + (z - 0.5) @ U),
        n,
        (np.zeros(n), np.ones(n)),
        s.remaining,
        seed,
    )
    r.compact_metric = True
    r.envelope_step = 0.0023
    t = np.full(n, 0.5)
    R = []
    rng = np.random.default_rng(seed)
    for i in range(cap):
        y = 0.5 + (0.0 if i == 0 else 0.1) * rng.uniform(-1.0, 1.0, n)
        if i and R:
            p, d, _g = R[-1]
            y = p - 0.19 * np.sqrt(n) * d + 0.45 * (y - 0.5)
            if len(R) > 1:
                y = t + 0.125 * (y - 0.5)
            y = np.clip(y, 0.07, 0.93)
        if i:
            u = (y - 0.5) @ U
            y = 0.5 + (y - 0.5) / max(
                1.0, np.max(np.where(u > 0, u / (1.0 - x), -u / x)) / 0.9
            )
        p = r.attempt(1750, radial, y, rng)
        if p is None:
            continue
        R.append(p)
        if len(R) < 2:
            continue
        M = np.stack([r.eye - np.outer(d, d) for a, d, g in R])
        q = np.stack([A @ a for A, (a, d, g) in zip(M, R)])
        weights = np.maximum(0.002, np.array([min(8, t[2]) for t in R])) ** 1.35
        weights /= weights.sum()
        t = np.linalg.solve(np.einsum("i,ijk->jk", weights, M), weights @ q)
        err = np.linalg.norm(M @ t - q)
        if err < 0.001 or i == cap - 1:
            return t - 0.5
    if len(R) >= 2:
        return t - 0.5
    raise UnreliableModel


def aligned(s, p, H, g):
    d = s.n
    a, B = np.linalg.eigh(H)
    B = B.T
    i, j, k, l = classes(s, p, a, B)
    if min(map(len, [i, j, k, l])) < 2 or len(i) > 28 or len(l) > 25:
        raise UnreliableModel
    v = np.r_[j, k, l]
    X, Y = incline(s, p, B[i], B[v], a[v], step=0.0014, count=3)
    R = Y[: len(j)]
    Q = Y[len(j) : len(j) + len(k)]
    P = Y[-len(l) :]
    y = p - (g @ Q.T / a[k]) @ Q
    if np.max(abs(y - 0.5)) > 0.425:
        y = feasible(y, np.vstack([P, X, R]), 0.165)
    t = 0.013 * np.arange(-6.0, 7.0)
    M = s.batch((y + t[:, None, None] * R).reshape(-1, d)).reshape(len(t), -1)
    r, _cc, _w = shiftwave(M, t)
    y = y + r @ R
    if np.max(abs(y - 0.5)) > 0.425:
        y = feasible(y, np.vstack([P, X]), 0.165)
    y, h1 = polish_modes(s, y, R, Q, a[k])
    P, Y = correlate(s, y, P, np.vstack([R, Q]), a[l], h1)
    R = Y[: len(j)]
    Q = Y[len(j) :]
    b = beams(s, y, X)
    y = y + b @ X
    if np.max(abs(y - 0.5)) > 0.47:
        y = feasible(y, P, 0.131)
    y, _ = polish_modes(s, y, R, Q, a[k])
    M, L = observations(s, y, P, 920)
    r, u, _, _loss = spherefit(M, L, 8)
    y = y + 0.99997 * r @ P
    q = Search(
        lambda z: s.test(y + (z - 0.5) @ X),
        len(X),
        (np.zeros(len(X)), np.ones(len(X))),
        s.remaining,
        218,
    )
    q.test(np.full(len(X), 0.5))
    q.attempt(2000, sharpen)
    y = y + (q.x - 0.5) @ X + 0.00003 * r @ P
    y = narrow(s, y, X, u @ P, np.eye(len(X)))
    s.test(y)
    contract(s, u @ P, initial=0.000023)
    return True


def gradient_frame(s, h=1.0e-7):
    d = s.n
    n = d // 5
    p = sketch(s, n + 4)
    H, g, _, _v = curvature(s, p, 0.000021)
    a, Q = np.linalg.eigh(H)
    P = Q[:, a < 1.0e7].T
    rng = np.random.default_rng(42)
    count = int(0.78 * d) + 4
    if d < 40:
        count += 16
    X = rng.uniform(-0.19, 0.19, (count, len(P))) @ P
    X *= np.minimum(
        1.0, 0.91 * np.min(np.minimum(1 - p, p) / np.maximum(abs(X), 1.0e-18), axis=1)
    )[:, None]
    X = p + np.vstack([np.zeros(d), X, -X])
    if d < 40:
        h = 5.7e-7
        E = np.vstack([s.eye, -s.eye])
        Y = s.batch((X[:, None, :] + h * E).reshape(-1, d)).reshape(len(X), 2, -1)
        G = (Y[:, 0] - Y[:, 1]) / (2 * h)
    else:
        E = np.vstack([np.zeros(d), s.eye])
        Y = s.batch((X[:, None, :] + h * E).reshape(-1, d)).reshape(len(X), d + 1)
        G = (Y[:, 1:] - Y[:, :1]) / h
    R = G[1:].reshape(2, count, d).sum(axis=0) - 2 * G[0]
    _B, b, W = np.linalg.svd(R, full_matrices=True)
    # Remove constant-curvature terms at the last significant singular gap.
    # Accept the balanced model only when the remaining rank supports three blocks.
    gaps = b[:-1] / np.maximum(b[1:], 1.0e-25)
    cutoffs = np.flatnonzero(gaps > 7.0) + 1
    cuts = cutoffs[(cutoffs % 3 == 0) & (cutoffs >= 6) & (cutoffs < d - 1)]
    if not len(cuts):
        raise UnreliableModel
    n = int(cuts[-1] // 3)
    if n > 12:
        raise UnreliableModel
    V = W[n * 3 :]
    u = W[: n * 3]
    T = u - np.linalg.solve(V @ H @ V.T, V @ H @ u.T).T @ V
    T = np.linalg.qr(T.T)[0].T
    y = p - np.linalg.solve(V @ H @ V.T, V @ g) @ V
    return y, T, V, H


def cut(s, y, T, n, h):
    L = snaps(s, y, T, h, 5)
    groups = identify(L, n + 2, 0.90)
    B = np.vstack([g.T for g in groups])
    t = 0.00085 * np.arange(-4, 5)
    Y = s.batch((y + t[:, None, None] * (B @ T)).reshape(-1, s.n)).reshape(len(t), -1)
    size = np.linalg.norm(np.diff(Y, n=6, axis=0), axis=0)
    i = np.argsort(size)[-n:]
    m = 0.0095 * np.arange(-4, 5)
    Y = s.batch((y + m[:, None, None] * (B @ T)).reshape(-1, s.n)).reshape(len(m), -1)
    strength = np.linalg.norm(np.diff(Y, n=6, axis=0), axis=0)
    strength[i] = -np.inf
    j = np.argsort(strength)[-n:]
    singles = np.array([g.shape[1] == 1 for g in groups])
    if sum(singles) == n and len(groups) == n + 2 and not np.any(i >= 2 * n):
        # A sharp paired direction can have a larger sixth difference
        # than a smooth independent oscillation near a switch.
        j = np.arange(2 * n, 3 * n)
    k = np.setdiff1d(np.arange(3 * n), np.r_[i, j])

    def orth(B):
        return np.linalg.qr(B.T)[0].T

    X = orth(B[i] @ T)
    W = orth(B[k] @ T)
    Z = B[j] @ T
    Z, Y, m = common(s, y, Z, Y[:, j], m)
    return X, Z, W, L, Y, m


# At a carrier trough, the gradient is odd about the phase center.
# Average opposite offsets, then subtract the central gradient to remove
# a quadratic contaminant. Each displacement and its inverse-metric
# response span a plane through the common radial direction.
def echo(s, c, rng, count=4, h=0.003, scale=0.046):
    n = len(c)
    H = s.carrier_metric
    W = np.linalg.inv(H)
    scale = scale * np.sqrt(n)
    X = rng.normal(size=(count, n))
    X = X / np.linalg.norm(X, axis=1)[:, None] * scale
    t = np.r_[np.zeros((1, n)), X]
    A = h * np.vstack([np.eye(n), -np.eye(n)])
    Z = (t[:, None, :] + A).reshape(-1, n)
    Y = 0.5 * (s.batch(c + Z) - s.batch(c - Z)).reshape(len(t), 2, n)
    G = (Y[:, 0] - Y[:, 1]) / (2 * h)
    Q = (G[1:] - G[0]) @ W
    D = np.stack([np.linalg.qr(np.stack([x, q]).T)[0] for x, q in zip(X, Q)])
    a, P = np.linalg.eigh((D @ D.swapaxes(1, 2)).sum(axis=0))
    u = P[:, -1]
    m = np.stack(
        [np.linalg.lstsq(np.stack([u, x]).T, q, rcond=1.0e-9)[0] for q, x in zip(Q, X)]
    )
    # The sum of opposite gradients drops relative to the central gradient for a transverse offset.
    v = -u * np.sign(np.sum(m[:, 1] * (X @ (H @ u))))
    return v, G[0], np.abs(a[-1] / len(t)), np.linalg.norm(G[0])


def trace(s, x, U, seed=764, cap=4, close=False, radius=0.025):
    n = len(U)
    r = Search(
        lambda z: s.test(x + (z - 0.5) @ U * 2),
        n,
        (np.zeros(n), np.ones(n)),
        s.remaining,
        seed,
    )
    r.compact_metric = True
    if 8 <= n <= 13 and close:
        cap = 6
    r.envelope_step = 0.00205
    t = np.full(n, 0.5)
    R = []
    rng = np.random.default_rng(seed)
    for i in range(cap):
        y = 0.5 + (0.0 if i == 0 else 0.1) * rng.uniform(-1.0, 1.0, n)
        if i and R:
            p, d, g = R[-1]
            y = p - (0.085 if close else 0.079) * np.sqrt(n) * d + 0.24 * (y - 0.5)
            if len(R) > 1 and max(abs(t - 0.5)) < 0.405:
                y = t + (0.16 if close else 0.25) * (y - 0.5)
                if close:
                    r.envelope_step = 0.00057
                    r.guided = True
            y = np.clip(y, 0.07, 0.93)
        if i and (close or cap == 3):
            c = y - 0.5
            v = 2 * c @ U
            y = 0.5 + c / max(
                1.0,
                np.max(
                    np.where(
                        v > 0,
                        v / np.maximum(1.0e-9, 1.0 - x),
                        -v / np.maximum(1.0e-9, x),
                    )
                )
                / 0.95,
            )
        p = r.attempt(2200 if close else 1750, radial, y, rng)
        if p is None:
            continue
        c, v, g = p
        if n >= 4 and g < 0.20:
            u, _, e, _ = echo(
                r, c, np.random.default_rng(337 + i), count=4, scale=radius, h=0.0029
            )
            if e <= 0.775 and n <= 8:
                u, _, e, _ = echo(
                    r, c, np.random.default_rng(337 + i), count=8, scale=0.121, h=0.007
                )
                if e > 0.72:
                    e = 0.8
            if e > 0.775:
                v = u
        R.append((c, v, g))
        if len(R) < 2:
            continue
        M = np.stack([r.eye - np.outer(d, d) for a, d, g in R])
        q = np.stack([A @ a for A, (a, d, g) in zip(M, R)])
        w = np.minimum(15.0, np.array([g for a, d, g in R]))
        if n >= 4:
            w = 0.01 + w
        w = w**1.33
        w /= w.sum()
        t = np.linalg.solve(np.einsum("ijk,i->jk", M, w), w @ q)
        err = np.sqrt(w @ (np.linalg.norm(M @ t - q, axis=1) ** 2))
        r.test(t)
        if i >= 2 and (g > 180 if close else (err < 0.00006 and g > 4)):
            break
    if len(R) > 1:
        r.test(t)
        s.echo_metric = r.carrier_metric
        return 2 * (r.x - 0.5)
    raise UnreliableModel


def narrow(s, x, X, W, H):
    m = np.diag(H)
    for h in [1.0e-7, 2.0e-8, 3.0e-9, 5.0e-10, 7.0e-11, 7.0e-12, 6.0e-13]:
        c = x - max(1.0e-6, h * 7) * W
        g, d = diffmat(s, c, X, h, True)
        if not min(d) > 0:
            break
        move = np.linalg.solve(H, 2.0 * m * g / d)
        if max(abs(move)) > h * 3:
            break
        x = x - move @ X
    return x


def touch(s, y, X, Z, W, V, H, u):
    n = len(X)
    B = V @ H @ V.T
    q = Search(
        lambda z: s.test(y + (z - 0.5) @ X),
        n,
        (np.zeros(n), np.ones(n)),
        s.remaining,
        444,
    )
    q.test(np.full(n, 0.5))
    q.attempt(970, sharpen)
    x = y + (q.x - 0.5) @ X
    L = u @ W
    for h, off in [
        (0.0005, 1.0e-6),
        (0.0004, 4.0e-7),
        (0.00072, 1.0e-7),
        (0.0016, 2.0e-8),
        (0.0013, 9.0e-9),
    ]:
        C = np.vstack([V, Z])
        a, b = diffmat(s, x, C, h, True)
        g = 2 * a[: len(V)] - diffmat(s, x, V, 4 * h)
        slope, k = a[len(V) :], b[len(V) :]
        t = x - np.linalg.solve(B, g) @ V - (slope / k) @ Z
        x = narrow(s, t, X, L, s.echo_metric)
        r = Search(s.test, s.n, (np.zeros(s.n), np.ones(s.n)), s.remaining, 113)
        r.test(x)
        r.attempt(110 if h < 0.001 else 670, contract, L, initial=max(off * 8, 1.0e-6))
        x = r.x.copy()
        if h > 0.001:
            from ._cusp import refine

            r.attempt(520, refine)
    return True


def aim(s, x, X, W, seed=764):
    from ._even_blocks import grid

    if len(X) == 2:
        y = grid(s, x, X, 0.98, 89)
        y = grid(s, y, X, 0.031, 61)
        y = grid(s, y, X, 0.002, 15)
        q = Search(
            lambda z: s.test(y + (z - 0.5) @ X),
            2,
            (np.zeros(2), np.ones(2)),
            s.remaining,
            733,
        )
        q.compact_metric = True
        q.guided = False
        # carrier metric from a remote trough
        q.attempt(700, radial, np.full(2, 0.5) + 0.055, np.random.default_rng(958))
        s.echo_metric = getattr(q, "carrier_metric", np.eye(2))
        return y
    return x + trace(s, x, X, seed) @ X


def slanted(s):
    y, T, V, H = gradient_frame(s)
    n = len(T) // 3
    if max(abs(y - 0.5)) > 0.47:
        y = feasible(y, T, 0.17)
    if max(abs(y - 0.5)) > 0.47:
        raise UnreliableModel
    X, Z, W, _L, Y, m = cut(s, y, T, n, 0.000018)
    r, _, _ = shiftwave(Y, m)
    x = y + r @ Z
    x = feasible(x, np.linalg.qr(np.vstack([X, W]).T)[0].T)
    if max(abs(x - 0.5)) > 0.49:
        raise UnreliableModel
    first = len(X) > 8
    p = x + trace(s, x, X, close=True) @ X if first else x
    anchor = p
    q = feasible(p, W) if n > 3 else p + 0.126 * W[0] - 0.088 * W[1]
    if max(abs(q - 0.5)) > 0.49:
        raise UnreliableModel
    D, t, Y = pencil(s, q, W)
    D, t, Y = choose_lines(D, t, Y)
    if len(D) < n * (n + 1) // 2 + 2:
        raise UnreliableModel
    _, r, u, _, _ = axisfit(D, t, Y)
    p = q + r @ W
    if not first:
        p = feasible(p, X)
        if n <= 2 and np.max(abs(p - 0.5)) > 0.48:
            q = anchor - 0.145 * W[0] + 0.11 * W[1]
            if max(abs(q - 0.5)) < 0.49:
                D, t, Y = pencil(s, q, W)
                _, r, u, _, _ = axisfit(*choose_lines(D, t, Y))
                p = feasible(q + r @ W, X)
        p = aim(s, p - 0.00072 * u @ W, X, W) + 0.00072 * u @ W
    # A second estimate from a different side of the cusp at the updated center.
    if s.n < 40:
        direction = -u @ W
        beta = min(
            1.65,
            0.77 / np.max(np.where(direction > 0, direction / (1 - p), -direction / p)),
        )
        q2 = p + beta * direction + 0.0037 * X[0]
        D, t, Y = pencil(s, q2, W, count=135, seed=8223)
        _, r1, u1, _, _ = axisfit(*choose_lines(D, t, Y))
        w2 = q2 + r1 @ W - 0.0037 * X[0]
        if max(abs(w2 - p)) < 0.004 or (n <= 2 and s.test(w2) < s.test(p)):
            p = w2
            u = u1
    if max(abs(p - 0.5)) > 0.49:
        raise UnreliableModel
    return touch(s, p, X, Z, W, V, H, u)


def resolve(s):
    d = s.n
    p, Q, k, geometric = sketch(s, d // 5 + 3, inspect=True)
    if geometric:
        from ._even_blocks import recover

        return recover(s, p, Q, k)
    if d <= 55:
        return slanted(s)
    H, g, _, _ = curvature(s, p, 0.000017)
    if np.median(abs(np.linalg.eigvalsh(H))) > 2.0e6:
        raise UnreliableModel
    return aligned(s, p, H, g)
