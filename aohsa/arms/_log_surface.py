"""Separate a smooth radial envelope from a rapidly varying exponential.

After an approximate logarithmic change of scale, two curvature probes
identify a common frequency frame. Start with a local slope and use its
radial and transverse curvatures to resolve distance and damping.
"""

import numpy as np
import scipy.linalg as la
from scipy.sparse.csgraph import connected_components

from .._search import UnreliableModel
from .._structure import joint


def frame(s, h=5.0e-7, seed=714, centers=2, spread=0.0018, alpha=0.002):
    n = s.n
    rng = np.random.default_rng(seed)
    P = rng.uniform(-spread, spread, (centers, n))
    P[0] = 0
    C = np.zeros((centers, n, n))
    lbl = np.arange(n)
    U = h * s.eye

    if centers < 2:
        raise UnreliableModel
    for m, pt in enumerate(P):
        u = 0.5 + pt
        y = s.test(u)
        z = s.batch(u + U) - y
        if m == 0:
            i, j = np.triu_indices(n)
        else:
            i, j = np.where(np.triu(lbl[:, None] == lbl))
        r = s.batch(u + U[i] + U[j]) - y
        c = r - z[i] - z[j]
        w = z[i] * z[j]
        if m == 0:
            keep = (i != j) & (abs(w) > max(abs(w)) * 0.001)
            if np.count_nonzero(keep) < n:
                raise UnreliableModel
            v = -1 / np.median(c[keep] / w[keep])
            hit = abs(c + w / v) < alpha * max(abs(c))
            v = -w[hit] @ w[hit] / (w[hit] @ c[hit])
            graph = np.zeros((n, n), bool)
            graph[i, j] = abs(c + w / v) > alpha * max(abs(c))
            num, lbl = connected_components(graph, directed=False)
            G = [np.flatnonzero(lbl == i0) for i0 in range(num)]
            if num < 2 or max(map(len, G)) > 8 or min(map(len, G)) < 2:
                raise UnreliableModel
            y0 = y
            v0 = v
        else:
            v = v0 + y0 - y
        if not np.isfinite(v) or v <= 0:
            raise UnreliableModel
        off = np.log1p(-r / v) - np.log1p(-z[i] / v) - np.log1p(-z[j] / v)
        C[m, i, j] = C[m, j, i] = off

    D = np.zeros((n, n))
    for g in G:
        H = C[:, g[:, None], g]
        D[np.ix_(g, g)] = joint(H, tolerance=0.1)
    return D, G, v0, y0


def model(X, y, j, k, n, W, a, b, v):
    m = len(j)
    t = np.arctan2(-b, a)
    mu = np.median(np.hypot(a, b))

    def evals(W, t, mu, v):
        P = X @ W + t
        diff = (np.cos(P) - np.cos(t)).sum(1)
        C = np.exp(mu * diff)
        r = np.sin(P) * C[:, None] * v * mu
        J = np.column_stack(
            (
                X[:, j] * r[:, k],
                r - v * mu * C[:, None] * np.sin(t),
                -v * C * diff,
                1.0 - C,
            )
        )
        return -v * (C - 1), J

    for i in range(7):
        Y, A = evals(W, t, mu, v)
        U = np.column_stack((A, X))
        p = la.lstsq(U, y - Y, lapack_driver="gelsy")[0]
        W[j, k] += p[:m]
        t += p[m : m + n]
        mu += p[m + n]
        v += p[m + n + 1]
        g = p[-n:]
        if max(abs(p[:-n])) < 1.0e-13:
            break
    dir = la.solve(W, g)
    g0 = la.norm(dir)
    unit = dir / g0
    R = X @ W
    h = R @ unit
    L = np.column_stack((np.sum(R**2, axis=1) - h * h, h * h))
    P = np.column_stack((U, L))
    coef = la.lstsq(P, y - Y, lapack_driver="gelsy")[0]
    lambda0 = -2 * coef[-1] / g0
    rho = g0 / (2 * coef[-2])
    c = g0 / lambda0
    if not (0 < rho < 1.0e6 and c > 0 and lambda0 > 0):
        raise UnreliableModel
    z = rho * unit
    for it in range(14):
        Y, A = evals(W, t, mu, v)
        S = X @ W + z
        T = la.norm(S, axis=1)
        rho = la.norm(z)
        L = T - rho
        E = np.exp(-lambda0 * L)
        Y -= c * (E - 1.0)
        B = c * lambda0 * E[:, None]
        N = S / T[:, None]
        A[:, :m] += X[:, j] * B * N[:, k]
        U = np.column_stack((A, B * (N - z / rho), 1 - E, c * E * L))
        p = la.lstsq(U, y - Y, lapack_driver="gelsy")[0]
        if not np.isfinite(p).all():
            raise UnreliableModel
        W[j, k] += p[:m]
        t += p[m : m + n]
        mu += p[m + n]
        v += p[m + n + 1]
        z += p[-n - 2 : -2]
        c += p[-2]
        lambda0 += p[-1]
        if abs(y - Y).max() < 1.0e-12:
            break
    ph = t + 2 * np.pi * np.rint((z - t) / (2 * np.pi))
    if not (
        mu > 0
        and c > 0
        and v > 0
        and lambda0 > 0
        and np.max(abs(z - ph)) < 0.01
        and np.max(abs(y - Y)) < 1.0e-8 * np.ptp(y)
    ):
        raise UnreliableModel
    return -np.linalg.solve(W.T, ph), W, t, mu, v, z, c, lambda0


def fit(s, a=0.00075, width=0.0062):
    D, G, v, y0 = frame(s)
    n = s.n
    mask = np.zeros((n, n), bool)
    for ix in G:
        mask[np.ix_(ix, ix)] = True
    j, k = np.where(mask)
    X = (a * np.array([1.0, -1.0, 2.0, -2.0])[:, None, None] * D).reshape(-1, n)
    yy = s.batch(0.5 + X) - y0
    d1, d2, d3, d4 = np.log1p(-yy / v).reshape(4, n)
    odd, even = d1 - d2, d1 + d2
    den = (2 * odd) ** 2 + (2 * even) ** 2
    w = np.arccos(
        np.clip(((d3 + d4 - 2 * even) * 2 * even + (d3 - d4) * 2 * odd) / den, -1, 1)
    )
    amp = even / (2 * np.cos(w) - 2)
    ph = odd / (2 * np.sin(w))
    W = np.linalg.inv(D) * (w / a)
    if not np.isfinite(W).all():
        raise UnreliableModel
    extra = 6 * n + 9
    Z = np.random.default_rng(463).uniform(-width, width, (extra, n))
    X = np.vstack((X, Z))
    y = np.r_[yy, s.batch(0.5 + Z) - y0]
    x, W, t, mu, v, z, c, decay = model(X * 1.0e3, y, j, k, n, W * 0.001, amp, ph, v)
    if not np.isfinite(x).all() or max(abs(x)) >= 500:
        raise UnreliableModel
    probe = np.random.default_rng(2036).uniform(-0.035, 0.035, (4, n))
    wave = 1.0e3 * probe @ W
    phase = mu * np.sum(np.cos(wave + t) - np.cos(t), axis=1)
    background = decay * (la.norm(z) - la.norm(wave + z, axis=1))
    predicted = y0 - v * np.expm1(phase) - c * np.expm1(background)
    value = s.batch(0.5 + probe)
    if not np.isfinite(value).all() or np.max(abs(value - predicted)) > 1.0e-6 * np.ptp(
        y
    ):
        raise UnreliableModel
    before = s.best
    return s.test(0.5 + 0.001 * x) < before
