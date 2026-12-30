"""Recover phase-compatible centers in an oscillatory field with two basins."""

import numpy as np
import scipy.linalg as la

from .._search import UnreliableModel
from ._harmonic import Fields
from ._scatter import sparse_frame


def pairs(s, D, G, step=0.0036):
    n = len(D)
    u = np.arange(-3.0, 4.0)
    R = np.tile(u[u != 0], n)
    E = np.repeat(np.eye(n), 6, axis=0) * R[:, None] * step
    b = np.array([(i, j) for g in G for i in g for j in g if i != j])
    T = step * (2.0 * s.eye[b[:, 0]] - 1.7 * s.eye[b[:, 1]])
    X = np.vstack([E, T])
    y0 = s.test(np.full(n, 0.5))
    y = s.batch(0.5 + X @ D) - y0
    yy = np.insert(y[: 6 * n].reshape(n, -1), 3, 0.0, axis=1)
    z = np.diff(yy, n=3, axis=1)
    w = np.arccos(
        np.clip(
            ((z[:, :-2] + z[:, 2:]) * z[:, 1:-1]).sum(1)
            / (2 * (z[:, 1:-1] ** 2).sum(1)),
            -1,
            1,
        )
    )
    phi = w[:, None] * u
    A = np.stack(
        [
            np.ones_like(yy),
            np.tile(u, (n, 1)),
            np.tile(u * u, (n, 1)),
            np.cos(phi),
            np.sin(phi),
        ],
        axis=-1,
    )
    p = (np.linalg.pinv(A) @ yy[:, :, None])[:, :, 0].T
    c = np.median(2 * p[2]) / step**2
    gram = D @ D.T
    H = np.zeros((n, n))
    g = np.zeros(n)
    a = np.zeros(n)
    k = np.zeros(n)
    errors = []
    for ix in G:
        m = len(ix)
        rows = np.sum(abs(X[:, ix]), axis=1) > 0
        U = X[rows][:, ix] / step
        S = y[rows]
        G0 = gram[np.ix_(ix, ix)]
        Q = 0.5 * np.sum(U * (U @ G0), axis=1, keepdims=True)
        B = np.column_stack((U, Q))
        coef = np.r_[p[1, ix], c * step**2, p[3, ix], p[4, ix]]
        W = np.diag(w[ix])
        for it in range(9):
            M = U @ W
            A = np.column_stack((B, np.cos(M) - 1.0, np.sin(M)))
            err = S - A @ coef
            if np.max(abs(err)) < 1.0e-11:
                break
            ds = -np.sin(M) * coef[-2 * m : -m] + np.cos(M) * coef[-m:]
            J = np.column_stack(
                (A, (U[:, :, None] * ds[:, None, :]).reshape(len(U), -1))
            )
            change = la.lstsq(J, err, lapack_driver="gelsy")[0]
            W += change[len(coef) :].reshape(m, m)
            coef += change[: len(coef)]
        if not np.isfinite(coef).all():
            raise UnreliableModel
        g[ix] = coef[:m] / step
        H[np.ix_(ix, ix)] = W / step
        a[ix] = coef[-2 * m : -m]
        k[ix] = coef[-m:]
        p[2, ix] = 0.5 * coef[m]
        errors.append(abs(err).max())
    c = np.median(2 * p[2]) / step**2
    if min(p[2]) <= 0 or np.ptp(p[2]) > 1.0e-5 * max(p[2]) or not np.isfinite(H).all():
        raise UnreliableModel
    return Fields(la.solve(D, g), np.eye(n) * c, la.solve(D, H), a, k), max(errors), y0


def signs(n):
    return 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1


def locate(M, groups):
    """Find a shared offset magnitude with a sign per coordinate.

    Enumerate the admissible translations of the smallest group, then
    check each proposed distance separately on every remaining group.
    """
    groups = sorted(groups, key=len)
    x = M.center()
    phi = np.arctan2(-M.b, -M.a) - x @ M.W

    def trial(j, ds=None, tol=5.0e-4):
        z = signs(len(j))
        v = z @ M.W[np.ix_(j, j)]
        p = phi[j]
        if ds is None:
            out = []
            for u in v:
                k = abs(u).argmax()
                if abs(u[k]) < 0.1:
                    raise UnreliableModel
                h = (p[k] + 2 * np.pi * np.arange(-170, 171)) / u[k]
                h = h[(h >= 0) & (h <= 1)]
                d = h[:, None] * u - p
                e = d - 2 * np.pi * np.rint(d / (2 * np.pi))
                good = h[np.max(abs(e), axis=1) < tol]
                if len(good):
                    out.extend(good)
            if len(out) > 32:
                raise UnreliableModel
            return np.unique(np.round(out, 7))
        L = ds * v - p
        err = np.max(abs(L - 2 * np.pi * np.rint(L / (2 * np.pi))), axis=1)
        return err.min(), z[err.argmin()]

    options = trial(groups[0])
    locs = []
    for t in options:
        y = x.copy()
        for g in groups:
            e, z = trial(g, t)
            if e > 0.002:
                break
            y[g] += t * z
        else:
            locs.append((t, M.snap(y)))
    return locs


def shifted(s):
    n = s.n
    k = int(np.ceil(1.5 * np.sqrt(n))) if n > 16 else 4
    t = np.linspace(-0.47, 0.47, 4 * k + 9)
    y = s.batch(0.5 + t[:, None] * s.eye[0])
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        return
    z = np.diff(y, n=3) / np.ptp(y)
    if max(abs(z)) < 0.012:
        return
    L = np.lib.stride_tricks.sliding_window_view(z, 2 * k + 1)
    L = L[:, : k + 1] + L[:, ::-1][:, : k + 1]
    sv = np.linalg.svd(L, compute_uv=False)
    if sv[-1] > 1.5e-11 * sv[0]:
        return
    D, G = sparse_frame(s, h=4.0e-6, num=2 if n <= 16 else 3)
    if max(map(len, G)) > 15 or min(map(len, G)) > 8:
        return
    M, e, y0 = pairs(s, D, G)
    if not np.isfinite(e) or e > 1.0e-8 * np.ptp(y):
        return
    V = np.random.default_rng(7361).uniform(-0.011, 0.011, (4, n))
    if np.max(abs(s.batch(0.5 + V) - y0 - M.val(V))) > 1.0e-6 * np.ptp(y):
        return
    old = s.best
    for _, x in locate(M, G):
        if max(abs(x)) < 0.5:
            s.test(0.5 + x)
    return s.best < old
