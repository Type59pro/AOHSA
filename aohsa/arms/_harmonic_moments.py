"""Fit local frequencies with the same probes used to discover the groups.

The two curvature estimates share their observed first and second
differences with the fit. The phase increments use expm1 throughout
so the regression does not interpret truncation bias as a displacement.
"""

import numpy as np
import scipy.linalg as la

from .._search import UnreliableModel
from .._structure import joint
from ._harmonic import Fields
from ._paired_phase import locate


def data(s, n, step=0.0036, h=1.0e-5, seed=171, radius=1.0):
    # two adjacent probes sharing the same finite differences
    P = np.zeros((2, n))
    P[1] = np.random.default_rng(seed).uniform(-radius, radius, n)
    H = np.zeros((2, n, n))
    v = h * s.eye
    x = 0.5 + step * P
    y = s.batch(x)
    g = s.batch((x[:, None] + v).reshape(-1, n)).reshape(2, -1) - y[:, None]
    a = np.arange(n)
    H[:, a, a] = (
        s.batch((x[:, None] + 2 * v).reshape(-1, n)).reshape(2, -1) - y[:, None] - 2 * g
    )
    mask = np.ones(n, bool)
    G = []

    def link(p, i, j):
        return s.batch(x[p] + v[i] + v[j]) - y[p] - g[p, i] - g[p, j]

    while mask.any():
        i = np.flatnonzero(mask)[0]
        mask[i] = False
        j = np.flatnonzero(mask)
        if not len(j):
            raise UnreliableModel
        z = link(0, i, j)
        hit = abs(z) > max(1.0e-7 * max(abs(H[0, a, a])), abs(y[0]) * 1.0e-13)
        H[0, i, j] = H[0, j, i] = z
        if not 1 <= sum(hit) <= 17:
            raise UnreliableModel
        mask[j[hit]] = False
        G.append(np.r_[i, j[hit]])
    D = np.zeros((n, n))
    for k in G:
        for p in [0, 1]:
            ids = k[(1 - p) :]
            i, j = (
                ids[np.triu_indices(len(ids), 1)[0]],
                ids[np.triu_indices(len(ids), 1)[1]],
            )
            if len(i):
                H[p, i, j] = H[p, j, i] = link(p, i, j)
        try:
            D[np.ix_(k, k)] = joint(H[:, k[:, None], k], tolerance=0.05)
        except (np.linalg.LinAlgError, UnreliableModel):
            # A repeated generalized eigenvalue can mix two local directions.
            # Replace just the affected block using a fresh nearby probe.
            I = s.eye[k]
            d = len(k)
            q = 0.5 + step * (
                np.random.default_rng(seed + 53 + int(k[0])).uniform(-1.4, 1.4, d) @ I
            )
            yq = s.test(q)
            dq = s.batch(q + h * I) - yq
            l0, l1 = np.triu_indices(d)
            L = np.zeros((d, d))
            L[l1, l0] = L[l0, l1] = (
                s.batch(q + h * (I[l0] + I[l1])) - yq - dq[l0] - dq[l1]
            )
            D[np.ix_(k, k)] = joint(np.stack([H[0, k[:, None], k], L]), tolerance=0.04)
    return D, G, H / (h / step) ** 2, g / (h / step), P, h / step, y[0]


def init(s, D, cost, step):
    n = len(D)
    u = np.arange(-3.0, 4.0)
    X = np.vstack([a * s.eye for a in u if a])
    y = s.batch(0.5 + step * X @ D) - cost
    yy = np.insert(y.reshape(6, n).T, 3, 0.0, axis=1)
    z = np.diff(yy, n=3, axis=1)
    w = np.arccos(
        np.clip(
            ((z[:, :-2] + z[:, 2:]) * z[:, 1:-1]).sum(1)
            / (2 * (z[:, 1:-1] ** 2).sum(1)),
            -1.0,
            1.0,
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
        -1,
    )
    p = (np.linalg.pinv(A) @ yy[:, :, None])[:, :, 0].T
    return X, y, w, p


def block(ix, D, X, y, w, p, H, g, P, dh, s, cost, step, extras=1, seed=175, rounds=15):
    m = len(ix)
    V = D[np.ix_(ix, ix)]
    inv = la.inv(V)
    q = np.sum(abs(X[:, ix]), axis=1) > 0
    U = X[q][:, ix] @ V
    Y = y[q]
    if extras:
        E = np.random.default_rng(seed).normal(size=(extras * m, m)) * (
            2.2 / np.sqrt(m)
        )
        Z = np.full((len(E), s.n), 0.5)
        Z[:, ix] += step * E
        U = np.vstack([U, E])
        Y = np.r_[Y, s.batch(Z) - cost]
    B = np.column_stack([U, 0.5 * np.sum(U * U, axis=1)])
    c = np.median(2 * p[2] / np.sum(D**2, axis=1))
    coef = np.r_[inv @ p[1, ix], c, p[3, ix], p[4, ix]]
    W = inv @ np.diag(w[ix])
    i, j = np.triu_indices(m)
    R = P[:, ix]
    T = H[:, ix[:, None], ix][:, i, j]
    gr = g[:, ix]
    eye = np.eye(m)

    def build(coef, W, jac):
        ph = U @ W
        a = coef[-2 * m : -m]
        b = coef[-m:]
        L = np.column_stack([B, np.cos(ph) - 1.0, np.sin(ph)])
        er = [Y - L @ coef]
        F = np.cos(ph) * b - np.sin(ph) * a
        J = (
            [np.column_stack([L, (U[:, :, None] * F[:, None, :]).reshape(len(U), -1)])]
            if jac
            else []
        )
        Z = a - 1j * b
        d = np.expm1(1j * dh * W) / dh
        dd = 1j * (1.0 + dh * d)
        I = np.eye(m)
        for k, r in enumerate(R):
            A = np.exp(1j * r @ W)
            C = A * Z
            K = d * A
            err = gr[k] - (coef[:m] + (r + 0.5 * dh) * coef[m] + (d @ C).real)
            er.append(err)
            if jac:
                Wg = (
                    1j * r[None, :, None] * (d * C)[:, None, :]
                    + I[:, :, None] * (dd * C)[:, None, :]
                )
                J.append(
                    np.column_stack(
                        [I, r + 0.5 * dh, K.real, K.imag, Wg.reshape(m, -1).real]
                    )
                )
            Q = d[i] * d[j]
            K = Q * A
            er.append(T[k] - ((i == j) * coef[m] + (Q @ C).real))
            if jac:
                Wh = (
                    1j * r[None, :, None] * (Q * C)[:, None, :]
                    + I[i, :, None] * (dd[i] * d[j] * C)[:, None, :]
                    + I[j, :, None] * (dd[j] * d[i] * C)[:, None, :]
                )
                J.append(
                    np.column_stack(
                        [
                            np.zeros((len(i), m)),
                            i == j,
                            K.real,
                            K.imag,
                            Wh.reshape(len(i), -1).real,
                        ]
                    )
                )
        return np.concatenate(er), np.vstack(J) if jac else None

    for it in range(rounds):
        er, J = build(coef, W, True)
        err = max(abs(er))
        if err < 1.0e-9:
            break
        change = la.lstsq(J, er, lapack_driver="gelsy")[0]
        if not np.isfinite(change).all():
            raise UnreliableModel
        a0 = er @ er
        for j0 in range(7):
            Z = coef + change[: len(coef)]
            B0 = W + change[len(coef) :].reshape(m, m)
            e, _ = build(Z, B0, False)
            if e @ e < a0:
                W = B0
                coef = Z
                break
            change *= 0.5
        else:
            break
        if e @ e > 0.999999 * a0:
            break
    return W, coef, err


def recover(s, h=3.5e-05, step=0.0036, extras=2, radius=1.6, seed=171):
    n = s.n
    D, G, H, g, P, dh, y0 = data(s, n, step, h, seed, radius)
    X, y, w, p = init(s, D, y0, step)
    W = np.zeros_like(D)
    cost = []
    f = np.zeros(n)
    a = f.copy()
    b = f.copy()
    Q = f.copy()
    for k in G:
        m = len(k)
        L, C, err = block(k, D, X, y, w, p, H, g, P, dh, s, y0, step, extras)

        cost.append(err)
        W[np.ix_(k, k)] = L / step
        f[k] = C[:m] / step
        Q[k] = C[m] / step**2
        a[k] = C[-2 * m : -m]
        b[k] = C[-m:]
    if (
        not min(Q) > 0
        or max(cost) > 1.0e-6 * np.median(np.hypot(a, b))
        or np.ptp(Q) > 0.002 * max(Q)
    ):
        return
    M = Fields(f, np.eye(n) * np.median(Q), W, a, b)
    probe = np.random.default_rng(seed + 11).uniform(-step, step, (5, n))
    if np.max(abs(s.batch(0.5 + probe) - y0 - M.val(probe))) > 1.0e-5 * np.median(
        np.hypot(a, b)
    ):
        return
    centers = locate(M, G)
    old = s.best
    for _, x in centers:
        if max(abs(x)) < 0.5:
            s.test(0.5 + x)
    return s.best < old
