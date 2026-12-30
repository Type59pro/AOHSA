"""Share probes between a quartic valley and a separate oscillation.

Each mixed observation is an ordinary objective call. Only contrasts
between matched observations remove the additive nuisance component.
Recheck both proposed minima on the black box before accepting a pair.
"""

import numpy as np
import scipy.linalg as la
from .._search import UnreliableModel
from . import _polynomial as pf
from ._isotropic import envelope


def recover(Y, h, p, j, k, tol=3.0e-5):
    n = len(p)

    # Aligned triplets at each site. A common additive term can differ
    # between sites because only the two contrasts are used here.
    def transform(T):
        A = T[1 : 1 + n]
        B = T[1 + n : 1 + 2 * n]
        H = np.diag(A + B - 2 * T[0])
        H[j, k] = H[k, j] = T[1 + 2 * n :] - A[j] - A[k] + T[0]
        return H

    L = transform(Y[2] + Y[0] - 2 * Y[1])
    r, R = la.eigh(L)
    V = R.T @ p / h
    if min(abs(V[1:])) < 1.0e-7:
        raise UnreliableModel
    U = np.r_[0.0, r[1:] / (24 * V[1:] ** 2)]
    if (
        not np.isfinite(U).all()
        or min(U[1:]) <= 0
        or abs(r[0]) > tol * r[1]
        or np.ptp(U[1:]) > tol * np.median(U[1:])
    ):
        raise UnreliableModel
    U[1:] = np.median(U[1:])
    U[0] = 0.0
    bias = 6.0 * ((R * R) * (U * V)) @ R.T
    np.fill_diagonal(bias, 0.0)
    B = R.T @ (transform(Y[2] - Y[0]) * 0.25 - bias - bias.T) @ R
    ids = np.where(abs(B[j, k]) > tol * max(abs(B[j, k])))[0]
    if len(ids) != n - 1:
        raise UnreliableModel
    Q = np.zeros((n, n))
    use = np.zeros((n, n), bool)
    use[j[ids], k[ids]] = True
    use |= use.T.copy()
    i = 0
    idx = [0]
    for row in range(n - 1):
        cols = np.flatnonzero(use[i])
        if len(cols) != 1:
            raise UnreliableModel
        a = cols[0]
        Q[a, i] = B[a, i] / V[a]
        use[i, a] = use[a, i] = False
        i = a
        idx.append(i)
    v = Q[idx[1:], idx[:-1]]
    if np.ptp(abs(v)) > tol * max(abs(v)):
        raise UnreliableModel
    Q = np.sign(Q) * np.median(abs(v))
    iv = np.arange(1, n)
    Q[iv, iv] = (np.diag(B)[1:] - (Q @ V)[1:]) / (3 * V[1:])
    return R[:, idx], Q[idx][:, idx], U[idx]


def basis(n, h=0.19, seed=952, span=0.268):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-span, span, n)
    j, k = np.triu_indices(n, 1)
    E = np.eye(n)
    X = h * np.vstack([np.zeros(n), E, -E, E[j] + E[k]])
    return X, p, j, k


def finish(s, H, p, step, gap):
    n = s.n
    d, R = np.linalg.eigh(H)
    D = R.T

    u = step * D
    i, j = np.where(np.triu(abs(d[:, None] - d) < gap * max(abs(d)), 1))
    y = s.test(p)
    use = np.unique(np.r_[i, j])
    w = np.zeros(n)
    v = np.zeros(n)
    if not len(use):
        return envelope(s, D, d)
    v[use] = s.batch(p + u[use]) - y
    w[use] = s.batch(p + 2 * u[use]) - y - 2 * v[use]
    a = s.batch(p + u[i] + u[j]) - y - v[i] - v[j]
    B = np.diag(w)
    B[i, j] = B[j, i] = a
    A = np.diag(d)
    # Joint rotations reduce the cross response on both probes.
    for k in range(4):
        r = B.diagonal()[i] - B.diagonal()[j]
        h = (A.diagonal()[i] - A.diagonal()[j]) * step * step
        ratio = (B[i, j] * r + step * step * A[i, j] * h) / (r * r + h * h + 1.0e-24)
        J = np.eye(n)
        J[i, j] = ratio * 0.5
        J[j, i] = -ratio * 0.5
        Q = np.linalg.solve(J.T, J)
        D = Q @ D
        A = Q @ A @ Q.T
        B = Q @ B @ Q.T
    return envelope(s, D, d)


def polyfit(s, W, Y, h, R, C, U, num=105, seed=718, cycles=1):
    n = len(R)
    F = R.copy()
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.39, 0.39, (num, n))
    y = s.test(np.full(n, 0.5))
    v = s.batch(0.5 + X) - y
    D = np.r_[np.zeros(3 * n - 1), np.diag(C)[1:], np.diag(C, -1), U[1:]]
    XX = np.vstack([*W, X])
    i, j = np.triu_indices(n, 1)

    def terms(D):
        l, d, b, e, f, a = np.split(D, [n, 2 * n, 3 * n - 1, 4 * n - 2, 5 * n - 3])
        return (
            l,
            np.diag(d) + 0.5 * (np.diag(b, 1) + np.diag(b, -1)),
            np.diag(np.r_[0.0, e]) + np.diag(f, -1),
            np.r_[0.0, a],
        )

    m = len(W[0])

    def contrasts(P):
        return np.concatenate(
            [P[:m] - P[m : 2 * m], P[2 * m : 3 * m] - P[m : 2 * m], P[3 * m :]], axis=0
        )

    rhs = np.r_[Y[0] - Y[1], Y[2] - Y[1], v]
    # The first differences also constrain the low-order coefficients.
    Z = XX @ R / h
    A = Z * Z
    low = contrasts(np.column_stack([Z, A, Z[:, 1:] * Z[:, :-1]]))
    resid = rhs - contrasts(np.sum(A * (A * U + Z @ C.T), axis=1))
    D[: 3 * n - 1] = la.lstsq(low, resid)[0]
    for r in range(cycles + 1):
        Z = XX @ F / h
        A = Z * Z
        B = np.column_stack(
            [
                Z,
                A,
                Z[:, 1:] * Z[:, :-1],
                (A * Z)[:, 1:],
                A[:, 1:] * Z[:, :-1],
                A[:, 1:] ** 2,
            ]
        )
        yhat = B @ D
        err = rhs - contrasts(yhat)
        if r == cycles:
            break
        lin, M, T, b = terms(D)
        G = lin + 2 * Z @ M + 2 * Z * (Z @ T.T + 2 * A * b) + A @ T
        J = Z[:, i] * G[:, j] - Z[:, j] * G[:, i]
        P = contrasts(np.column_stack([B, J]))
        h1 = la.norm(P, axis=0)
        if min(h1) <= 0:
            raise UnreliableModel
        step = la.lstsq(P / h1, err, lapack_driver="gelsy")[0] / h1
        D = D + step[: len(D)]
        H = np.zeros((n, n))
        H[i, j] = 0.5 * step[len(D) :]
        F = F @ la.solve(np.eye(n) - H + H.T, np.eye(n) + H - H.T)
    return F, terms(D), max(abs(err)), y, np.ptp(v), Y[1] - yhat[m : 2 * m]


def mixed(
    s,
    ii,
    jj,
    cycles=1,
    ss=147,
    reverse=0,
    step=3e-06,
    wd=0.024,
    nsamp=89,
    seed=138,
    h=0.205,
    span=0.275,
):
    n, m = len(ii), len(jj)
    X, p, i, j = basis(n, h, seed, span)
    kh = len(X)
    r, t = np.triu_indices(m)
    # Place independent probes of a second block alongside three
    # aligned samples. Eliminate the common variation by contrasts.
    z = 0.5 + np.random.default_rng(ss).uniform(-0.16, 0.16, m)
    L = np.eye(m) * step
    Y0 = np.vstack([np.zeros(m), L, L[r] + L[t]])
    if kh > len(Y0):
        raise UnreliableModel
    perm = np.arange(len(Y0))
    if not reverse:
        perm = perm[::-1]
    W = [X - p, X, X + p]
    P = np.tile(s.x, (3 * kh, 1))
    P[:, ii] = 0.5 + np.vstack(W)
    P[:, jj] = z + np.tile(Y0[perm[:kh]], (3, 1))
    obs = s.batch(P).reshape(3, -1)
    R, C, U = recover(obs, h, p, i, j, tol=0.001)
    flat = s.x.copy()
    flat[jj] = z
    u = s.section(ii, flat, s.remaining)
    R, c, e, y, spread, vals = polyfit(u, W, obs, h, R, C, U, nsamp, cycles=cycles)
    if not e < 1.0e-9 * spread:
        raise UnreliableModel
    u.reflections = True
    if not pf.offer(u, R, y, h, c, spread, []):
        raise UnreliableModel
    flat[ii] = u.x
    best = s.x.copy()
    best[ii] = u.x
    # Align to the first measured common point. Only differences matter.
    tgt = np.empty(len(Y0))
    tgt[perm[:kh]] = vals
    raw = s.section(jj, flat, s.remaining)
    ids = perm[kh:]
    if len(ids):
        tgt[ids] = raw.batch(z + Y0[ids]) + tgt[perm[0]] - raw.test(z + Y0[perm[0]])
    A = np.zeros((m, m))
    A[r, t] = A[t, r] = (tgt[m + 1 :] - tgt[1 + r] - tgt[1 + t] + tgt[0]) / step**2
    q = s.section(jj, best, s.remaining)
    p = 0.5 + np.random.default_rng(ss).uniform(-0.16, 0.16, (2, m))[1]
    if not finish(q, A, p, step, wd):
        return False
    # Check for an adjacent carrier trough with a nonzero envelope slope.
    off = np.random.default_rng(261).uniform(-0.008, 0.008, (3, m))
    probe = q.batch(q.x + np.vstack([off, -off])).reshape(2, -1)
    if max(abs(probe[0] - probe[1])) > 2.0e-6 * np.ptp(probe):
        return False
    return True


def extra(s, rest):
    from ._fractional import find

    b = rest[0]
    first = s.section(b, s.x, 8)
    signal = first.batch(
        0.5 + np.linspace(-0.37, 0.37, 6)[:, None] * np.cos(2.491 * np.arange(first.n))
    )
    e = np.diff(signal, n=4)
    if not (
        np.ptp(e) < 1.0e-9 * np.ptp(signal) and abs(e[0]) > 1.0e-6 * np.ptp(signal)
    ):
        return
    for j in np.argsort(list(map(len, rest[1:]))):
        r = rest[1 + j]
        u = rest[2 - j]
        if len(u) < len(b):
            continue
        q = s.section(r, s.x, min(s.remaining, 60 * len(r) + 54))
        q.isotropic = True
        q.small_radial = 0
        m = q.attempt(q.remaining, find, short=True)
        if m == 2:
            return s.attempt(
                s.remaining, mixed, b, u, step=12e-6, wd=0.06, nsamp=92, seed=138
            )
