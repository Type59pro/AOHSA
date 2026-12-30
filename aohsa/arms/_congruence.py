"""Separate overlapping additive subspaces by simultaneous congruence.

Use metered probes only. If directional variation differs substantially at
higher orders, several sampled Hessians can reveal distinct additive terms.
Use the null space of H_i P - P.T H_i to propose their invariant subspaces,
then refine the primal and dual frames by mixed directional differences.
"""

from itertools import combinations_with_replacement

import numpy as np
import scipy.linalg as la
from scipy.sparse.csgraph import connected_components

from .._local import curvature
from .._search import UnreliableModel
from ._cusp import refine
from ._latent import curve
from ._polynomial import _coefficients, _frame, offer
from ._reflection import vector
from ._symmetry import _recover


def heterogeneous(s):
    if not (16 <= s.n <= 36 and s.remaining >= 14 * s.n * (s.n + 1) + 8400):
        return False
    h = 0.00083
    t = np.arange(-4.0, 5.0) * h
    v = s.test(np.full(s.n, 0.5))
    y = s.batch((0.5 + t[t != 0, None] * s.eye[:, None, :]).reshape(-1, s.n)).reshape(
        s.n, -1
    )
    y = np.insert(y, 4, v, axis=1)
    z = np.array([np.linalg.norm(np.diff(y, k, axis=1), axis=1) for k in [1, 2, 4, 6]])
    if np.median(z[0]) <= 0 or not np.isfinite(z).all():
        return False
    z = np.log10(np.maximum(1.0e-16, z / np.median(z[0])))
    lo, med, hi = np.quantile(z, [0.12, 0.5, 0.88], axis=1)
    width = hi - lo
    return (
        width[0] < 1.7
        and width[1] > 1.2
        and width[2] > 2.35
        and width[3] > 2
        and -6.5 < med[2] < -3.5
        and -9.5 < med[3] < -5
    )


def measure(s, k=6, h=6.8e-05, seed=577, span=0.24, extra=6, threshold=0.00059):
    rng = np.random.default_rng(seed)
    n = s.n
    H = []
    errs = []
    for i in range(k + extra):
        x = 0.5 + rng.uniform(-span, span, n)
        # Screen for stencil crossings before building a full matrix.
        D = np.random.default_rng(513 + i).choice([-1.0, 1.0], (16, n)) / 2
        t = np.array([1.0, -1.0, 2.0, -2.0])[:, None, None]
        y = s.batch((x + t * h * D).reshape(-1, n)).reshape(4, -1) - s.test(x)
        u, v = y[0] + y[1], (y[2] + y[3]) / 4
        if la.norm(u - v) > threshold * la.norm(u) and i - len(H) < extra:
            continue
        A = curvature(s, x, h)[0]
        B = curvature(s, x, h * 2)[0]
        err = la.norm(A - B) / la.norm(A)
        errs.append(err)
        H.append((4 * A - B) / 3)
        if len(H) >= k + 2 or sum(e < threshold for e in errs) >= k:
            break
    # Discard a contaminated anchor if keeping the full set would
    # include a stencil that straddles a non-smooth transition.
    order = np.argsort(errs)[:k]
    if len(order) > 6 and errs[order[-1]] > threshold:
        order = order[:-1]
    return np.array(H)[np.sort(order)]


def commute(H, number=28, precond=0):
    n = len(H[0])
    if precond:
        L = H.reshape(-1, n)
        v, U = np.linalg.eigh(L.T @ L)
        S = (U * np.maximum(v, v[-1] * 1.0e-12) ** (-0.25 * precond)) @ U.T
        G = S @ H @ S
    else:
        G = H
        S = np.eye(n)
    G = G / np.linalg.norm(G, axis=(1, 2))[:, None, None]
    i, j = np.triu_indices(n, 1)
    Y = (
        G[:, i, :, None] * np.eye(n)[j, None, :]
        - G[:, j, :, None] * np.eye(n)[i, None, :]
    )
    Y = Y.reshape(-1, n * n)
    _lam, L = la.eigh(Y.T @ Y, subset_by_index=(0, number - 1))
    loss = np.linalg.norm(Y @ L, axis=0)
    M = L.T.reshape(number, n, n)
    return loss, M, S


def bases(M, S, k, seed=572):
    rng = np.random.default_rng(seed)
    R = np.tensordot(rng.normal(size=k), M[:k], axes=1)
    l, V = la.eig(R)
    I = np.argsort(l.real)
    return l[I], S @ V[:, I]


def identify(H, k=0, p=0.76, seed=992):
    n = len(H[0])
    loss, M, S = commute(H, n, p)
    if not k:
        ratios = loss[1:] / np.maximum(1.0e-18, loss[:-1])
        k = np.argmax(ratios[6:]) + 7
    if k < 4 or k > n - 2 or loss[k - 1] > 1.0e-4:
        raise UnreliableModel
    _lam, V = bases(M, S, k, seed)
    Z = np.linalg.solve(S, V)
    pred = np.einsum("ki,lik->kl", np.linalg.inv(Z), M[:k] @ Z).real
    dist = la.norm(pred[:, None, :] - pred, axis=2)
    ng, labels = connected_components(dist < 0.12)
    groups = []
    for i in range(ng):
        B = V[:, labels == i]
        U, _a, _ = la.svd(np.column_stack([B.real, B.imag]), full_matrices=False)
        groups.append(U[:, : B.shape[1]])
    groups = sorted(groups, key=lambda A: -len(A.T))
    return groups


def activity(s, groups, h=0.000041):
    rng = np.random.default_rng(223)
    X = 0.5 + rng.uniform(-0.23, 0.23, (15, s.n))
    L = []
    for U in groups:
        v = np.sum(U, axis=1)
        Y = s.batch(
            (X[:, None, :] + np.arange(-4, 5)[:, None] * v * h).reshape(-1, s.n)
        ).reshape(len(X), 9)
        z = np.array(
            [np.median(la.norm(np.diff(Y, k, axis=1), axis=1)) for k in (1, 2, 3, 4, 5)]
        )
        L.append(np.log10(np.maximum(z, 1.0e-28)))
    return np.array(L)


def correct(s, groups, seed=1219, hs=0.17, again=True):
    rng = np.random.default_rng(seed)
    n = s.n
    Q = np.column_stack(groups)
    sizes = [v.shape[1] for v in groups]
    labels = np.repeat(np.arange(len(groups)), sizes)
    V = np.zeros_like(Q)
    for i, k in enumerate(sizes):
        ids = np.flatnonzero(labels == i)
        V[ids] = np.linalg.qr(rng.normal(size=(k, k)))[0] @ Q[:, ids].T
    V *= rng.uniform(0.108, 0.236, (n, 1))
    X = np.full(n, 0.5)
    Z = np.column_stack([s.batch(X + V), s.batch(X - V)]).sum(axis=1)
    v0 = s.test(X)
    U = s.batch(X + hs * Q.T)
    C = np.zeros((n, n))
    i, j = np.where(labels[:, None] != labels)
    C[i, j] = (
        s.batch(X + V[i] + hs * Q.T[j])
        + s.batch(X - V[i] + hs * Q.T[j])
        - 2 * U[j]
        - (Z[i] - 2 * v0)
    ) / hs
    i, j = np.where(labels[:, None] == labels)
    h = 4.0e-6
    R = np.vstack([X + V[i], X - V[i], np.tile(X, (n, 1))])
    L = np.vstack([Q.T[j], Q.T[j], Q.T])
    G = (s.batch(R + h * L) - s.batch(R - h * L)) / (2 * h)
    a = len(i)
    C[i, j] = G[:a] + G[a : 2 * a] - 2 * G[2 * a :][j]
    W = np.zeros_like(C)
    for i, k in enumerate(sizes):
        ids = np.flatnonzero(labels == i)
        H = C[ids[:, None], ids]
        W[ids] = np.linalg.solve(H, C[ids])
    # A large mixing correction indicates a spurious split. Reject
    # the frame before fitting high-degree components to its slices.
    if np.max(abs(W - s.eye)) > 0.03:
        return None
    R = Q @ np.linalg.inv(W)

    revised = [np.linalg.qr(R[:, labels == i])[0] for i in range(len(groups))]
    if again and s.remaining > 10400 and np.max(abs(W - s.eye)) > 5.0e-5:
        return correct(s, revised, seed=1241, again=False)
    return revised


def basis(s):
    H = measure(s)
    groups = identify(H)
    sizes = [len(g.T) for g in groups]
    if sum(k > 1 for k in sizes) != 3 or min(sizes) != 1 or max(sizes) > 15:
        raise UnreliableModel
    count = len(groups)
    groups = correct(s, groups)
    if groups is None and s.remaining > 9000:
        groups = identify(H, k=count - 1)
        if sum(g.shape[1] > 1 for g in groups) != 3:
            raise UnreliableModel
        groups = correct(s, groups)
    if groups is None:
        raise UnreliableModel
    main = [U for U in groups if U.shape[1] > 1]

    rest = [U for U in groups if U.shape[1] == 1]
    A = activity(s, main)
    i = np.argmax(A[:, 0])
    L = main.pop(i)
    j = np.argmax(np.delete(A[:, 2], i))
    E = main.pop(j)
    H = main[0]
    if H.shape[1] > 8 or not 4 <= E.shape[1] <= 11:
        raise UnreliableModel
    Q = np.column_stack([L, E, H, *rest])
    return Q, [
        slice(0, L.shape[1]),
        slice(L.shape[1], L.shape[1] + E.shape[1]),
        slice(L.shape[1] + E.shape[1], s.n - len(rest)),
        slice(s.n - len(rest), s.n),
    ]


def scalar(s, Q, b):
    Z = np.linalg.inv(Q)
    return np.array(
        [curve(s, Q[:, j], Z[j], grid=90, keep=5, wide=True) for j in np.arange(s.n)[b]]
    )


class Slice:
    def __init__(self, s, U, c, scale=1.0):
        self.s = s
        self.U = U * scale
        self.c = c
        self.n = U.shape[1]
        self.eye = np.eye(self.n)
        self.best = np.inf
        self.x = np.full(self.n, 0.5)
        self.reflections = True

    def call(self, x):
        p = self.c + (x - 0.5) @ self.U.T
        y = self.s.test(p)
        if y < self.best:
            self.best = y
            self.x = x.copy()
        return y

    def test(self, x):
        return self.call(x)

    def batch(self, X):
        v = self.c + (X - 0.5) @ self.U.T
        return self.s.batch(v)

    @property
    def remaining(self):
        return self.s.remaining


def polynomial(s, U):
    f = Slice(s, U, np.full(s.n, 0.5), 0.54)
    n = f.n
    z = np.full(n, 0.5)
    y = f.test(z)
    d = np.cos(1.9 * np.arange(n))
    R = _frame(f, z, d)
    h = 0.216
    coeff = _coefficients(f, z, y, h * R.T)
    l, H, C, r = coeff
    checks = [(v, f.test(z + v)) for v in [0.4 * d, 0.3 * np.sin(2.4 * np.arange(n))]]
    scores = []

    def record(x):
        m = (x - 0.5) @ np.linalg.inv(R.T) / h
        v = m @ l + m @ H @ m + (m * m) @ (C @ m + r * m * m)
        scores.append((v, x.copy()))
        return f.call(x)

    f.test = record
    offer(f, R, y, h, coeff, 10.0 * max(abs(l)), checks)
    if not scores:
        raise UnreliableModel
    _v, x = min(scores, key=lambda r: r[0])
    return (x - 0.5) * 0.54


def design(D, order):
    n = D.shape[1]
    mats = [np.ones((len(D), 1)), D]
    for k in range(2, order + 1):
        ids = np.array(list(combinations_with_replacement(range(n), k)))
        mats.append(np.prod(D[:, ids], axis=2))
    return np.concatenate(mats, axis=1)


def Qvertex(v, n):
    H = np.zeros((n, n))
    H[np.triu_indices(n)] = v[n + 1 :]
    H += H.T
    x = -np.linalg.solve(H, v[1 : n + 1])
    return x, 0.5 * H


def sampleC(s, U, base, seed=129, qty=440, amp=0.53):
    n = U.shape[1]
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(qty, n))
    X /= np.max(abs(X), axis=1)[:, None]
    X *= rng.uniform(0.26, 1.0, (qty, 1))
    T = X @ U.T
    rho = np.where(T > 0, 1 - base, base) / np.maximum(1.0e-16, abs(T))
    X *= np.minimum(amp, 0.992 * np.min(rho, axis=1))[:, None]
    y = s.batch(base + X @ U.T)
    return X, y


def lifted(X, y):
    # Exclude the lowest samples near possible branch crossings before
    # lifting (y-q)^2 to a polynomial of degree four.
    take = np.argsort(y)[len(y) // 5 :]
    X, y = X[take], y[take]
    n = X.shape[1]
    center = y.mean()
    scale = np.std(y)
    t = (y - center) / scale
    Q = design(X, 2)
    Z = design(X, 4)
    A = np.column_stack([(2 * t)[:, None] * Q, Z])
    v, _, rank, _sv = np.linalg.lstsq(A, t * t, rcond=1.0e-13)
    p = v[: Q.shape[1]] * scale
    p[0] += center
    z, H = Qvertex(p, n)
    if rank < A.shape[1] or la.norm(A @ v - t * t) > 1.0e-5 or la.eigvalsh(H)[0] <= 0:
        raise UnreliableModel
    return z


def data(s, U, base, seed=101, k=15, amp=0.19, h=0.000057):
    q = Slice(s, U, base)
    n = q.n
    rng = np.random.default_rng(seed)
    X = 0.5 + amp * rng.uniform(-1, 1, (k, n))
    H = np.array([curvature(q, x, h)[0] for x in X])
    H = (4 * H - np.array([curvature(q, x, h * 2)[0] for x in X])) / 3
    return q, H


def sharp(s, cycles=2):
    for k in range(cycles):
        x, v = s.x.copy(), s.best
        h = 3e-5 / 20**k
        j = np.argmax(s.batch(x + h * s.eye) + s.batch(x - h * s.eye) - 2 * v)
        lo, hi = -h, h
        d = s.eye[j]
        # the intersection of two branches can be much sharper than the underlying trend
        a = 0.3819660112501051
        left = lo + a * (hi - lo)
        right = hi - a * (hi - lo)
        vl, vr = s.batch([x + left * d, x + right * d])
        for _ in range(60):
            if vl > vr:
                lo = left
                left, vl = right, vr
                right = hi - a * (hi - lo)
                vr = s.test(x + right * d)
            else:
                hi = right
                right, vr = left, vl
                left = lo + a * (hi - lo)
                vl = s.test(x + left * d)
            if hi - lo < 5e-17:
                break
        refine(s)


def arc(s, U, base, seed=101, k=15, h=0.000067, npts=16):
    f, H = data(s, U, base, seed, k, 0.19, h)
    D = _recover(H, 16)
    if D is None:
        raise UnreliableModel
    V = vector(f, D, H, npts)
    f = Slice(s, U, base)
    f.test(V)
    for step_size in [0.000019, 0.000003, 0.0000007]:
        H, g, x, _v = curvature(f, f.x, step_size)
        step = np.linalg.solve(H, g)
        if max(abs(step)) > 0.003:
            break
        f.test(x - step)
    return f.x - 0.5


def foothold(s):
    """Scan the directions of greatest local curvature while the basin is reliable."""
    from .._local import bfgs, line
    from ._scatter import stencil

    h = 0.003
    x = np.clip(s.x, 2 * h, 1 - 2 * h)
    H = stencil(s, x, h)
    _, U = np.linalg.eigh(H)
    for u in U.T[::-1][: max(4, round(0.54 * s.n))]:
        line(s, s.x, s.best, u, grid=46, steps=4, keep=1)
    s.attempt(s.remaining, bfgs, economical=True, working_set=True, diagonal=0.06)


def separate(s):
    if s.remaining > 22 * s.n * (s.n + 1) + 4800:
        s.attempt(65 * s.n, foothold)
    old = s.best
    Q, S = basis(s)
    z = np.zeros(s.n)
    z[S[3]] = scalar(s, Q, S[3])
    z[S[0]] = polynomial(s, Q[:, S[0]])
    base = 0.5 + Q @ z
    if np.max(abs(base - 0.5)) > 0.499:
        raise UnreliableModel
    X, y = sampleC(s, Q[:, S[2]], base)
    z[S[2]] = lifted(X, y)
    z[S[1]] = arc(s, Q[:, S[1]], np.full(s.n, 0.5))
    y = s.test(0.5 + Q @ z)
    if y < old:
        sharp(s)
        return True
    return False
