"""Recover reflection centers of external interactions between sparse groups."""

import itertools

import numpy as np
from scipy.optimize import least_squares

from .._local import bfgs, curvature
from .._search import UnreliableModel
from .._structure import joint
from ._reflection import stencils


def partition(s, seed=947, threshold=3.0e-10, lo=0.006, hi=0.065):
    n = s.n
    rng = np.random.default_rng(seed)
    P = rng.uniform(0.27, 0.73, n)
    h = rng.choice([-1.0, 1.0], n) * rng.uniform(lo, hi, n)
    memo = {}

    def get(*ids):
        k = tuple(sorted(ids))
        if k not in memo:
            y = P.copy()
            y[list(k)] += h[list(k)]
            memo[k] = s.test(y)
        return memo[k]

    y = get()
    A = np.array([get(i) - y for i in range(n)])
    sc = np.max(abs(A))
    tol = max(threshold * sc, np.finfo(float).eps * abs(y) * 48)

    def pair(i, j):
        return get(i, j) - y - A[i] - A[j]

    def linked(i, j, k):
        z = (
            get(i, j, k)
            - get(i, j)
            - get(i, k)
            - get(j, k)
            + A[i]
            + A[j]
            + A[k]
            + 2 * y
        )
        return abs(z) > tol

    R = list(rng.permutation(n))
    groups = []
    for i in R[:8]:
        J = [j for j in R if j != i and abs(pair(i, j)) > tol]
        for j in rng.permutation(J)[:5]:
            U = [k for k in J if j == k or linked(i, j, k)]
            if len(U) == n - 1 and len(memo) > 10 * n:
                # Repeatedly dense triples do not support a cheap partition.
                raise UnreliableModel
            if len(U) == len(J):
                continue
            V = [k for k in J if k not in U]
            w = V[0]
            I = [i] + [k for k in U if linked(i, w, k)]
            K = [k for k in U if k not in I]
            if len(I) < 2 or len(K) < 2:
                continue
            groups = [np.sort(I), np.sort(K)]
            break
        if groups:
            break
    if not groups:
        raise UnreliableModel
    R = [i for i in R if i not in groups[0] and i not in groups[1]]
    queue = [g[0] for g in groups]
    while R:
        for i in queue:
            J = [j for j in R if abs(pair(i, j)) > tol]
            if not J:
                continue
            j = J[0]
            K = [k for k in J if j == k or linked(i, j, k)]
            groups.append(np.sort(K))
            R = [k for k in R if k not in K]
            queue.append(j)
            break
        else:
            raise UnreliableModel
    return groups


def refined(s, x, h):
    H = curvature(s, x, h)[0]
    W = curvature(s, x, 2 * h)[0]
    return (4 * H - W) / 3


def get_basis(s, G, num=5, step=1.8e-6, seed=853, dbg=False):
    rng = np.random.default_rng(seed)
    items = []
    B = []
    label = []
    missing = []
    data = []
    for k, I in enumerate(G):
        m = len(I)
        anchors = rng.uniform(0.21, 0.79, (num, s.n))
        anchors[:, I] = (0.5 + rng.uniform(-0.04, 0.04, m))[None, :]
        H = []
        for anchor in anchors:
            q = s.section(I, anchor, s.remaining)
            H.append(refined(q, anchor[I], step))
        H = np.array(H)
        Q = H - H.mean(axis=0)
        _, a, V = np.linalg.svd(Q.reshape(-1, m), full_matrices=False)
        if min(a) < 0 or max(a) == 0:
            raise UnreliableModel
        rank = np.sum(a > a[0] * 1.2e-5)
        if rank == 0:
            raise UnreliableModel
        E = np.eye(s.n)[I]
        U = V[:rank]
        W = V[rank:]
        data.append((I, H, a, V))
        try:
            D = joint(U @ Q @ U.T, tolerance=0.12) @ U
        except UnreliableModel:
            if dbg:
                items.append((I, a, None))
                continue
            raise
        items.append((I, a, D))
        B.extend(D @ E)
        label.extend([k] * rank)
        if len(W):
            missing.append((I, W @ E, k))
    return np.array(B), np.array(label), missing, items, data


def ortho(s, u, v, count=7, step=0.000137, seed=3913):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.48, 0.48, (count, 2))
    pts = a @ np.stack([u, v])
    b = np.maximum(1.0, np.max(abs(pts), axis=1) / 0.47)
    t, w = (a / b[:, None]).T
    sites = 0.5 + pts / b[:, None]
    z1 = stencils(s, sites, u, v, step)
    z2 = stencils(s, sites, u, v, step * 2.0)
    H, P, Q = (4 * z1 - z2) / 3.0
    if not np.isfinite(H + P + Q).all():
        raise UnreliableModel
    mag = np.sqrt(P * P + Q * Q + H * H)
    mag = np.maximum(mag, 1.0e-4 * max(mag))
    H, P, Q = H / mag, P / mag, Q / mag
    A = np.column_stack([P, Q * t, -Q])
    rhs = P * w
    d = np.linalg.lstsq(A, rhs, rcond=1.0e-10)[0]

    def fun(x):
        Z = t - x[0]
        W = w - x[1]
        r = x[2]
        return (
            ((P * Z - H) * W**2 - r * (Q * W - H) * Z**2)
            / np.sqrt((Z * W) ** 2 + 0.00004 * (Z * Z + W * W) + 1.0e-10)
            / np.sqrt(1 + r * r)
        )

    def loss(x):
        a = np.sort(abs(fun(x)))
        return np.linalg.norm(a[:-1]) + 0.09 * a[-1] + 0.2 * np.median(a)

    I = np.array(list(itertools.combinations(range(count), 3)))
    U = A[I]
    m = abs(np.linalg.det(U)) > 0.004
    cand = [d]
    if np.any(m):
        cand.extend(np.linalg.solve(U[m], rhs[I[m]][..., None])[..., 0])
    init = np.array(cand)
    init = init[(init[:, 1] > 0.02) & (init[:, 1] < 50)]
    if len(init) == 0:
        return
    init = init[:, [2, 0, 1]]
    init[:, 0] /= init[:, 2]
    init = init[(abs(init[:, :2]).max(axis=1) < 1.5)]
    if len(init) == 0:
        return
    quality = np.array([loss(x) for x in init])
    x = init[quality.argmin()]
    y = least_squares(fun, x, method="lm", max_nfev=25)
    r = abs(fun(y.x))
    mask = r < max(2.0e-6, np.median(r) * 8)
    best = y
    if (~mask).any() and mask.sum() >= 5:
        best = least_squares(lambda x: fun(x)[mask], y.x, method="lm", max_nfev=15)
    if best.x[2] < 0.015 or best.x[2] > 60:
        return
    return best.x[:2], best.cost


def compressed(s, D, L, h=0.00275, bits=10, seed=819):
    n = len(D)
    A = h * D
    rng = np.random.default_rng(seed)
    ng = np.max(L) + 1
    y = s.test(np.full(s.n, 0.5))
    a = s.batch(0.5 + A) - y
    codes = rng.choice(2**bits - 1, n, replace=False) + 1
    K = np.arange(bits - 1, -1, -1)
    H = np.vstack((np.ones(n), ((codes[None, :] >> K[:, None]) & 1)))
    X = 0.5 + (H[:, None, :] * (L[None, None, :] != np.arange(ng)[None, :, None])) @ A
    Z = s.batch(X.reshape(-1, s.n)).reshape(-1, ng)
    R = (
        s.batch((X[:, L, :] + A[None, :, :]).reshape(-1, s.n)).reshape(-1, n)
        - Z[:, L]
        - a
    )
    T = 2 * R[1:] - R[:1]
    scores = np.zeros((n, n))
    for i, row in enumerate(T.T):
        b = np.r_[R[0, i], row]
        for passid in range(2):
            a = abs(b)
            amp = (np.max(a) + np.min(a)) / 2
            if amp < 1.0e-11:
                break
            sign = np.where(b >= 0, 1, -1)
            code = ((sign[1:] * sign[0]) > 0) @ (1 << K)
            J = np.flatnonzero((codes == code) & (L != L[i]))
            if not len(J):
                break
            j = J[0]
            scores[i, j] = max(amp, scores[i, j])
            b = b - amp * sign
    return np.maximum(scores, scores.T)


def guesses(s, D, L, M, count=8, step=0.000164, debug=None):
    n = len(D)
    ids = np.triu_indices(n, 1)
    p = np.zeros(n)
    z = np.zeros(n)
    for k in np.argsort(-M[ids]):
        i, j = ids[0][k], ids[1][k]
        if M[i, j] < np.max(M) * 1.0e-8:
            break
        if z[i] > 0 and z[j] > 0:
            continue
        sol = ortho(s, D[i], D[j], count, step)
        if sol is None:
            continue
        t, loss = sol
        if debug is not None:
            debug.append((i, j, M[i, j], loss, *t))
        if loss > 2.0e-6 or max(abs(t)) > 1.3:
            continue
        den = 1.0 / (1.0e-14 + loss)
        z[[i, j]] += den
        p[[i, j]] += den * t
    p = p / np.maximum(z, 1.0e-12)
    for i in np.flatnonzero(z <= 0):
        if z[i] > 0:
            continue
        for j in np.argsort(-M[i])[:2]:
            if M[i, j] <= 0:
                break
            sol = ortho(s, D[i], D[j], 12, step, seed=697)
            if sol is None:
                continue
            t, loss = sol
            if loss > 1.0e-5 or max(abs(t)) > 1.3:
                continue
            p[i] = t[0]
            z[i] = 1.0 / (1.0e-14 + loss)
            if z[j] <= 0:
                p[j] = t[1]
                z[j] = z[i]
            break
    return p, z


def null_center(s, x, V, scale=0.9):
    if len(V) == 1:
        v = V[0]
        ok = abs(v) > 1.0e-7
        lo = (0.0001 - x[ok]) / v[ok]
        hi = (0.9999 - x[ok]) / v[ok]
        a, b = np.max(np.minimum(lo, hi)), np.min(np.maximum(lo, hi))
        if a >= b:
            raise UnreliableModel
        count = min(2900, int(938 * (b - a) + 4))
        t = np.linspace(a, b, count)
        Y = s.batch(x + t[:, None] * v)
        # Refine several competing wells before choosing the center.
        local = np.flatnonzero((Y <= np.roll(Y, -1)) & (Y <= np.roll(Y, 1)))
        idx = local[np.argsort(Y[local])[:9]]
        T = t[idx, None] + np.arange(-5, 6)[None, :] * (t[1] - t[0]) * 0.13
        U = s.batch(x + T.ravel()[:, None] * v)
        return x + T.ravel()[U.argmin()] * v
    if len(V) > 2:
        raise UnreliableModel
    from scipy.ndimage import gaussian_filter, minimum_filter

    def grid(x, r, n):
        t = np.linspace(-r, r, n)
        Z = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
        X = x + Z @ V
        ok = np.max(abs(X - 0.5), axis=1) < 0.499
        a = np.zeros(len(Z))
        a[ok] = s.batch(X[ok])
        mu = a[ok].mean()
        a[ok] -= mu
        return Z, X, ok, a.reshape(n, n)

    Z, X, ok, A = grid(x, scale, 91)
    t = gaussian_filter(A * A, 3.0) - gaussian_filter(A, 3.0) ** 2
    x = X[t.argmax()]
    Z, X, ok, A = grid(x, 0.153, 81)
    return X[A.argmin()]


def repair(s, V):
    x = s.x
    if len(V) == 1:
        a = np.linspace(-0.045, 0.045, 181)
        s.batch(x + a[:, None] * V[0])
    else:
        from scipy.ndimage import minimum_filter

        a = np.linspace(-0.031, 0.031, 57)
        Z = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
        X = x + Z @ V
        A = s.batch(X).reshape(len(a), len(a))
        idx = np.flatnonzero(A == minimum_filter(A, 3))
        idx = idx[np.argsort(A.ravel()[idx])[:15]]
        line = np.linspace(-0.00063, 0.00063, 7)
        pts = np.stack(np.meshgrid(line, line), -1).reshape(-1, 2)
        s.batch((X[idx, None, :] + pts @ V).reshape(-1, s.n))
    if np.max(abs(s.x - x)) > 0.00005:
        s.attempt(
            s.remaining,
            bfgs,
            economical=True,
            working_set=True,
            delta=1.25e-8,
            diagonal=1.0e-6,
        )


def train(s):
    G = partition(s)
    if len(G) < 2 or max(map(len, G)) > 26 or min(map(len, G)) < 2:
        raise UnreliableModel
    cost = sum(len(g) * (len(g) + 1) + 1 for g in G)
    num = min(6, max(4, int((s.remaining - 171 * s.n) / (2 * cost))))
    if 2 * num * cost + 124 * s.n > s.remaining:
        raise UnreliableModel
    D, L, N, items, M = get_basis(s, G, num=num, step=6.4e-05 if s.n >= 65 else 3.18e-5)
    mat = compressed(s, D, L)
    p, w = guesses(s, D, L, mat, 9 if s.n >= 65 else 10, 0.000165)
    if s.n >= 65:
        for i in np.flatnonzero(w <= 0):
            choice = None
            for seed in [1117, 842, 1994]:
                if s.remaining < 38 * s.n + 800:
                    break
                for j in np.argsort(-mat[i])[:2]:
                    if mat[i, j] <= 0:
                        continue
                    sol = ortho(s, D[i], D[j], 11, 0.000116, seed)
                    if sol is None:
                        continue
                    t, loss = sol
                    if max(abs(t)) > 1.3:
                        continue
                    rating = loss + min(abs(t[1] - p[j]) ** 2, 0.1)
                    if choice is None or choice[0] > rating:
                        choice = (rating, t[0])
                if choice is not None and choice[0] < 8.0e-6:
                    break
            if choice is not None and choice[0] < 0.0005:
                p[i] = choice[1]
                w[i] = 1.0 / max(1.0e-14, choice[0])
    x = 0.5 + p @ D
    for I, V, k in N:
        x = null_center(s, x, V)
    s.test(x)
    if s.n >= 65:
        for i in np.flatnonzero(w <= 0):
            if s.remaining > 18 * s.n + 2200:
                z = null_center(s, x, D[[i]])
                if s.test(z) <= s.best:
                    x = z
    s.attempt(
        s.remaining,
        bfgs,
        economical=True,
        working_set=True,
        delta=1.25e-8,
        diagonal=1.0e-6,
    )
    for I, V, k in N:
        if s.remaining > 230 + 2 * s.n:
            s.attempt(s.remaining, repair, V)
    return True
