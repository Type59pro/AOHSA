"""Recover a large mixed search space from low-dimensional projections.

Dominant polynomial gradients fix the stiff subspace. Use pivoted QR to
choose a few stable sites for resolving a rough component. Approximate the
remaining curvatures with one-sided differences in alternating frames.
Independent directions agree across several pairs of curvatures. Deflate
strong modes before fitting weaker modes, then remove the estimated cubic
bias and search for low troughs along the resulting directions.
"""

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
from .._search import UnreliableModel
from ._oblique import feasible
from ._congruence import Slice
from ._radial import trough
from . import _sketched as sk, _rippling as rp, _oblique_waves as ow


from ._crest_chain import chain


def pivot(
    s, x, V, h=1.3e-12, k=15, num=4, r=38, keep=14, step=4.4e-9, seed=176, safety=1.0
):
    d = len(V)
    rng = np.random.default_rng(seed)
    u = rng.normal(size=d)
    t = np.arange(r) - r // 2
    H = x + (step * t[:, None]) * (u @ V)
    Y = s.batch(H)

    def g(X, y, S, delta):
        A = s.batch(
            (X[:, None] + S * np.asarray(delta).reshape(-1, 1)).reshape(-1, s.n)
        ).reshape(len(X), -1)
        return (A - y[:, None]) / delta

    Z = g(H, Y, np.vstack([V[:k], -V[:k]]), h)
    a, b = np.split(Z, 2, axis=1)
    M = 0.5 * (a - b)
    L = la.norm(a + b, axis=1)
    pol = np.vstack([np.ones(r), t / r]).T
    G = M - pol @ la.lstsq(pol, M)[0]
    A, W, T = la.svd(G, full_matrices=False)
    m = min(keep - 4, int(np.count_nonzero(W > 0.026 * W[0])))
    if not 3 <= m <= keep - 3:
        raise UnreliableModel
    U = A[:, :m]
    cond = np.sqrt(np.median(L) / np.maximum(L, np.median(L) * 0.27))
    J = np.hstack([pol / np.sqrt(r), U])
    z = la.qr((cond[:, None] * J).T, pivoting=True)[2]
    ix = np.r_[z[: m + 2], z[m + 2 :][np.argsort(L[z[m + 2 :]])[: keep - m - 2]]]
    X, y = H[ix], Y[ix]
    Q = la.orth(pol[ix])
    P = np.eye(len(y)) - Q @ Q.T
    R = g(X, y, V[k:], h * 0.71)
    F = P @ np.column_stack([M[ix], R])
    A, a, W = la.svd(F, full_matrices=False)
    m = int(np.count_nonzero(a > 0.024 * a[0]))
    if m + 1 < len(a) and a[m] > 0.014 * a[0] and a[m] > 1.85 * a[m + 1]:
        m += 1
    if not 3 <= m <= keep - 3:
        raise UnreliableModel
    K = W[:m]
    # Retain a small unisolvent set for successive projected corrections.
    J = np.column_stack([la.orth(F @ K.T), Q])
    order = la.qr(J.T, pivoting=True)[2][: m + 2 + 0]
    tau = la.orth(Q[order])
    P = np.eye(len(order)) - tau @ tau.T
    X, y = X[order], y[order]
    D = P @ F[order] @ K.T
    R = la.null_space(K).T
    delta = np.full(d - m, 2.8e-11 * safety)
    for _ in range(num):
        B = P @ g(X, y, R @ V, delta)
        C = la.lstsq(D, B)[0]
        R -= C.T @ K
        delta = np.clip(
            4.9e-12 * safety / np.maximum(la.norm(C, axis=0), 1.0e-14),
            delta,
            delta * 20.0,
        )
    A = K @ V

    def suppress(Z):
        h = 9.0e-7
        for _ in range(2):
            M = P @ g(X, y, Z, h)
            L = la.lstsq(D, M)[0]
            Z = Z - L.T @ A
            h = np.clip(4.0e-12 / np.maximum(la.norm(L, axis=0), 1.0e-14), h, 15 * h)
        return Z

    U = la.orth(R.T).T
    return la.null_space(U).T @ V, U @ V, suppress


def half(s, y, U, h=0.000045):
    m = len(U)
    i, j = np.triu_indices(m)
    X = np.vstack([np.zeros(s.n), U, U[i] + U[j]])
    t = s.batch(y + h * X)
    A = np.zeros((m, m))
    A[i, j] = (t[1 + m :] - t[1 + i] - t[1 + j] + t[0]) / h**2
    A[j, i] = A[i, j]
    return A


def inclined(s, x, U, h=0.000016, k=3, sign=True, seed=848, amp=0.086):
    rng = np.random.default_rng(seed)
    m = len(U)
    hits = []
    sites = []
    flips = []
    rng2 = np.random.default_rng(532)
    for attempt in range(k + 12):
        t = rng.uniform(-amp, amp, m) @ U
        y = x + t
        V = rng.choice([-1.0, 1.0], (7, m)) @ U * 0.8
        u = s.test(y)
        a, b, c, d = (
            s.batch(y + h * np.vstack([V, -V, 2 * V, -2 * V])).reshape(4, -1) - u
        )
        err = la.norm(a + b - 0.25 * (c + d)) / la.norm(a + b)
        if err > 0.0025:
            continue
        sgn = rng2.choice([-1.0, 1.0], m) if sign else np.ones(m)
        A = half(s, y, sgn[:, None] * U, h) * np.outer(sgn, sgn)
        hits.append(A)
        sites.append(y)
        flips.append(sgn)
        if len(hits) == k:
            break
    if len(hits) < k:
        raise UnreliableModel
    return np.array(hits), np.array(sites), np.array(flips)


def thinned(s, x, U, h=0.000016, k=3, sign=True, seed=848, amp=0.086):
    rng = np.random.default_rng(seed)
    m = len(U)
    hits = []
    J = np.eye(m)
    I = np.empty((0, s.n))
    stages = []
    sites = []
    flips = []
    rng2 = np.random.default_rng(532)
    for attempt in range(k + 12):
        t = rng.uniform(-amp, amp, m) @ U
        y = x + t
        V = rng.choice([-1.0, 1.0], (7, m)) @ U * 0.8
        u = s.test(y)
        a, b, c, d = (
            s.batch(y + h * np.vstack([V, -V, 2 * V, -2 * V])).reshape(4, -1) - u
        )
        err = la.norm(a + b - 0.25 * (c + d)) / la.norm(a + b)
        if err > 0.0025:
            continue
        sgn = rng2.choice([-1.0, 1.0], len(J))
        A = half(s, y, sgn[:, None] * (J @ U), h) * np.outer(sgn, sgn)
        if not hits:
            _, e, P = la.svd(A)
            k0 = min(int(np.count_nonzero(e > 3e-05 * e[0])) + 6, m)
            if k0 < 32:
                raise UnreliableModel
            I = P[k0:] @ U
            J = P[:k0]
            A = J @ A @ J.T
            stages.append(J)
        else:
            stages.append(np.eye(len(J)))
        hits.append(A)
        sites.append(y)
        flips.append(sgn)
        if len(hits) == k:
            break
    if len(hits) < k:
        raise UnreliableModel
    return np.array(hits), np.array(sites), flips, J @ U, I, stages


def correction(H, Q, F, k=50, rnd=3):
    i, j = np.triu_indices(k, 1)
    r = np.arange(len(i))
    t = np.arange(k)
    for _ in range(rnd):
        A = la.inv(Q)[:, :k]
        if isinstance(F, tuple):
            flips, projections = F
            U = np.array(
                [P @ (f[:, None] * (P.T @ A) ** 2) for f, P in zip(flips, projections)]
            )
        else:
            U = F[:, :, None] * (A * A)[None, :, :]
        C = Q @ U
        M = Q @ H @ Q.T
        a = M[:, i, i]
        b = M[:, j, j]
        V = np.cross(a.T, b.T)
        V /= la.norm(V, axis=1)[:, None]
        y = np.sum(V * M[:, i, j].T, axis=1)
        P = np.zeros((len(i), k, 3))
        P[r, i, :] = V * C[:, j, i].T
        P[r, j, :] = V * C[:, i, j].T
        P = P.reshape(len(i), -1)
        w = np.ones(len(i))
        for _ in range(3):
            z = la.lstsq(P * w[:, None], y * w)[0]
            e = abs(y - P @ z)
            w = np.minimum(1.0, 2.0 * np.median(e) / np.maximum(e, 1.0e-10))
        d = z.reshape(k, 3).T
        R = (U * d[:, None]) @ A.T
        D = H - R - R.transpose(0, 2, 1)
        Q = ow.whiten(D, Q, k, 2)
    return Q, D


def principal(H, V):
    A = (H @ V.T).transpose(2, 0, 1)
    U, S, W = np.linalg.svd(A, full_matrices=False)
    return U, S, W


def improve(H, V, steps=3):
    M = H / la.norm(H, axis=(1, 2))[:, None, None]
    n = len(H[0])
    Q = V.copy()
    U, a, R = principal(M, Q)
    for it in range(steps):
        B = (U.transpose(0, 2, 1)[:, 1:] @ M.reshape(len(M), -1)).reshape(
            len(Q), -1, n, n
        )
        L = R[:, 0]
        D = B - L[:, None, :, None] * (L[:, None, None, :] @ B)
        A = D.reshape(len(Q), -1, n)
        C = A.transpose(0, 2, 1) @ A
        h = 1.0e-10 if it else 1.0e-7
        W = np.linalg.solve(C + np.eye(n) * h, Q[:, :, None])[:, :, 0]
        W /= la.norm(W, axis=1)[:, None]
        P, b, T = principal(M, W)
        ok = (
            la.norm(b[:, 1:], axis=1) / b[:, 0]
            < 1.2 * la.norm(a[:, 1:], axis=1) / a[:, 0]
        ) & (np.sum(Q * W, axis=1) > 0.54)
        U[ok] = P[ok]
        Q[ok] = W[ok]
        a[ok] = b[ok]
        R[ok] = T[ok]
    return Q, la.norm(a[:, 1:], axis=1) / a[:, 0], R[:, 0]


def multiple(H, rng, tries=7):
    F = H / la.norm(H, axis=(1, 2))[:, None, None]
    rows = []
    for k in range(tries):
        Q = (
            F[[k, (k + 1) % 3]]
            if k < 3
            else (la.qr(rng.normal(size=(3, 3)))[0][:2] @ F.reshape(3, -1)).reshape(
                -1, *F.shape[1:]
            )
        )
        P = ow.pencil(Q)
        U, a, R = principal(F, P)
        b = la.norm(a[:, 1:], axis=1)
        r = b / a[:, 0]
        rows += list(zip(r, P))
    Q = []
    w = []
    for a, p in sorted(rows, key=lambda z: z[0]):
        if Q and max(abs(np.array(Q) @ p)) > 0.736:
            continue
        Q.append(p)
        w.append(a)
        if len(Q) >= len(H[0]) + 16:
            break
    V, r, Y = improve(H, np.array(Q), steps=3)
    ix = []
    for i in np.argsort(r):
        if ix and max(abs(V[ix] @ V[i])) > 0.72:
            continue
        ix.append(i)
    return V[ix], r[ix], Y[ix]


def survey(s, x, P):
    t = np.arange(-3.0, 4.0) * 0.01763
    # The midpoint is common to every line.
    y = s.test(x)
    obs = s.batch((x + t[t != 0, None, None] * P).reshape(-1, s.n)).reshape(
        len(t) - 1, -1
    )
    Y = np.insert(obs, 3, y, axis=0)
    amp = np.max(abs(Y - y), axis=0)
    return Y, amp


def refine_S(H, F, T, B, r, b):
    mask = (r < 0.0075) & (b > 0.092 * max(b))
    D = T[mask]
    if not 5 <= len(D) <= len(H[0]) - 10:
        raise UnreliableModel
    N = la.null_space(B[mask]).T
    if len(N) + len(D) != len(H[0]):
        raise UnreliableModel
    Q = ow.whiten(H, np.vstack([D, N]), len(D), 4)
    M, H1 = correction(H, Q, F, len(D), rnd=2)
    J = M[: len(D)]
    U = la.orth(M[len(D) :].T).T
    V, q, Z = multiple(U @ H1 @ U.T, np.random.default_rng(716), tries=9)
    return J, V @ U, q, Z @ U, H1


def recover(s, H, F, T, B, r, b, x, U):
    J, Q, a, D, H1 = refine_S(H, F, T, B, r, b)
    step = np.where(a < 0.078)[0]
    if len(step) < 4:
        raise UnreliableModel
    Y = Q[step] @ U
    t = np.array([-0.043, -0.021, 0.027, 0.055])
    val = s.batch((x + t[:, None, None] * Y).reshape(-1, s.n)).reshape(4, -1)
    var = np.max(abs(val - s.test(x)), axis=0)
    idx = step[var > 0.008 * max(b)]
    if np.any(a[idx] >= 0.032):
        from ._align import identify

        test = idx[a[idx] >= 0.032]
        ok = identify(s, x, Q[test] @ U) < 0.023
        idx = idx[~np.isin(idx, test[~ok])]
    E = Q[idx]
    X = la.null_space(np.vstack([D[idx], J])).T
    m = len(J) + len(E)
    if len(X) < 4 or len(X) + m != len(H[0]) or len(E) < 4:
        raise UnreliableModel
    L = ow.whiten(H, np.vstack([J, E, X]), m, 3)
    A, H2 = correction(H, L, F, m, rnd=3)
    return np.split(A @ U, [len(J), m]), idx, var, step


def phases(s, x, D, E, X, num=121, r=15, delta=0.056):
    w = rp.wells(s, x, D, count=num)
    a = feasible(x + w @ D, la.orth(np.vstack([E, X]).T).T, 0.12)
    t = np.linspace(-delta, delta, r)
    Y = s.batch((a + t[:, None, None] * E).reshape(-1, s.n)).reshape(r, -1)
    v = np.array([ow.ri.shiftwave(Y[:, i : i + 1], t)[0][0] for i in range(len(E))])
    p = feasible(a + v @ E, X, 0.13)
    return a, p, v


def refine(s, p, D, E):
    for h in [0.00083, 0.00032, 0.00006, 0.00001, 0.000002]:
        p = ow.interpolate(s, p, D, E, h)
    return p


def cuts(s, P, D, sc=0.47, h=0.00014):
    m = len(P)
    T = []
    M = D @ P.T
    w = la.norm(M, axis=1)
    B = M / w[:, None]
    for j in range(m):
        R = la.orth(np.array(T).reshape(-1, m).T).T
        C = B - (B @ R.T) @ R
        order = np.argsort(-la.norm(C, axis=1) * w**0.03)[:3]
        V = C[order] / la.norm(C[order], axis=1)[:, None]
        U = V @ P
        U *= sc / np.max(abs(U), axis=1)[:, None]
        F = np.vstack([U, -U])
        Y = s.batch(0.5 + F)
        u = V[np.argmax(Y / la.norm(F, axis=1) ** 6) % len(V)]
        z = rp.unit(u - (R @ u) @ R) @ P
        z = np.clip(z * 2.2 * np.sqrt(s.n), -1.0, 1.0)
        z -= (R @ P @ z) @ (R @ P)
        z = np.clip(z, -1.0, 1.0) * sc
        Y = s.batch(0.5 + np.array([1.0, -1.0])[:, None] * z)
        x = 0.5 + (z if Y[0] > Y[1] else -z)
        v = s.batch(x + h * P) - max(Y)
        T.append(rp.unit(v))
    T = np.array(T)
    near = np.max(abs(T @ T.T - np.eye(m)), axis=1)
    ids = np.flatnonzero(near > 0.20)
    if len(ids):
        U = rp.angles(T @ P, top=0.461)[ids]
        Y = s.batch(0.5 + np.vstack([U, -U])).reshape(2, -1)
        X = 0.5 + np.where(Y[0] > Y[1], 1.0, -1.0)[:, None] * U
        G = (
            s.batch((X[:, None] + 1.5e-5 * P).reshape(-1, s.n)).reshape(len(X), -1)
            - Y.max(0)[:, None]
        )
        T[ids] = G / la.norm(G, axis=1)[:, None]
    return T


def shear(s, p, K, D, E, h=0.000033):
    J = np.vstack([D, E])
    Y = s.batch(p + h * np.vstack([J, -J, K]))
    a, b, c = np.split(Y, [len(J), 2 * len(J)])
    y = s.test(p)
    T = s.batch(p + h * (J[:, None] + K).reshape(-1, s.n)).reshape(len(J), -1)
    B = (T - a[:, None] - c + y) / (a + b - 2 * y)[:, None]
    return K - B.T @ J


def roughaxes(s, p, A, count=17, cycles=6, seed=781):
    q = Slice(s, A.T, p)
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.061, 0.061, (cycles * 7, q.n))
    Y = q.batch(0.5 + pts)
    T = 0.5 + pts[np.argsort(-Y)[:cycles]]
    V = np.stack([rp.jp.seq(q, t, rng, count, 2.7e-13, 2.75e-12) for t in T])
    for eps in [0.104, 0.176, 0.275, 0.39]:
        D = rp.jp.choose(V, eps)
        if D is not None:
            return la.inv(D).T @ A
    return A


def settle(s, p, V, k=33, h=0.00235, cycles=5):
    v = p.copy()
    t = (np.arange(k) - k // 2) * h
    for w in V:
        a = s.batch(v + t[:, None] * w)
        j = a.argmin()
        u, _ = rp.jp.close(s, v, w, t[j], h, a[j], cycles)
        v = v + u * w
    return v


def quality(s, x, V, n=18, scale=0.087, k=5, h=1.6e-9, seed=543):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-scale, scale, (n, len(V))) @ V
    Z[0] = 0
    Z = (
        Z
        / np.maximum(1.0, np.max(Z / np.where(Z > 0, 0.975 - x, -x + 0.025), axis=1))[
            :, None
        ]
    )
    J = x + Z
    D = rng.normal(size=(n, len(V))) @ V
    Y = s.batch(
        (J[:, None] + (np.arange(k) - k // 2)[:, None] * h * D[:, None]).reshape(
            -1, s.n
        )
    ).reshape(n, k)
    w = la.norm(np.diff(Y, n=2, axis=1), axis=1)
    div = 1.0
    return J, w, w / div


def search(s):
    x, V = chain(s)
    points, w, merit = quality(s, x, V, 22, 0.087, 5)
    anchor = points[np.argmax(merit)]
    K, U, suppress = pivot(s, anchor, V, num=4)
    H, Z, F = inclined(s, x, U, h=1.85e-5)
    T, r, B = multiple(H, np.random.default_rng(832))
    P = T @ U
    grid = np.linspace(-0.054, 0.054, 4)
    b = np.max(
        abs(
            s.batch((x + grid[:, None, None] * P).reshape(-1, s.n)).reshape(
                len(grid), -1
            )
            - s.test(x)
        ),
        axis=0,
    )
    (D, E, X), idx, v, step = recover(s, H, F, T, B, r, b, x, U)
    if s.remaining < 95 * len(D) + 22 * len(E):
        raise UnreliableModel
    t = np.array([-0.048, -0.025, 0.023, 0.052])
    a = np.max(
        abs(
            s.batch((x + t[:, None, None] * E).reshape(-1, s.n)).reshape(len(t), -1)
            - s.test(x)
        ),
        axis=0,
    )
    high = a > 0.069 * max(b)
    D = np.vstack([D, E[high]])
    E = E[~high]
    if len(E) < 4:
        raise UnreliableModel
    from ._align import finish

    return finish(s, x, K, D, E, X, suppress)


def explore(s):
    if not ow.feature(s, 0.00025):
        return False
    return search(s)


def frequency(s, x, D, E, b):
    t = np.array([-0.048, -0.025, 0.023, 0.052])
    a = np.max(
        abs(
            s.batch((x + t[:, None, None] * E).reshape(-1, s.n)).reshape(len(t), -1)
            - s.test(x)
        ),
        axis=0,
    )
    high = a > 0.069 * max(b)
    D = np.vstack([D, E[high]])
    E = E[~high]
    return D, E


def resolve(s, x, H, U, F, P, bases):
    J = P @ U
    M = P @ H @ P.T
    T, r, B = multiple(M, np.random.default_rng(832))
    Y, b = survey(s, x, T @ J)
    (D, E, X), idx, v, step = recover(
        s, M, (F, [P @ b for b in bases]), T, B, r, b, x, J
    )
    D, E = frequency(s, x, D, E, b)
    return D, E, X


def precise(s, x, D, E, X, I, num=101):
    w = rp.wells(s, x, D, count=num)
    a = feasible(x + w @ D, la.orth(np.vstack([E, X, I]).T).T, 0.19)
    t = np.linspace(-0.056, 0.056, 15)
    Y = s.batch((a + t[:, None, None] * E).reshape(-1, s.n)).reshape(len(t), -1)
    W = np.diff(Y, n=3, axis=0)
    L = W[1:-1]
    M = 0.5 * (W[:-2] + W[2:])
    c = np.sum(M * L, axis=0) / np.sum(L * L, axis=0)
    e = la.norm(M - L * c, axis=0) / la.norm(L, axis=0)
    use = (e < 0.002) & (c > 0.05) & (c < 0.98)
    if np.sum(use) < 4:
        raise UnreliableModel
    b = E[~use]
    E = E[use]
    R = la.orth(np.vstack([X, b]).T).T
    V = la.orth(np.vstack([I, R]).T).T
    v = np.array([ow.ri.shiftwave(y[:, None], t)[0][0] for y in Y[:, use].T])
    p = feasible(a + v @ E, V, 0.145)
    z = refine(s, p, D, E)
    return z, R, E, c, e


def identify(s, z, R, k, h=0.0011, seed=899, scale=0.036, extra=5):
    rng = np.random.default_rng(seed)
    X = z + rng.uniform(-scale, scale, (k + extra, len(R))) @ R
    y = s.batch(X)
    A = s.batch((X[:, None] + h * R).reshape(-1, s.n)).reshape(len(X), -1) - y[:, None]
    V, a, B = la.svd(A, full_matrices=False)
    return B[:k] @ R, a


def safe(X, I, cycles=5, lim=0.496):
    for _ in range(cycles):
        mask = np.max(abs(X - 0.5), axis=1) > lim
        if not mask.any():
            break
        Z = X[mask]
        X[mask] = Z + ((np.clip(Z, 0.5 - lim, 0.5 + lim) - Z) @ I.T) @ I
    return X


def run(
    s,
    z,
    B,
    I,
    rng,
    cycles=121,
    sc=0.156,
    stride=0.959,
    batch=21,
    boost=0.38,
    nudge=0.09,
):
    p = best = z.copy()
    f = s.test(p)
    w = 1.0 / np.arange(2, batch // 3 + 2) ** 0.71
    w /= w.sum()
    drift = np.zeros(s.n)
    for j in range(cycles):
        y = rng.normal(size=(batch, len(B)))
        X = p + sc * y @ B + boost * drift
        Y = safe(X, I, 5)
        v = s.batch(Y)
        a = v.argmin()
        if v[a] < f:
            f = v[a]
            best = Y[a]
        idx = v.argsort()[: len(w)]
        u = w @ Y[idx]
        drift = 0.65 * drift + 0.35 * (u - p)
        p = (1 - nudge) * u + nudge * best
        sc *= stride
    return best


def overlapping(s, checked=False):
    from ._coupled_axes import screen

    if not checked and not screen(s):
        return False
    x = 0.5 + np.random.default_rng(114).uniform(-0.027, 0.027, s.n)
    K, U, suppress = pivot(s, x, s.eye, num=4, safety=1.0)
    H, Z, F, U, L, bases = thinned(s, x, U, h=9.1e-6)
    a, e, P = la.svd(H.reshape(-1, len(U)), full_matrices=False)
    m = int(np.count_nonzero(e > 0.00094 * e[0]))
    # Confirm weak active directions against the nearby spectral gap.
    ratios = e[:-1] / np.maximum(e[1:], np.finfo(float).tiny)
    idx = np.flatnonzero((e[:-1] > e[0] * 0.00018) & (e[1:] < e[0] * 0.0014))
    if len(idx):
        j = idx[np.argmax(ratios[idx])]
        if ratios[j] > 5.0:
            m = int(j) + 1
    if not 24 < m <= len(U):
        raise UnreliableModel
    D, E, X = resolve(s, x, H, U, F, P[:m], bases)
    I = np.vstack([P[m:] @ U, L])
    if 6 <= len(K) <= 13 and len(I) > 3 and 12 < len(X) <= 36 and s.remaining >= 7600:
        from ._winding import explore as wind

        return wind(s, x, K, D, E, X, I, U, H, suppress)
    z, R, E, c, e = precise(s, x, D, E, X, I)
    T = shear(s, z, K, D, E)
    A, a = identify(s, z, R, len(K) + 4, h=0.00007, scale=0.082, extra=6)
    B = la.orth(np.vstack([T, A]).T).T
    count = max(1, (s.remaining - 3 * (len(E) + len(D)) - 12) // 23)
    step = np.exp(-6.75 / count)
    p = run(s, z, B, I, np.random.default_rng(345), count, 0.1320, step, 23)
    q = ow.interpolate(s, p, D, E, 0.00012)
    s.test(q)
    return True
