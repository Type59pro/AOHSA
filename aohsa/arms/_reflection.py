"""Estimate latent reflection centers with radial pair interactions."""

import itertools

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import qr
from scipy.optimize import least_squares

from .._local import bfgs, curvature, polish
from .._search import UnreliableModel
from ._symmetry import _center, _lowrank, _recover, _refine


def two(s):
    x = np.random.default_rng(7357).uniform(0.24, 0.76, (9, s.n))
    Z = []
    V = []
    for a in x:
        M = []
        G = []
        for h in [0.00005, 0.0001]:
            H, g, c, _ = curvature(s, a, h)
            M.append(H)
            G.append(g)
        d = np.linalg.solve(4 * M[0] - M[1], 4 * G[0] - G[1])
        d /= np.linalg.norm(d)
        M = s.eye - np.outer(d, d)
        Z.append(M)
        V.append(M @ c)
    cand = np.linalg.solve(sum(Z), sum(V))
    if np.max(abs(np.stack(Z) @ cand - V)) < 0.01 and max(abs(cand - 0.5)) < 0.5:
        # Distance from the inferred center can have many local minima.
        # Let the new center have a brief refinement in its own section.
        q = s.section(np.arange(s.n), cand, s.remaining)
        q.test(cand)
        q.attempt(31 * s.n, bfgs)
        return True


def three(s):
    # Under pairwise interactions, the mixed third derivative along the
    # three unknown coordinate directions is identically zero. Its
    # annihilator factors into a product of their three linear forms.
    rng = np.random.default_rng(3582)
    idx = np.array(list(itertools.combinations_with_replacement(range(3), 3)))
    mult = np.array(
        [1 if len(set(k)) == 1 else 3 if len(set(k)) == 2 else 6 for k in idx]
    )
    v = rng.normal(size=(15, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    E = np.prod(v[:, idx], axis=2) * mult
    B = np.linalg.pinv(E)
    T = []
    for x in rng.uniform(0.18, 0.82, (18, 3)):
        t = np.r_[-8.0, -4.0, -2.0, -1.0, 1.0, 2.0, 4.0, 8.0]
        y = s.batch(
            (x + 0.00018 * t[:, None, None] * v[None, :, :]).reshape(-1, 3)
        ).reshape(-1, len(v))
        odd = y[4:] - y[3::-1]
        col = (odd[1:] - 2 * odd[:-1]) / np.array([1, 8, 64])[:, None]
        coeff = B @ (64 * col[0] - 20 * col[1] + col[2])
        T.append(coeff)
    T = np.array(T)
    _, vals, W = np.linalg.svd(T, full_matrices=False)
    if vals[-1] > 0.02 * vals[-2]:
        return
    coef = W[-1]
    t = np.arange(-1.0, 3.0)

    def products(Z):
        return np.prod(Z[:, idx], axis=2)

    best = 0
    result = None
    for _ in range(25):
        a, b = rng.normal(size=(2, 3))
        y = products(a + t[:, None] * b) @ coef
        roots = np.roots(np.linalg.solve(np.vander(t), y))
        if len(roots) != 3 or np.any(abs(roots.imag) > 1.0e-8):
            continue
        Z = a + roots.real[:, None] * b
        Z /= np.linalg.norm(Z, axis=1)[:, None]
        G = np.zeros((3, 3))
        for j in range(3):
            u, w = np.delete(idx, j, axis=1).T
            G += ((Z[:, u] * Z[:, w]) * coef) @ s.eye[idx[:, j]]
        norm = np.linalg.norm(G, axis=1)
        if min(norm) > best:
            result = G / norm[:, None]
            best = min(norm)
    if result is not None and np.linalg.cond(result) < 12:
        return result


def stencils(s, sites, u, v, h):
    A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, 1], [1, -1], [-1, -1]])
    D = A @ np.stack((u, v))
    w = s.batch((sites[None, :, :] + h * D[:, None, :]).reshape(-1, s.n)).reshape(8, -1)
    cross = (w[4] - w[5] - w[6] + w[7]) / (4 * h * h)
    tj = ((w[4] - w[5]) + (w[6] - w[7]) - 2 * (w[0] - w[1])) / (2 * h**3)
    ti = ((w[4] - w[6]) + (w[5] - w[7]) - 2 * (w[2] - w[3])) / (2 * h**3)
    return np.stack([cross, ti, tj])


def duet(s, u, v, count=12):
    # For coordinate offsets Z and W let H = f_ij, P = f_iij and
    # Q = f_ijj. The mixed derivative has contributions only from the
    # common radial pair. Eliminating its unknown univariate profile gives
    # (P Z - H) W² = scale (Q W - H) Z². Initialize from high variation
    # pairs, then fit the full identity, discarding inconsistent samples.
    rng = np.random.default_rng(3913)
    a = rng.uniform(-0.42, 0.42, (count, 2))
    pts = a @ np.stack([u, v])
    b = np.maximum(1.0, np.max(abs(pts), axis=1) / 0.47)
    t, w = (a / b[:, None]).T
    sites = 0.5 + pts / b[:, None]
    z1 = stencils(s, sites, u, v, 0.000125)
    z2 = stencils(s, sites, u, v, 0.00025)
    H, P, Q = (4 * z1 - z2) / 3
    if not np.isfinite(H + P + Q).all():
        raise UnreliableModel
    mag = np.sqrt(P * P + Q * Q + H * H)
    mag = np.maximum(mag, 1.0e-4 * max(mag))
    P = P / mag
    Q = Q / mag
    H = H / mag
    A = np.column_stack([P, Q * t, -Q])
    d = np.linalg.lstsq(A, P * w, rcond=1.0e-10)[0]

    def fun(x):
        Z = t - x[0]
        W = w - x[1]
        scale = np.sqrt((Z * W) ** 2 + 0.00001)
        return ((P * Z - H) * W**2 - x[2] * (Q * W - H) * Z**2) / scale

    e, f = np.triu_indices(len(P), 1)
    L = P * w - Q * t
    I = Q[e] * P[f] - Q[f] * P[e]
    m = abs(I) > 0.08
    if not m.any():
        return
    e = e[m]
    f = f[m]
    I = I[m]
    Z = (L[f] * P[e] - L[e] * P[f]) / I
    W = (L[f] * Q[e] - L[e] * Q[f]) / I
    init = np.column_stack((Z, W, np.ones(len(Z))))
    if d[1] > 0:
        init = np.vstack([init, [d[2] / d[1], d[0], d[1]]])
    quality = np.array([np.median(abs(fun(x))) for x in init])
    x = init[quality.argmin()]
    y = least_squares(fun, x, loss="soft_l1", f_scale=0.002, max_nfev=25)
    r = abs(fun(y.x))
    mask = r < max(1.0e-6, np.median(r) * 10)
    best = least_squares(
        lambda x: fun(x)[mask], y.x, ftol=1e-13, gtol=1e-13, xtol=1e-13, max_nfev=25
    )
    if best.x[2] < 0.02:
        return
    return best.x[:2], best.cost


def vector(s, D, H, npts=12):
    n = len(D)
    if n == 3:
        edges = [(0, 1), (1, 2)]
    else:
        R = (D @ H) @ D.T
        mat = np.linalg.norm(R, axis=0)
        np.fill_diagonal(mat, 0.0)
        rows, cols = np.triu_indices(n, 1)
        edges = []
        taken = np.zeros(n)
        for k in np.argsort(-mat[rows, cols]):
            i, j = rows[k], cols[k]
            if sum(taken) >= n and mat[rows[k], cols[k]] < 1.0e-3 * mat.max():
                break
            edges.append((i, j))
            taken[[i, j]] = 1
            if len(edges) >= n:
                break
    x = np.zeros(n)
    weight = np.zeros(n)
    for i, j in edges:
        if weight[i] > 1e4 and weight[j] > 1e4:
            continue
        r = duet(s, D[i], D[j], npts)
        if r is None:
            continue
        p, cost = r
        if cost > 0.015 or max(abs(p)) > 1.4:
            continue
        w = 1 / max(cost, 1.0e-11)
        x[[i, j]] += w * p
        weight[[i, j]] += w
    # Test symmetry about the proposed centers on remote transects.
    z = x / np.maximum(weight, 1.0e-25)
    width = 0.485 / np.max(abs(D), axis=1)
    bound = np.minimum(width - abs(z), 0.235)
    center = 0.5 + z[:, None] * D
    offsets = np.array([0.18, 0.45, 0.66, 0.91])[:, None] * bound

    def res(t):
        y = s.batch((center + (offsets + t)[:, :, None] * D).reshape(-1, s.n)).reshape(
            4, s.n
        )
        w = s.batch((center + (t - offsets)[:, :, None] * D).reshape(-1, s.n)).reshape(
            4, s.n
        )
        return y - w, np.ptp(np.vstack([y, w]), axis=0)

    h = 1.0e-5
    r, scale = res(0)
    g = (res(h)[0] - res(-h)[0]) / (2 * h)
    delta = np.sum(g * r, axis=0) / np.maximum(np.sum(g * g, axis=0), 1.0e-20)
    z -= np.clip(delta, -0.002, 0.002)
    score = np.max(abs(r), axis=0) / np.maximum(scale, 1.0e-20)
    # A highly asymmetric point can pass a short transect by chance.
    # Re-center at a different anchor while fixing the latent coordinate.
    rng = np.random.default_rng(984)
    v = rng.uniform(-0.09, 0.09, D.shape)
    v -= (v @ np.linalg.inv(D)).diagonal()[:, None] * D
    center = 0.5 + z[:, None] * D + v
    offsets = np.array([0.09, 0.27, 0.53, 0.8])[:, None] * bound
    r, size = res(0)
    valid = (
        np.max(
            abs(center - 0.5) + np.max(abs(offsets), axis=0)[:, None] * abs(D), axis=1
        )
        < 0.5
    )
    check = np.max(abs(r), axis=0) / np.maximum(size, 1.0e-20)
    bad = (weight <= 0) | (bound < 0.015) | (score > 0.21) | (valid & (check > 0.09))
    for j in np.flatnonzero(bad):
        u = D[j]
        radius = min(1.02, width[j])
        T = np.linspace(-radius, radius, round(416 * radius) + 1)
        y = s.batch(0.5 + np.outer(T, u))

        if not np.isfinite(y).all() or np.ptp(y) <= 0:
            raise UnreliableModel
        grid = np.linspace(-radius, radius, len(T) * 6)
        r = CubicSpline(T, y)(grid)
        r -= r.mean()
        L = len(r)
        v = np.r_[0, np.cumsum(r * r)]
        t = np.fft.irfft(np.fft.rfft(r, 2 * L) ** 2, 2 * L)
        m = np.arange(int(0.04 * L), int(0.96 * L))
        b = v[np.minimum(2 * m + 1, L)] - v[np.maximum(2 * m + 1 - L, 0)]
        score = 1 - t[2 * m] / b + 0.015 * (1 - b / v[-1])
        alt = grid[m[np.argmin(score)]]
        if weight[j] > 0 and abs(z[j]) < radius:
            # Compare both centers on identical short mirror tests. A very
            # weak carrier can create an apparent mirror near an endpoint.
            off = min(0.17, radius - max(abs(z[j]), abs(alt))) * np.array(
                [0.12, 0.31, 0.5, 0.66, 0.91]
            )

            def residual(center):
                a = s.batch(0.5 + np.outer(center + off, u))
                b = s.batch(0.5 + np.outer(center - off, u))
                return np.linalg.norm(a - b) / max(np.ptp(np.r_[a, b]), 1.0e-30)

            if residual(z[j]) < residual(alt):
                continue
        z[j] = alt
    return 0.5 + z @ D


def mirror(s, k=10, *, verify=False, compact=False):
    if s.n < 3:
        if s.n == 1:
            loc = _center(s, s.eye, 350)
            if loc is None:
                return
            s.test(loc)
        elif not two(s):
            return
    else:
        H = None
        if compact:
            k = 8
        if s.n == 3:
            D = three(s)
        else:
            if verify and s.n <= 12:
                k = 15
            X = 0.5 + 0.26 * np.random.default_rng(101).uniform(-1, 1, (k, s.n))
            h = 1.25e-5
            H = np.stack([curvature(s, p, h)[0] for p in X])
            if (
                not np.isfinite(H).all()
                or np.min(np.linalg.norm(H, axis=(1, 2))) < 1.0e-18
            ):
                raise UnreliableModel
            check = s.n >= 14 and (compact or verify)
            for attempt in range(3 if check else 1):
                if attempt:
                    X = np.random.default_rng(1721 + attempt).uniform(
                        0.24, 0.76, (4, s.n)
                    )
                    add = np.stack([curvature(s, p, 9.0e-6)[0] for p in X])
                    H = np.concatenate([add, H])
                D = _recover(H, 14, project=s.n >= 12)
                if D is None and s.n <= 12:
                    X = np.random.default_rng(1721).uniform(0.24, 0.76, (k, s.n))
                    H = np.stack([curvature(s, p, 6.5e-6)[0] for p in X])
                    D = _recover(H, 14, project=s.n > 6)
                if D is not None:
                    if s.n > 5:
                        G = H / np.linalg.norm(H, axis=(1, 2))[:, None, None]
                        for i, v in enumerate(D):
                            err = np.linalg.svd(G @ v, compute_uv=False)[3:]
                            if err @ err > 4.0e-10:
                                D[i] = _lowrank(G, v, precise=True)[1]
                    # Minimizing the rank defect separately can collapse
                    # two estimates onto the same direction. When the rest of
                    # the frame is orthogonal, its complement fills this gap.
                    if np.linalg.cond(D) > 5:
                        _, _, perm = qr(D.T, pivoting=True)
                        cols = D[perm[:-1]]
                        if np.linalg.cond(cols) < 1.15:
                            D[perm[-1]] = np.linalg.qr(cols.T, mode="complete")[0][
                                :, -1
                            ]
                        else:
                            D = _recover(H[::-1], 16, project=True)
                            if D is None:
                                continue
                    D = _refine(D, H)
                    if np.linalg.cond(D) > 6:
                        D = None
                if D is not None:
                    if not check:
                        break
                    # A cycle has only two direct neighbors at each axis.
                    edge = np.linalg.norm((D @ H) @ D.T, axis=0)
                    np.fill_diagonal(edge, 0.0)
                    leak = np.sort(edge, axis=1)[:, -3] / np.maximum(
                        np.max(edge, axis=1), 1.0e-32
                    )
                    if np.max(leak) < 0.001:
                        break
        if D is None:
            return
        loc = vector(s, D, H, 7 if compact else 18 if verify and s.n <= 12 else 10)
        if loc is None:
            return
        s.test(loc)
    s.attempt(60 * s.n, bfgs)
    if verify and 4 <= s.n <= 12 and s.remaining > 900 * s.n:
        alt = s.attempt(s.remaining, _center, D, 376)
        if alt is not None:
            s.test(alt)
            s.attempt(60 * s.n, bfgs)
    s.attempt(25 * s.n, polish)
    return True
