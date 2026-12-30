"""Separate interacting rough and smooth ridges with overlapping radial terms.

We use a low rank model for the interaction between two tangent spaces.
The shared component of their cross-curvature allows comparing two
slices while holding the endpoint of the overlap fixed. On each side
the resulting curvature space is approximately tridiagonal in a common
frame. Recover this frame starting at the endpoint. A local tangency
test on each neighboring pair estimates its center and shear. Refine the
joint center with successively shorter reflected chords.
"""

import numpy as np
import scipy.linalg as la

from .._local import curvature
from .._search import UnreliableModel
from . import _carrier_planes as cp
from . import _coupled_axes as ca
from . import _oblique_waves as ow
from . import _tangents as tg
from ._congruence import Slice
from ._oblique import feasible


def measure(s, x, U, k=3, h=2.2e-5, seed=848, amp=0.097, cut=0.000045):
    rng = np.random.default_rng(seed)
    m = len(U)
    hits = []
    sites = []
    for attempt in range(k + 12):
        t = rng.uniform(-amp, amp, m) @ U
        y = x + t
        V = rng.choice([-1.0, 1.0], (7, m)) @ U * 0.8
        u = s.test(y)
        a, b, c, d = (
            s.batch(y + h * np.vstack([V, -V, 2 * V, -2 * V])).reshape(4, -1) - u
        )
        err = la.norm(a + b - 0.25 * (c + d)) / la.norm(a + b)
        if err > 0.002:
            continue
        if not hits:
            Y = curvature(Slice(s, U.T, y), np.full(m, 0.5), h)[0]
            _r, A, N = la.svd(Y)
            J = N[A > A[0] * cut]
            if len(J) < 12 or len(J) > m - 2:
                raise UnreliableModel
            I = N[len(J) :] @ U
            B = J @ U
            hits.append(J @ Y @ J.T)
        else:
            if len(hits) == 1:
                z = 0.000038
                g = s.batch(y + z * I) + s.batch(y - z * I) - 2 * u
                if max(abs(g)) > 5.0e-6 * z * z * A[0]:
                    M = curvature(Slice(s, I.T, y), np.full(len(I), 0.5), z)[0]
                    a, d = la.eigh(M)
                    use = abs(a) > 1.0e-5 * A[0]
                    J = np.vstack([J, d[:, use].T @ N[len(J) :]])
                    I = d[:, ~use].T @ I
                    B = J @ U
                    hits[0] = J @ Y @ J.T
            hits.append(curvature(Slice(s, B.T, y), np.full(len(B), 0.5), h)[0])
        sites.append(y)
        if len(hits) == k:
            break
    if len(hits) < k:
        raise UnreliableModel
    return np.stack(hits), B, I, A, sites


def common(H, B):
    def test(i, j):
        P = ow.pencil(H[[i, j]])
        Y = P @ H
        a = np.linalg.svd(Y.transpose(1, 0, 2), compute_uv=False)
        ratio = la.norm(a[:, 1:], axis=1) / a[:, 0]
        return P, ratio

    return [test(i, j) for i, j in [(0, 1), (1, 2), (2, 0)]]


def selection(H, B):
    records = []
    for P, r in common(H, B):
        pe = np.where(r < 0.0038)[0]
        V = P[pe]
        v = la.svd(V, compute_uv=False)
        if len(v) and min(v) > 0.32:
            records.append((P, r, pe))
    if not records:
        raise UnreliableModel
    P, r, pe = max(records, key=lambda a: (len(a[2]), -max(a[1][a[2]], default=0)))
    return P @ B, pe, r


def separate_blocks(H, U):
    n = len(U)
    if not 6 <= n <= 25:
        raise UnreliableModel
    r, t = np.triu_indices(n, 1)
    E = np.eye(n * n).reshape(-1, n, n)
    V = E[:, None, :, :] @ H
    V -= V.transpose(0, 1, 3, 2).copy()
    F = V[:, :, r, t].reshape(n * n, -1)
    a, _b, _c = la.svd(F, full_matrices=False)
    Q = a[:, -2].reshape(n, n)
    g, _X = la.eig(Q)
    i = np.argsort(g.real)
    k = np.argmax(np.diff(g.real[i])) + 1
    if k > n // 2:
        k = n - k
        i = i[::-1]
    if k < 3 or k > 9:
        raise UnreliableModel
    l, h = [np.mean(g.real[z]) for z in (i[:k], i[k:])]
    return la.svd(Q - h * np.eye(n))[2][:k] @ U, la.svd(Q - l * np.eye(n))[2][
        : n - k
    ] @ U


def group_axes(s, P, B, H, sites, K, e, h=0.000022, num=2):
    if not 4 <= len(e) < len(P) - 5:
        raise UnreliableModel
    V = P[e]
    t = np.arange(-3.0, 4.0) * 0.0178
    y = s.batch((0.5 + t[:, None, None] * V).reshape(-1, s.n)).reshape(len(t), -1)
    a = np.max(abs(y - y[3]), axis=0)
    S = e[a > np.max(a) * 0.095]
    R = e[a <= np.max(a) * 0.095]
    D, E, F = ow.split(H, P, B, S, R)
    M = F @ B.T @ H @ B @ F.T
    T, X = separate_blocks(M, F)
    if len(T) != len(K) or len(X) < 3:
        raise UnreliableModel
    W = np.vstack([D, E, X])
    A = W @ B.T @ H[:num] @ B @ W.T
    Y = np.array([tg.cross(s, y, W, K, h) for y in sites[:num]])
    Q = ow.link(W, K, A, Y)
    if len(Q) != len(T):
        raise UnreliableModel
    return T, Q, X, E, D


def prepare(s, T, Q, h=8.0e-6, k=13):
    W, Y = matrices(s, T, Q, h=h, count=k)
    J, b, c, f = best(W, Y)
    if f > 0.0001:
        scale = 1.0 / np.maximum(la.norm(W, axis=(1, 2)), la.norm(Y, axis=(1, 2)))
        J, b, c, f = best(W * scale[:, None, None], Y * scale[:, None, None], num=24)
    if f > 0.005:
        # A single contaminated stencil may spoil the tangent frame.
        # Check the low-rank factorization on leave-one-out subsets.
        for j in range(len(W)):
            keep = np.arange(len(W)) != j
            w = scale[keep, None, None]
            update = best(W[keep] * w, Y[keep] * w, num=26)
            if update[-1] < f:
                J, b, c, f = update
                if f < 1.0e-4:
                    break
    return Q - J.T @ T, b, c, f


def setup(s, r=13):
    x = 0.5 + np.random.default_rng(114).uniform(-0.027, 0.027, s.n)
    K, U = ow.accuracy(
        s, x, s.eye, None, h=4.0e-13, r=r, num=8, thr=0.056, balanced=True
    )
    if not 3 <= len(K) <= 6:
        raise UnreliableModel
    M, B, I, _l, sites = measure(s, x, U, cut=0.000081)
    P, e, _y = selection(M, B)
    T, Q, X, R, S = group_axes(s, P, B, M, sites, K, e)
    return T, Q, X, R, S, I


def sub(s, p, T, Q, h=1.1e-5):
    n = len(T)

    D = np.vstack([T, Q])
    i, j = np.triu_indices(n)
    t, r = np.indices((n, len(Q))).reshape(2, -1)
    a = np.r_[i, t]
    b = np.r_[j, n + r]
    P = h * np.vstack([np.zeros(s.n), D, D[a] + D[b]])
    y = s.batch(p + np.vstack([P, -P])).reshape(2, -1).sum(axis=0)
    z = (y[1 + len(D) :] - y[1 + a] - y[1 + b] + y[0]) / (2 * h**2)
    W = np.zeros((n, n + len(Q)))
    W[a, b] = z
    W[j, i] = W[i, j]
    H, Y = np.split(W, [n], axis=1)
    return H, Y


def matrices(s, T, Q, h=6.0e-6, seed=835, count=14):
    rng = np.random.default_rng(seed)
    Z = 0.5 + rng.uniform(-0.142, 0.142, (count, s.n))
    return tuple(map(np.array, zip(*(sub(s, z, T, Q, h=h) for z in Z))))


def initial(W, R, it=10):
    n, m = R.shape[1:]
    X = la.lstsq(W.reshape(-1, n), R.reshape(-1, m))[0]
    for i in range(it):
        E = R - W @ X
        _u, _a, v = la.svd(E.reshape(-1, n * m), full_matrices=False)
        U, _s, V = la.svd(v[0].reshape(n, m))
        b, c = U[:, 0], V[0]
        A = (E @ c @ b)[:, None, None] * np.outer(b, c)
        X = la.lstsq(W.reshape(-1, n), (R - A).reshape(-1, m))[0]
    return X, b, c


def calc(E, b, c):
    B = la.null_space(b[None])
    C = la.null_space(c[None])
    g = B.T @ E @ C
    u, s, v = np.linalg.svd(g)
    den = s[:, 0]
    alpha = np.sum((b @ E @ C) * v[:, 0, :], axis=1)
    beta = np.sum((E @ c @ B) * u[:, :, 0], axis=1)
    a = E @ c @ b - alpha * beta / np.maximum(den, 1.0e-12)
    return a


def best(W, R, num=12, reg=0.00001):
    n, m = R.shape[1:]
    X, b, c = initial(W, R)
    dim = n * m + n + m
    a = calc(R - W @ X, b, c)
    for i in range(num):
        E = R - W @ X
        Q = E - a[:, None, None] * np.outer(b, c)
        U, _w, V = np.linalg.svd(Q)
        L = U.transpose(0, 2, 1)[:, 1:]
        P = V[:, 1:]
        Z = L @ Q @ P.transpose(0, 2, 1)
        A = np.einsum("qua,qvb->quvab", L @ W, P)
        D = (L @ b)[:, :, None] * (P @ c)[:, None, :]
        C = np.einsum("quv,qk->quvk", D, np.eye(len(a)))
        F = (a[:, None, None, None] * (P @ c)[:, None, :, None]) * L[:, :, None, :]
        J = (a[:, None, None, None] * (L @ b)[:, :, None, None]) * P[:, None, :, :]
        M = np.concatenate([A.reshape(*D.shape, n * m), F, J, C], axis=-1)
        z = Z.ravel()
        B = M.reshape(len(z), -1)
        weight = la.norm(B, axis=0)
        weight[weight == 0] = 1
        step = la.lstsq(B / weight, z, cond=reg)[0] / weight
        dx, db, dc, da = np.split(step, [n * m, n * m + n, dim])
        h = 1.0
        base = la.norm(Z)
        while h > 1.0e-4:
            Xn = X + h * dx.reshape(n, m)
            bn = b + h * db
            cn = c + h * dc
            an = a + h * da
            Y = R - W @ Xn - an[:, None, None] * np.outer(bn, cn)
            err = la.norm(np.linalg.svd(Y, compute_uv=False)[:, 1:])
            if err < base:
                break
            h *= 0.5
        X = Xn
        b = bn
        c = cn
        a = an
        if h < 1.0e-4 or base - err < 0.000001 * base:
            break
    return X, b / la.norm(b), c / la.norm(c), err / la.norm(R)


def axes(M):
    """Use the only coupling between adjacent subspaces to extend the frame."""
    k, n, _ = M.shape
    _a, e, v = la.svd(M.reshape(k, -1), full_matrices=False)
    d = 2 * n - 1
    V = v[:d].reshape(d, n, n)

    def edge(Z):
        # Find the unique cross term between the inside and outside
        X = la.null_space(Z.T)
        U = la.svd((X.T @ V @ X).reshape(d, -1), full_matrices=True)[0]
        T = U[:, 2 * X.shape[1] - 1 :].T @ V.reshape(d, -1)
        F = Z.T @ T.reshape(-1, n, n) @ X
        B = la.svd(F.transpose(1, 0, 2).reshape(Z.shape[1], -1), full_matrices=False)[
            0
        ][:, 0]
        A = la.svd(F.reshape(-1, X.shape[1]), full_matrices=False)[2][0]
        return Z @ B, X @ A

    return V, e, edge


def frame(M, b):
    V, e, edge = axes(M)
    n = len(b)
    Z = b[:, None]
    R = []
    for j in range(1, n):
        a, t = edge(Z)
        R.append(a)
        Z = np.c_[Z, t]
    D = np.eye(n * n).reshape(-1, n, n)
    D = (D + D.transpose(0, 2, 1)) * 0.5
    L = (
        D.reshape(n * n, -1) - V.reshape(len(V), -1).T @ V.reshape(len(V), -1)
    ).reshape(-1, n, n)
    B = np.vstack([L @ R[-1], R[-2], R[-1]])
    a = la.svd(B, full_matrices=False)[2][-1]
    h = 2 * (a @ L @ R[-2])
    u = a - ((a @ L @ a) @ h) / (h @ h) * R[-2]
    R.append(u / la.norm(u))
    return np.array(R), e


def select(s, T, B, c, seed=921, r=16, h=7.0e-6, num=15):
    n = len(T)
    rng = np.random.default_rng(seed)
    J = la.null_space(c[None]).T @ B
    D = rng.uniform(-0.14, 0.14, (num, len(J))) @ J
    T0 = rng.uniform(-0.14, 0.14, (r, n)) @ T
    Y = s.batch((0.5 + T0[:6, None] + D).reshape(-1, s.n)).reshape(6, num)
    Z = Y - Y.mean(0)
    Z -= Z.mean(1)[:, None]
    V = la.svd(Z, full_matrices=False)[2][0]
    u, v = D[V.argmax()], D[V.argmin()]
    M = []
    for t in T0:
        a = curvature(Slice(s, T.T, 0.5 + t + u), np.full(n, 0.5), h)[0]
        b = curvature(Slice(s, T.T, 0.5 + t + v), np.full(n, 0.5), h)[0]
        M.append(a - b)
    M = np.array(M)
    return M / la.norm(M, axis=(1, 2))[:, None, None], D[[V.argmax(), V.argmin()]]


def wedge(s, A, C, r, w, h=4.8e-6, seed=746):
    """Remove affine terms from the tangency equations on each grid."""
    n = len(A)
    rng = np.random.default_rng(seed)
    coeff = []
    for i in range(1, n):
        a, b = A[i], A[i - 1]
        M = np.linspace(-w, w, r)[None, :] + rng.uniform(-0.05, 0.05, (2, r))
        x, y = np.meshgrid(*M, indexing="ij")
        D = x[:, :, None] * a + y[:, :, None] * b
        P = 0.5 + D[:, :, None, :] + C
        g = s.batch(
            (P[:, :, :, None] + h * np.array([a, b, -a, -b])).reshape(-1, s.n)
        ).reshape(r, r, 2, 2, 2)
        u, v = np.moveaxis(
            (g[:, :, 0, 0] - g[:, :, 0, 1]) - (g[:, :, 1, 0] - g[:, :, 1, 1]), 2, 0
        )
        X, Y = np.linalg.qr(np.stack([M, np.ones_like(M)], axis=-1))[0]
        L = np.eye(r) - X @ X.T
        R = np.eye(r) - Y @ Y.T
        Z = np.stack([x * v, y * v - x * u, -v, -y * u, u])
        J = (L @ Z @ R).reshape(5, -1)
        k, z, t, p = la.lstsq(J[1:].T, -J[0])[0]
        beta = t - k * k
        c = (p - k * z) / beta
        e = la.norm(J[0] + np.array([k, z, t, p]) @ J[1:]) / la.norm(J[0])
        coeff.append([k, z, c, beta, e])
    return np.array(coeff)


def secants(s, x, L, X, T, Q, seed=719, k=3):
    rng = np.random.default_rng(seed)
    d, a, b, c = map(len, [L, X, T, Q])
    n = d + a
    m = n + b
    U = np.vstack([L, X, T, Q])
    steps = np.repeat([0.0082, 0.0013, 0.0012, 0.00125], [d, a, b, c])
    D = steps[:, None] * U
    p, q = np.triu_indices(d, 1)
    i, j = np.indices((d, a + b + c)).reshape(2, -1)
    r, t = np.indices((a, b + c)).reshape(2, -1)
    aa = np.r_[p, i, d + r]
    bb = np.r_[q, d + j, n + t]
    y = x + rng.uniform(-0.081, 0.081, (k, s.n))
    F = y[:, None, :] + np.vstack([np.zeros(s.n), D])
    V = s.batch(F.reshape(-1, s.n)).reshape(k, -1)
    R = s.batch((y[:, None, :] + D[aa] + D[bb]).reshape(-1, s.n)).reshape(k, -1)
    H = np.zeros((k, m + c, m))
    H[:, bb, aa] = ((R - V[:, 1 + aa]) - (V[:, 1 + bb] - V[:, [0]])) / (
        steps[aa] * steps[bb]
    )
    h = 1.0e-6
    A = s.batch(
        (
            np.vstack([F[:, 1 : 1 + d], y[:, None] + np.zeros_like(L)])[:, :, None, :]
            + np.array([h, -h])[None, None, :, None] * L[None, :, None, :]
        ).reshape(-1, s.n)
    ).reshape(2, k, d, 2)
    P = A[0] - A[1]
    H[:, np.arange(d), np.arange(d)] = (P[:, :, 0] - P[:, :, 1]) / (2 * h * steps[:d])
    for u, v, w in [(d, n, n), (n, m, m + c)]:
        Z = np.concatenate([F[:, [0]], F[:, u + 1 : w + 1]], axis=1)
        A = h * U[u:v]
        B = s.batch((Z[:, :, None] + np.vstack([A, -A])).reshape(-1, s.n)).reshape(
            k, w - u + 1, 2, v - u
        )
        G = (B[:, :, 0] - B[:, :, 1]) / (2 * h)
        H[:, u:w, u:v] = (G[:, 1:] - G[:, [0]]) / steps[None, u:w, None]
    return H


def correction(H, d, a, b, c):
    k = len(H)
    n = d + a
    m = n + b
    V = np.zeros((m + c, m))
    i, j = np.triu_indices(d, 1)
    G = np.stack([H[:, i, i], H[:, j, j]], axis=-1)
    r = (np.linalg.pinv(G.transpose(1, 0, 2)) @ H[:, j, i].T[:, :, None])[:, :, 0]
    V[j, i] = r[:, 0]
    V[i, j] = r[:, 1]

    def fix(C, D, Y):
        e, f = C.shape[-1], D.shape[-1]
        ia, ib = C.shape[-2], D.shape[-2]
        P = np.einsum("kui,vj->kuvji", C, np.eye(ib)).reshape(k * ia * ib, ib * e)
        R = np.einsum("kvj,ui->kuvij", D, np.eye(ia)).reshape(k * ia * ib, ia * f)
        x = la.lstsq(np.hstack([P, R]), Y.reshape(-1))[0]
        return x[: ib * e].reshape(ib, e), x[ib * e :].reshape(ia, f)

    for u, v, w in [(d, n, n), (n, m, m + c)]:
        C = H[:, u:w, u:v]
        r = np.arange(d)
        l = H[:, r, r].T[:, :, None, None] * np.eye(w - u)
        M = np.concatenate([l, np.broadcast_to(C, (d, *C.shape))], axis=-1).reshape(
            d, k * (w - u), -1
        )
        z = H[:, u:w, :d].transpose(2, 0, 1).reshape(d, -1)
        x = (np.linalg.pinv(M) @ z[:, :, None])[:, :, 0]
        V[u:w, :d] = x[:, : w - u].T
        V[:d, u:v] = x[:, w - u :]
    P, R = fix(H[:, d:n, d:n], H[:, n:, n:m], H[:, n:, d:n].transpose(0, 2, 1))
    V[n:, d:n] = P
    V[d:n, n:m] = R
    return V


def repair(s, x, S, R, X, T, Q, k=3, seed=719):
    L = np.vstack([S, R])
    U = np.vstack([L, X, T, Q])
    H = secants(s, x, L, X, T, Q, seed=seed, k=k)
    V = correction(H, *map(len, [L, X, T, Q]))
    W = U - V @ U[: -len(Q)]
    W = W / la.norm(W, axis=1)[:, None]
    return np.split(W, np.cumsum(list(map(len, [S, R, X, T]))))


def improve(s, p, U, V, m, r, h, rng):
    u = rng.uniform(-1.0, 1.0, (m, len(U))) @ U
    v = rng.uniform(-1.0, 1.0, (2, m, len(V))) @ V
    X = p + r * (u + v)
    d = s.batch((p + r * (v - u)).reshape(-1, s.n)).reshape(2, m)
    Y = s.batch(
        (X[:, :, None, :] + np.vstack([np.zeros(s.n), h * U])).reshape(-1, s.n)
    ).reshape(2, m, -1)
    f, g = Y[0] - Y[1], d[0] - d[1]
    A = (f[:, 1:] - f[:, [0]]) / h
    b = (g - f[:, 0]) * 0.5
    y = la.lstsq(A, b)[0]
    return y @ U


def preliminary(s, p, T, Q, X, R, S, I, num=129, cap=3):
    r, h = ow.fast(s, np.full(s.n, 0.5), R, S, num)
    y = feasible(p + r @ R + h @ S, np.vstack([X, I]), 0.18)
    from ._align import prior

    # Leave the sharp intersection while estimating the angular component.
    # Work near the interior and cancel this auxiliary offset afterwards.
    y = y + 0.5 * (prior(y, X, 8) - y)
    U = np.vstack([T, Q])
    shift = 0.01 * (np.cos(np.arange(len(U)) * 2.243 + 0.5) @ U)
    z = y + cp.trace(s, y + shift, X, cap=cap, radius=0.1) @ X
    H = ow.hessian_axes(s.echo_metric, X)
    z = feasible(z, I, 0.173)
    z = ow.point(s, z, H, 0.00033, 14)
    z = ow.interpolate(s, z, S, R, 7e-05)
    return z, H


def aim(s, z, T, Q, seed=477, steps=None):
    if steps is None:
        steps = [(r, 12) for r in (0.087, 0.018, 0.002, 0.0002, 1.4e-5)]
    rng = np.random.default_rng(seed)
    for r, m in steps:
        step = 0.0
        for A, B in [(T, Q), (Q, T)]:
            v = improve(s, z, A, B, m, r, 0.00014 * r, rng)
            if la.norm(v) < 0.18 * r:
                step = step + v
        z = z + step
    return z


def close(s, y, T, Q, X, R, S, I, H):
    u = np.cos(np.arange(len(T)) * 2.243 + 0.5) @ T
    for delta, shift in [(7.0e-6, 0.0017), (6.0e-7, -0.000381)]:
        y = ow.interpolate(s, y + shift * u, S, R, delta) - shift * u
    y = ow.point(s, y + 0.000019 * u, H, 2.3e-8, 8) - 0.000019 * u
    return y


def exact(s, y, T, scale=5.0e-11):
    a = s.batch(y + scale * T) - s.test(y)
    j = np.argmax(a)
    x, _h = ca.cr.snap(s, y, T[j], h=scale, rounds=12)
    rng = np.random.default_rng(741)
    s.batch(
        x
        + rng.normal(size=(95, s.n))
        * rng.uniform(0.2, 3.0, (95, 1))
        * np.finfo(float).eps
    )
    return x


def tail(s, p, T, Q, num=14, seed=943):
    rings = (2e-05, 2e-06, 2e-07)
    width = 4 * (len(T) + len(Q) + 2)
    m = min(num, int((s.remaining - 190) // (width * len(rings))))
    m = max(len(T) + len(Q) + 2, m)
    for i, r in enumerate(rings):
        h = r * (0.00015 if i < 2 else 0.00024)
        y, e = ca.meet(s, T, Q, m, seed + i, r, h)(p)
        if e < 0.14 * r:
            p = y
    return p


def polish(s, A, C, t, k=3, r=0.149):
    """Weight neighboring centers by precision and correct reflection errors."""
    y = np.r_[t[0, 2], t[:, 1]].copy()
    w = np.maximum(t[:, 4], 1.0e-8) ** -2
    y[1:-1] = (t[:-1, 1] * w[:-1] + t[1:, 2] * w[1:]) / (w[:-1] + w[1:])
    y[-1] = t[-1, 1]
    shear = t[-1, 0] if abs(t[-1, 0]) > 0.0026 else 0.0
    D = A.copy()
    D[-2] -= shear * D[-1]
    z = y.copy()
    offsets = 0.083 * np.sin(np.arange(len(y)) * 1.7)
    x = 0.5 + (offsets + y) @ D - offsets[:, None] * D
    dirs = np.linspace(0.36, 1.0, k)
    radius = np.maximum(
        0.014,
        np.minimum(
            r,
            np.min(
                (0.495 - abs(x[:, None] + C - 0.5))
                / np.maximum(1.0e-14, abs(D[:, None])),
                axis=(1, 2),
            ),
        ),
    )
    offsets = np.r_[dirs, -dirs][None, :, None] * radius[:, None, None] * D[:, None, :]
    for i in range(2):
        P = x[:, None, :] + offsets
        L = P + 0.000018 * D[:, None]
        values = s.batch(
            (np.stack([P, L])[:, :, :, None] + C).reshape(-1, s.n)
        ).reshape(2, len(A), 2, k, 2)
        V = values[..., 0] - values[..., 1]
        a, b = V[:, :, 0] - V[:, :, 1]
        d = b - a
        step = -0.000018 * np.sum(a * d, axis=1) / np.sum(d * d, axis=1)
        step = np.clip(step, -0.008, 0.008)
        x = x + step[:, None] * D
        z += step
    return z @ D


def locate(s, U, V, i, j, k, h, m, w):
    M, C = select(s, U, V, j, r=k, h=h)
    Z, _e = frame(M, i)
    if np.linalg.cond(Z) > 4.0:
        raise UnreliableModel
    A = la.inv(Z).T @ U
    a = wedge(s, A, C, m, w)
    return polish(s, A, C, a)


def explore(s):
    if not ca.screen(s):
        return False
    T, Q, X, R, S, I = setup(s)
    Q, i, j, f = prepare(s, T, Q, h=9.0e-6, k=14)
    if f > 0.005:
        raise UnreliableModel
    p = 0.5 + locate(s, T, Q, i, j, 13, 1.9e-5, 5, 0.365)
    p = p + locate(s, Q, T, j, i, 15, 7.4e-5, 6, 0.31)
    S, R, X, T, Q = repair(s, np.full(s.n, 0.5), S, R, X, T, Q)
    z, H = preliminary(s, p, T, Q, X, R, S, I)
    y = aim(s, z, T, Q)
    y = close(s, y, T, Q, X, R, S, I, H)
    p = tail(s, y, T, Q)
    exact(s, p, T)
    return True
