"""Separate a weak interaction between two otherwise independent blocks.

Intersect the two-dimensional spans of the gradients at different anchors.
Equalizing the common normal at a pair of anchors removes the independent
rough part. Fit the remaining square and fractional terms jointly.
"""

import numpy as np
from scipy.optimize import least_squares


class Block:
    def __init__(self, q, u, v):
        self.q = q
        self.u = u
        self.v = v
        self.n = len(u)
        self.m = len(v)
        self.d = q.n

    def pairs(self, U, V):
        pts = np.empty((len(U), self.d))
        pts[:, self.u] = U
        pts[:, self.v] = V
        return self.q.batch(pts)

    def cross(self, U, V):
        n = len(U)
        m = len(V)
        P = np.repeat(U, m, axis=0)
        Q = np.tile(V, (n, 1))
        return self.pairs(P, Q).reshape(n, m)

    def reverse(self):
        return Block(self.q, self.v, self.u)

    def normal(self, count=4, r=5, h=0.000012):
        if getattr(self.q, "tight_links", False):
            count, r = 2, 3
        rng = np.random.default_rng(7524)
        rows = []
        G = []
        eye = np.eye(self.n)
        for i in range(count):
            x = rng.uniform(0.19, 0.81, self.n)
            V = rng.uniform(0.1, 0.9, (r, self.m))
            T = np.array([1.0, 2.0, -1.0, -2.0])
            U = x + (h * T[:, None, None] * eye).reshape(-1, self.n)
            y = self.cross(U, V).reshape(4, self.n, r)
            g = 8 * (y[0] - y[2]) - (y[1] - y[3])
            g -= g.mean(axis=1, keepdims=True)
            W, _a, _ = np.linalg.svd(g, full_matrices=False)
            rows.append(W[:, :2].T)
            G.append(g / np.linalg.norm(g))
        R = np.vstack(rows)
        _, _a, u = np.linalg.svd(R, full_matrices=False)
        g = u[0]
        return g


def anchors(v, count=12):
    # Pair on an affine plane perpendicular to the common interaction.
    rng = np.random.default_rng(9134)
    c = rng.uniform(-0.4, 0.4, (count, len(v)))
    c -= np.outer(c @ v, v)
    c *= np.minimum(1, 0.43 / np.max(abs(c), axis=1))[:, None]
    return c + 0.5


def extract(M, b):
    rng = np.random.default_rng(891)
    X = rng.uniform(0.13, 0.87, (8, M.n))
    V = anchors(b)
    Y = M.cross(X, V)
    Q = Y - Y.mean(axis=1, keepdims=True)
    Q = Q - Q.mean(axis=0)
    _, s, R = np.linalg.svd(Q, full_matrices=False)
    i = R[0].argmin()
    j = R[0].argmax()
    return V[[i, j]], s[1] / s[0]


def improve(N, b, steps=2):
    rng = np.random.default_rng(3086)
    X = rng.uniform(0.08, 0.92, (6, N.n))
    Z = rng.uniform(-0.38, 0.38, (N.m + 3, N.m))
    for i in range(steps):
        v = Z - np.outer(Z @ b, b)
        v *= np.minimum(1, 0.46 / np.max(abs(v), axis=1))[:, None]
        V = 0.5 + v
        h = 2.0e-6
        Y = N.cross(X, V)
        W = Y - Y.mean(axis=0)
        Q = W - W.mean(axis=1, keepdims=True)
        U, a, R = np.linalg.svd(Q, full_matrices=False)
        if a[1] / a[0] < 1.0e-12:
            break
        B = N.cross(X, V + h * b)
        derivative = (B - Y) / h
        P = U[:, 1:].T
        P -= P.mean(axis=1, keepdims=True)
        # Project the infinitesimal correction away from fitted row/column effects.
        H = np.eye(len(Z)) - 1 / len(Z) - np.outer(R[0], R[0])
        coeff = np.einsum("ij,jk,jl->ikl", P @ derivative, H, v).reshape(-1, N.m)
        residual = (P @ W @ H).ravel()
        inc = np.linalg.lstsq(coeff, residual, rcond=1.0e-8)[0]
        if np.linalg.norm(inc) > 0.005:
            break
        b = b + inc
        b /= np.linalg.norm(b)
    return b


def match(N):
    normal = N.reverse().normal()
    b = improve(N, normal, 2)
    V, r = extract(N, b)
    return V, b, r


def regress(Y, t):
    F = Y[:, 0]
    D = Y[:, 1] - F
    o = np.mean(F)
    s = np.std(F)
    p = np.mean(D)
    q = np.std(D)
    y = (F - o) / s
    d = (D - p) / q
    Z = np.polynomial.chebyshev.chebvander(t, 4)
    V = Z[:, :3]
    A = np.column_stack(
        [
            2 * y[:, None] * V,
            2 * y * d,
            2 * y * d * d,
            Z,
            d[:, None] * V,
            (d * d)[:, None] * V,
            d**3,
            d**4,
        ]
    )
    co, _, _, a = np.linalg.lstsq(A, y * y, rcond=1.0e-14)
    resid = np.linalg.norm(A @ co - y * y)
    c2 = co[4] * s / q**2
    c1 = co[3] * s / q - 2 * p * c2
    b0 = co[0] * s + o - p * c1 - p**2 * c2
    return np.array([c1, c2, b0, co[1] * s, co[2] * s, resid, a[-1]])


def matrix(w, n):
    a = np.zeros((n, n))
    a[np.triu_indices(n)] = w
    return (a + a.T) * 0.5


def design(x):
    n = x.shape[1]
    i, j = np.triu_indices(n)
    return x[:, i] * x[:, j]


def scalar(X, d, y, w, J=False):
    n = X.shape[1]
    a, b, c, t, m = w[:5]
    p = w[5 : 5 + n]
    l = w[5 + n : 5 + 2 * n]
    A = matrix(w[5 + 2 * n :], n)
    z = X - p
    r = (z @ A * z).sum(axis=1)
    h = z @ l
    u = r - h
    v = r - 3 * h + 2 * m
    e = np.sqrt(abs(u * v))
    res = e + t * r + a + b * d + c * d * d - y
    if J:
        s = np.sign(u * v) / np.maximum(2 * e, 1.0e-16)
        C = s * (u + v) + t
        D = -s * (3 * u + v)
        grad = np.column_stack(
            [
                np.ones(len(z)),
                d,
                d * d,
                r,
                s * 2 * u,
                -2 * C[:, None] * (z @ A) - D[:, None] * l,
                D[:, None] * z,
                design(z) * C[:, None],
            ]
        )
        return grad
    return res


def probe(N, V, num=34, count=None, seed=682):
    n = N.n
    compact = getattr(N.q, "tight_links", False)
    if compact:
        num = 21
    if count is None:
        count = n + 3 if compact else 2 * n + 3
    rng = np.random.default_rng(seed)
    t = np.cos((np.arange(num) + 0.5) * np.pi / num)
    U = rng.normal(size=(count, n))
    U *= rng.uniform(0.28, 0.475, (count, 1)) / np.max(abs(U), axis=1)[:, None]
    P = (t[:, None] * U[:, None, :]).reshape(-1, n)
    Y = N.cross(0.5 + P, V)
    R = np.stack([regress(y, t) for y in Y.reshape(count, num, 2)])
    G = rng.uniform(-0.43, 0.43, ((1 if compact else 2) * n * (n + 1), n))
    P = np.vstack([P, G])
    Y = np.vstack([Y, N.cross(0.5 + G, V)])
    return U, P, Y, R


def estimate(U, X, Y, R):
    n = X.shape[1]
    # Model the even quadratic part under a square-root ridge.
    ratios = R[:, -2] / np.maximum(R[:, -1], 1.0e-15)
    use = np.argsort(ratios)[: max(n + 1, int(len(R) * 0.75))]
    R = R[use]
    U = U[use]
    f = Y[:, 0]
    z = Y[:, 1] - f
    center = np.mean(f)
    base = np.mean(z)
    sigma = np.std(z)
    d = (z - base) / sigma
    y = f - center
    b, c = np.median(R[:, :2], axis=0)
    b = (b + 2 * c * base) * sigma
    c *= sigma**2
    q0 = (
        np.median(R[:, 2] - R[:, 4]) - center + base * (b / sigma - c * base / sigma**2)
    )
    q1 = np.linalg.lstsq(U, R[:, 3], rcond=None)[0]
    m = np.column_stack([np.ones(len(y)), X, design(X)])
    w = np.linalg.lstsq(m, y - b * d - c * d * d, rcond=None)[0]
    B = matrix(w[n + 1 :], n)
    mu = np.median(2 * R[:, 4] / np.sum(U * (U @ B), axis=1))
    t = mu / (1 - mu)
    p = -0.5 * np.linalg.solve(B, q1) / mu
    A = B * (1 - mu)
    l = -0.5 * w[1 : 1 + n] - B @ p
    m = w[0] - q0 - p @ A @ p - 2 * l @ p
    w0 = np.r_[q0 - t * p @ A @ p, b, c, t, m, p, l, w[n + 1 :] * (1 - mu)]

    def fun(w, J=False):
        return scalar(X, d, y, w, J)

    # Samples far from the singular sheets are sufficient to initialize the fit.
    sol = least_squares(
        fun,
        w0,
        jac=lambda w: fun(w, True),
        method="lm",
        x_scale="jac",
        ftol=1.0e-13,
        xtol=1.0e-14,
        gtol=1.0e-13,
        max_nfev=80,
    )
    w = sol.x
    err = np.linalg.norm(sol.fun) / np.linalg.norm(y)
    p = w[5 : 5 + n]
    return 0.5 + p, err, w


def smooth_origin(M):
    V, b, _r = match(M)
    T = probe(M, V)
    x, err, w = estimate(*T)
    return x, err, w, V, b
