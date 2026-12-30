"""Fit a radial mixture through a family of parallel two-dimensional planes.

Eliminate the linear trend coefficients before updating the projected
centers and their unknown distances to the plane. From the anchor plane
to its parallel translates, the homogeneous term of highest degree is
unchanged. Fit only lower degrees on the translates. This leaves one
missing coordinate per center on each new plane.
"""

import itertools

import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import least_squares
from scipy.special import softmax

from .._search import UnreliableModel
from ._modulation import refine


def basis(t, deg):
    n = t.shape[1]
    r = t[:, 0] * 0 + 1
    v = [r]
    for k in range(1, deg + 1):
        for ids in itertools.combinations_with_replacement(range(n), k):
            v.append(np.prod(t[:, ids], axis=1))
    return np.stack(v, axis=1)


def matrix(n, seed):
    """Balanced directions allow a broad span within the unit box."""
    rng = np.random.default_rng(seed)
    D = rng.choice([-1.0, 1.0], (2, n))
    D[1] = D[0] * rng.permutation(np.r_[np.ones(n // 2), -np.ones(n - n // 2)])
    D /= np.sqrt(n)
    if n % 2:
        D[1] -= D[0] @ D[1] * D[0]
        D[1] /= np.linalg.norm(D[1])
    return D


def xy(s, D, N=360, seed=421, f=0.43):
    n = s.n
    k = len(D)
    rng = np.random.default_rng(seed)
    T = rng.normal(size=(N, k))
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    T *= rng.uniform(0.05, 1.0, size=(N, 1)) ** 0.7
    sc = 0.21 * np.sqrt(n)
    T *= (
        f
        / sc
        / np.maximum(
            np.max(abs(T @ D), axis=1, keepdims=True)
            / np.linalg.norm(T, axis=1, keepdims=True),
            1.0e-15,
        )
    )
    X = 0.5 + sc * T @ D
    y = s.batch(X)
    return T, y


def evalu(T, u):
    k = T.shape[1]
    r = T[:, None, :] - u[None, :, :k]
    q = np.sum(r * r, axis=2) + np.exp(u[:, k])
    a = np.exp(u[:, k + 1])
    g = -q * a - 0.5 * np.log(q)
    w = softmax(g, axis=1)
    d = np.concatenate(
        [
            r * (2 * a + 1 / q)[:, :, None],
            -(a + 0.5 / q)[:, :, None] * np.exp(u[None, :, k : k + 1]),
            -q[:, :, None] * a[:, None],
        ],
        axis=2,
    )
    return w, d


def linearmodel(A, y):
    scale = np.maximum(np.linalg.norm(A, axis=0), 1.0e-14)
    Q, R = np.linalg.qr(A / scale)
    c = solve_triangular(R, Q.T @ y, check_finite=False) / scale
    if not np.isfinite(c).all():
        raise UnreliableModel
    return c, Q


def crossframe(s, D, N=120, h=0.21, seed=789):
    n = s.n
    sc = 0.21 * np.sqrt(n)
    rng = np.random.default_rng(seed)
    B = null_space(D).T
    B = np.linalg.qr(rng.normal(size=(len(B), len(B))))[0] @ B
    h = min(h, 0.159 / (np.max(abs(B)) * sc))
    if n >= 65:
        # Successive rings cover both high and low gradients.
        t = np.arange(N)
        m = N // 10
        theta = 2 * np.pi * ((t % m) / m + (t // m) * 0.09549)
        radius = (0.02 + 0.96 * ((t // m + 0.5) / np.ceil(N / m))) ** 0.75
        T = np.column_stack([np.cos(theta), np.sin(theta)])
        margin = np.maximum(0.498 - h * sc * np.max(abs(B), axis=0), 0.1)
        T *= radius[:, None] / (sc * np.max(abs(T @ D) / margin, axis=1, keepdims=True))
    else:
        T = rng.normal(size=(N, len(D)))
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        margin = np.maximum(0.498 - h * sc * np.max(abs(B), axis=0), 0.1)
        T *= rng.uniform(0.032, 1.0, (N, 1)) ** 0.65 / (
            sc * np.max(abs(T @ D) / margin, axis=1, keepdims=True)
        )
    X = 0.5 + sc * (h * B[:, None, :] + T @ D)
    Y = s.batch(X.reshape(-1, n)).reshape(n - 2, -1)
    return T, Y, B, h


def training(s, D, N=350, seed=421, f=0.425):
    T, Y = xy(s, D, N, seed, f)
    mu = Y.mean()
    dev = Y.std()
    return T, (Y - mu) / dev, mu, dev


def terms(T0, Y0, u, T, degs=(2, 2, 8)):
    W, _ = evalu(T0, u)
    src = [basis(T0, d) for d in degs]
    A = np.column_stack([z * W[:, i, None] for i, z in enumerate(src)])
    c, _ = linearmodel(A, Y0)
    end = np.cumsum([0] + [z.shape[1] for z in src])
    return np.stack(
        [basis(T, d) @ c[end[i] : end[i + 1]] for i, d in enumerate(degs)], axis=1
    )


class Angular:
    def __init__(self, T, Y, degs=(2, 2, 8)):
        self.T = T
        self.y = Y
        self.P = [np.linalg.qr(basis(T, d))[0] for d in degs]
        self.end = np.cumsum([0] + [A.shape[1] for A in self.P])

    def calc(self, u):
        w, J = evalu(self.T, u.reshape(3, -1))
        X = np.column_stack([P * w[:, i, None] for i, P in enumerate(self.P)])
        c, Q = linearmodel(X, self.y)
        V = np.stack(
            [self.P[i] @ c[self.end[i] : self.end[i + 1]] for i in range(3)], axis=1
        )
        y = np.sum(w * V, axis=1)
        G = (J * (w * (V - y[:, None]))[:, :, None]).reshape(len(y), -1)
        return y - self.y, G - Q @ (Q.T @ G)

    def solve(self, u, iters=70, sc=1.0):
        self.last = None

        def both(x):
            if self.last is None or np.any(x != self.last):
                self.last = x.copy()
                self.data = self.calc(x)
            return self.data

        lo = np.tile([-1.4, -1.4, -2.65, -3.35], 3)
        hi = np.tile([1.4, 1.4, 1.31, 3.1], 3)
        r = least_squares(
            lambda x: both(x)[0],
            np.clip(u.flatten(), lo + 1e-6, hi - 1e-6),
            jac=lambda x: both(x)[1],
            bounds=(lo, hi),
            max_nfev=iters,
            xtol=1.0e-9,
            gtol=2.0e-13,
            ftol=1.0e-10,
            x_scale=sc,
        )
        return r.x.reshape(3, -1), np.std(r.fun), r.nfev


def starts(n, m=12, seed=714):
    rng = np.random.default_rng(seed)
    for i in range(m):
        V = np.zeros((3, 4))
        V[:, -1] = np.log([7.5, 1.25, 0.4])
        if i == 1:
            V[:, -1] = np.log([4.0, 1.6, 0.45])
        if i > 1:
            V[:, :2] = rng.normal(size=(3, 2)) * min(0.24, 1.0 / np.sqrt(n))
            V[:, 2] = rng.normal(size=3) * 0.18
            V[:, -1] += rng.normal(size=3) * 0.26
        yield V


def estimate(s, N=320, planes=5, trials=11):
    bestscore = np.inf
    best = None
    for j in range(planes):
        D = matrix(s.n, 55 + 421 * j)
        T, Y, mu, dev = training(s, D, N=N, seed=421 + 109 * j)
        F = Angular(T, Y)
        if j == 0:
            # A single low-degree trend leaves no reliable evidence for
            # separate radial envelopes. Keep the local search budget.
            Q = F.P[-1]
            if np.linalg.norm(Y - Q @ (Q.T @ Y)) < 2.0e-7 * np.linalg.norm(Y):
                return
        for v in starts(s.n, trials, 714 + 185 * j):
            w, loss, _ = F.solve(v)
            if w[0, -1] < w[1, -1]:
                w = w[[1, 0, 2]]
            if w[0, -1] < np.max(w[1:, -1]) + 0.4 or w[0, 2] < -2.42 or w[0, 2] > 1.12:
                continue
            if loss >= bestscore:
                continue
            J = F.calc(w)[1]
            uncertainty = np.linalg.norm(np.linalg.pinv(J, rcond=1.0e-12)[:4]) * loss
            score = loss * (1.0 + min(18, 4 * uncertainty))
            if score < bestscore:
                bestscore = score
                best = (D, T, Y, mu, dev, w, loss)
            if score < 1.2e-9 and uncertainty < 0.025:
                return best
        if bestscore < 4.2e-9:
            break
    return best


def spread(T, Y, h, u, V0, degs=(1, 1, 7)):
    k = T.shape[1]
    dim = len(Y) + 2
    Z = [np.linalg.qr(basis(T, d))[0] for d in degs]
    Q = np.sum((T[:, None, :] - u[:, :k]) ** 2, axis=2) + np.exp(u[:, k]) + h * h
    a = np.exp(u[:, -1])
    end = np.cumsum([0] + [z.shape[1] for z in Z])
    limit = np.minimum(0.995 * np.exp(0.5 * u[:, k]), 2.8 / np.sqrt(dim))

    def term(z, y):
        q = np.maximum(Q - 2 * h * z, 1.0e-5)
        w = softmax(-a * q - 0.5 * np.log(q), axis=1)
        A = np.column_stack([z * w[:, i, None] for i, z in enumerate(Z)])
        c, U = linearmodel(A, y - np.sum(V0 * w, axis=1))
        V = V0 + np.stack([Z[i] @ c[end[i] : end[i + 1]] for i in range(3)], axis=1)
        yp = np.sum(V * w, axis=1)
        G = (V - yp[:, None]) * (2 * a + 1 / q) * w * h
        return yp - y, G - U @ (U.T @ G)

    def single(y):
        z = np.zeros(3)
        r, J = term(z, y)
        for it in range(15):
            p = np.linalg.lstsq(
                J, r, rcond=3.0e-3 if it < 2 else 1.0e-5 if it < 4 else 1.0e-9
            )[0]
            x = np.linalg.norm(p)
            if x < 3.0e-7 and it >= 4:
                break
            p = np.clip(p, -0.22, 0.22)
            for j in range(6):
                zn = np.clip(z - p, -limit, limit)
                rn, Jn = term(zn, y)
                if rn @ rn < r @ r:
                    break
                p *= 0.32
            if rn @ rn >= r @ r:
                if it < 4:
                    continue
                break
            z = zn
            r = rn
            J = Jn
        return z

    return np.stack([single(y) for y in Y])


def rotate(s, spec, z, B, count=310, tries=2, amount=0.14, nodes=100, seed=469):
    D, _, _, _, _, w, _ = spec
    d = s.n
    b = np.sqrt(np.exp(w[:, 2]))
    P = (
        w[:, :2] @ D
        + (z * np.minimum(1.0, b / np.maximum(1.0e-10, np.linalg.norm(z, axis=0)))).T
        @ B
    )
    rng = np.random.default_rng(seed)
    L = P[0] / np.linalg.norm(P[0])
    G = rng.choice([-1.0, 1.0], size=d)
    G -= G @ L * L
    R = np.vstack([L, G / np.linalg.norm(G)])
    A = P @ R.T
    gap = np.maximum(0.018, np.exp(w[:, 2]) + np.sum(w[:, :2] ** 2 - A**2, axis=1))
    init = np.column_stack([A, np.log(gap), w[:, 3]])
    T, Y, mu, dev = training(s, R, N=count, seed=727)
    F = Angular(T, Y)
    best = np.inf
    m = None
    for ratio, b0 in [(1.0, 0.1), (0.86, 0.28), (0.63, 0.51), (0.4, 0.72), (0.12, 1.0)][
        :tries
    ]:
        v = init.copy()
        v[0, 0] *= ratio
        v[0, 2] = np.log(b0)
        t, loss, _ = F.solve(v)
        if loss < best:
            best = loss
            m = t
        if loss < 3.0e-9:
            break
    if m is None:
        raise UnreliableModel
    U, V, B, h = crossframe(s, R, nodes, amount)
    C = terms(T, Y, m, U)
    z = spread(U, (V - mu) / dev, h, m, C)
    x = m[:, :2] @ R + z.T @ B
    return x


def recover(s):
    d = s.n
    if d >= 60:
        rng = np.random.default_rng(374)
        v = rng.choice([-1.0, 1.0], d)
        x = 0.5 + rng.uniform(-0.01, 0.01, d)
        H = 0.000041 * np.array([1.0, 16.0])
        y = s.batch(
            (x + np.arange(-8.0, 9.0)[:, None] * v * H[:, None, None]).reshape(-1, d)
        ).reshape(2, -1)
        a, b = np.linalg.norm(np.diff(y, 8, axis=1), axis=1)
        if b > 500 * a:
            from ._activity import quick, precise, sharp

            x = quick(s, 13, 7, 0.00039, 3 * d, 2 * d, 6)
            precise(s, x)
            return sharp(s)
    spec = estimate(s, planes=6 if d < 20 else 4)
    if spec is None or spec[6] > 2.0e-5:
        raise UnreliableModel
    D, T, Y, mu, dev, w, *_ = spec
    U, V, B, h = crossframe(s, D, 110 if d > 25 else 160, 0.17)
    C = terms(T, Y, w, U)
    z = spread(U, (V - mu) / dev, h, w, C)
    sc = 0.21 * np.sqrt(d)
    r = w[:, :2] @ D + z.T @ B
    x = 0.5 + sc * r[0]
    if not np.isfinite(x).all():
        raise UnreliableModel
    s.attempt(s.remaining, refine, x, 32)
    if s.remaining > 160 * d + 640:
        # Move a poorly aligned plane toward the first estimate.
        y = s.batch(s.x + np.array([1.0, -1.0])[:, None] * 1.0e-9 * s.eye[0]) - s.best
        if min(y) <= 0 or min(y) < 0.96 * max(y):
            X = rotate(s, spec, z, B, tries=5, nodes=95)
            x = 0.5 + sc * X[0]
            if np.isfinite(x).all():
                s.attempt(s.remaining, refine, x, 46)
    return True
