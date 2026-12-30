"""Estimate a mixture of radial weights from log jumps in an affine plane.

Each unknown center has a projection and a nonnegative squared offset.
The normalized weight field is sampled without access to component values.
"""

from copy import copy

import numpy as np

from .._search import UnreliableModel
from ._sheet import modes


def pack(v, a, b, c):
    return np.r_[np.column_stack([v, np.log(a), np.sqrt(b)]).ravel(), c]


def unpack(u, p):
    mat = u[:-1].reshape(-1, p + 2)
    return mat[:, :p], np.exp(np.clip(mat[:, p], -14.0, 7.0)), mat[:, p + 1] ** 2, u[-1]


def resp(X, u, jac=False):
    p = X.shape[1] - 1
    v, a, b, c = unpack(u, p)
    diff = X[:, None, :-1] - v
    r = np.einsum("ijk,ijk->ij", diff, diff) + b + X[:, [-1]]
    r = np.maximum(r, 1.0e-16)
    phi = -a * r - 0.5 * np.log(r)
    h = phi.max(axis=1)
    e = np.exp(phi - h[:, None])
    den = e.sum(axis=1)
    y = c + phi[:, 0] - h - np.log(den)
    if not jac:
        return y
    w = -e / den[:, None]
    w[:, 0] += 1
    B = (2 * a + 1 / r) * w
    dz = u[:-1].reshape(-1, p + 2)[:, -1]
    J = np.empty((len(X), len(v), p + 2))
    J[:, :, :p] = B[:, :, None] * diff
    J[:, :, p] = -r * a * w
    J[:, :, p + 1] = -B * dz
    return y, np.column_stack([J.reshape(len(X), -1), np.ones(len(X))])


def solve(X, y, u, steps=65, rtol=2e-11):
    res, J = resp(X, u, True)
    r = res - y
    base = r @ r
    lam = 0.001
    for it in range(steps):
        if base <= len(X) * rtol**2:
            break
        B = J.T @ J
        grad = J.T @ r
        diag = np.maximum(B.diagonal(), 1.0e-18)
        for _ in range(10):
            H = B.copy()
            H.flat[:: len(u) + 1] += lam * diag + 1.0e-19
            delta = np.linalg.solve(H, grad)
            delta = delta / max(1.0, np.max(abs(delta)) / 0.45)
            new = u - delta
            val = resp(X, new) - y
            loss = val @ val
            if loss < base:
                gain = (base - loss) / max(1.0e-50, delta @ (2 * grad - B @ delta))
                lam = max(
                    1.0e-14,
                    lam * (0.24 if gain > 0.75 else 2.0 if gain < 0.25 else 0.7),
                )
                break
            lam *= 6.0
        if loss >= base:
            break
        u = new
        if (base - loss) < base * 1.0e-12:
            break
        base = loss
        val, J = resp(X, u, True)
        r = val - y
    return u, np.sqrt(base / len(X))


def prepared(R):
    k = R.rank if hasattr(R, "rank") else modes(R.a)
    k = min(k, len(R.v))
    V = np.vstack([R.v[:k], R.W])
    scale = 0.21 * np.sqrt(R.d)
    X = R.X @ V.T / scale
    X = np.column_stack(
        [X, np.maximum(0.0, np.sum((R.X / scale) ** 2, axis=1) - np.sum(X * X, axis=1))]
    )
    XT = R.XT @ V.T / scale
    XT = np.column_stack(
        [
            XT,
            np.maximum(
                0.0, np.sum((R.XT / scale) ** 2, axis=1) - np.sum(XT * XT, axis=1)
            ),
        ]
    )
    return X, R.y, XT, R.test, V, k, scale


def start(X, y, k, rng):
    n = X.shape[1] - 1
    B = np.column_stack(
        [X[:, :-1], np.sum(X[:, :-1] ** 2, axis=1) + X[:, -1], np.ones(len(X))]
    )
    co = np.linalg.lstsq(B, y, rcond=None)[0]
    q = co[:-2] / np.linalg.norm(co[:-2])
    d = np.linalg.qr(np.column_stack([q, rng.normal(size=(n, n - 1))]))[0].T
    if d[0] @ q < 0:
        d[0] *= -1
    s = rng.uniform(0.55, 1.15)
    V = d[:k].copy()
    V[0] = s * d[0] + 0.4 * d[1]
    V[1] = 0.50 * d[1] - 0.60 * d[0]
    a = rng.uniform(0.35, 1.85, k)
    if co[-2] > 0:
        a[0] = 0.55
        a[1] = 1.6
    else:
        a[0] = 1.45
        a[1] = 0.6
    if k > 2:
        a[2:] = np.geomspace(5, 0.45, k - 2)
    b = np.full(k, 0.1)
    return pack(V, a, b, y.max() + rng.uniform(0.08, 0.9))


def direct(R, count=3):
    X, y, XT, Y, V, k, _scale = prepared(R)
    rng = np.random.default_rng(4637)
    best = 1.0e9
    ans = None
    n = min(450, max(160, 6 * k * (len(V) + 2)))
    for it in range(count):
        u = start(X[:n], y[:n], k, rng)
        u, _loss = solve(X[:n], y[:n], u, 115)
        test = np.sqrt(np.mean((resp(XT, u) - Y) ** 2))
        if test < best:
            best = test
            ans = u
        if test < 1.0e-8:
            break
    return best, ans


def loadinfo(R, X, y, V, k):
    # Leading gradient in the observed subspace. Infer signs from
    # the observed slopes, not from the order of unknown components.
    X0 = X[:, :-1]
    q = np.sum(X0 * X0, axis=1) + X[:, -1]
    B = np.column_stack([X0, q, np.ones(len(X))])
    co = np.linalg.lstsq(B, y, rcond=None)[0]
    g = co[:-2]
    w = g / max(1.0e-16, np.linalg.norm(g))
    return w, co[-2]


def step(X, y, u, rounds=60):
    p = X.shape[1] - 1
    r = resp(X, u) - y
    base = r @ r
    lam = 0.001
    for it in range(rounds):
        if base < 1.0e-22 * len(X):
            break
        _y0, J = resp(X, u, True)
        grad = J.T @ r
        B = J.T @ J
        diag = np.maximum(B.diagonal(), max(B.diagonal()) * 5e-10)
        for _ in range(10):
            H = B.copy()
            H.flat[:: len(u) + 1] += lam * diag + 1.0e-22
            d = np.linalg.solve(H, grad)
            d = d / max(1, np.max(abs(d)) / 0.48)
            v0 = u - d
            M = v0[:-1].reshape(-1, p + 2)
            M[:, p] = np.clip(M[:, p], -5.0, 4.4)
            M[:, p + 1] = np.clip(M[:, p + 1], -1.8, 1.8)
            M[:, :p] /= np.maximum(1.0, np.linalg.norm(M[:, :p], axis=1) / 2.2)[:, None]
            z = resp(X, v0) - y
            loss = z @ z
            if loss < base:
                gain = (base - loss) / max(1.0e-60, d @ (2 * grad - B @ d))
                lam = max(
                    3.0e-15,
                    lam * (0.2 if gain > 0.75 else 2.0 if gain < 0.25 else 0.65),
                )
                break
            lam *= 6.0
        if loss >= base:
            break
        u = v0
        if base - loss < base * 1.0e-11:
            break
        base = loss
        r = z
    return u, np.sqrt(base / len(y))


def runfit(R, count=4, steps=80, size=360):
    X, y, XT, Y, V, k, _scale = prepared(R)
    p = len(V)
    rng = np.random.default_rng(1465)
    w, curv = loadinfo(R, X, y, V, k)
    err = 1.0e20
    ans = None
    ns = min(size, max(140, (p + 2) * k * 5))
    T = X[:ns]
    U = y[:ns]

    def cal(u, maxiter=steps):
        return step(T, U, u, maxiter)

    def top(runs):
        return min(runs, key=lambda pair: pair[1])

    for it in range(count):
        v = np.eye(p)[:k, :].copy()
        v[0] = 0.85 * w + 0.35 * v[1]
        v[1] = -0.67 * w + 0.48 * v[1]
        a = np.full(k, 0.65)
        a[0] = 0.5 if curv > 0 else 1.4
        a[1] = 1.5 if curv > 0 else 0.6
        if it:
            a[0] = rng.uniform(0.4, 2.3)
            a[1] = rng.uniform(0.4, 2.3)
            v[1] += 0.18 * rng.normal(size=p)
            v[0] += 0.12 * rng.normal(size=p)
        u = pack(v[:2], a[:2], [0.12, 0.12], y.max() + 0.5)
        u, _loss = cal(u, 50)
        for j in range(2, k):
            old, b, h, c = unpack(u, p)
            rr = resp(T, u) - U
            pos = np.maximum(rr, 0)
            g = pos**2 @ T[:, :-1]
            g /= max(1.0e-16, np.linalg.norm(g))
            v0 = np.eye(p)[j]
            locs = []
            pars = [(g, 2.0), (v0, 2.0), (-v0, 2.0)]
            if j == k - 1:
                pars += [(v0, 6.0), (-v0, 6.0)]
            for center, alpha in pars:
                v = np.vstack([old, center * 0.93])
                new = pack(v, np.r_[b, alpha], np.r_[h, 0.14], c)
                locs.append(cal(new, 27))
            u, _loss = top(locs)
            u, _loss = cal(u)
        test = np.sqrt(np.mean((resp(XT, u) - Y) ** 2))
        if test < err:
            err = test
            ans = u
        if err < 2.0e-8:
            break
    return err, ans


class Scores:
    def __init__(self, R, limit=330):
        X, y, XT, Y, V, k, scale = prepared(R)
        self.X = X
        self.y = y
        self.V = V
        self.scale = scale
        self.XT = XT
        self.Y = Y
        self.n = len(V)
        self.k = k
        self.T = R.T @ V.T / scale
        self.G = R.G @ V[:k].T * scale
        self.Gw = np.ones(k) * 0.67
        self.limit = min(limit, max(100, 4 * k * (self.n + 2)))

    def target(self, u, jac=False):
        p = self.n
        k = self.k
        v, a, b, _c = unpack(u, p)
        dx = self.T[:, None, :] - v
        q = np.einsum("ijk,ijk->ij", dx, dx) + b
        q = np.maximum(q, 1.0e-15)
        phi = -q * a - 0.5 * np.log(q)
        P = np.exp(phi - phi.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        W = -P
        W[:, 0] += 1
        v0 = v[:, :k]
        t = 2 * a + 1 / q
        G = (W * t) @ v0
        e = ((G - self.G) * self.Gw).ravel()
        if not jac:
            return e
        R = P[:, :, None] * (v0 * t[:, :, None] - ((P * t) @ v0)[:, None, :])
        L = R.transpose(0, 2, 1)
        B = W[:, None, :] * v0.T
        alpha = u[:-1].reshape(-1, p + 2)[:, -1]
        # Derivatives of the measured slopes in transverse directions.
        U = 2 * B / q[:, None, :] ** 2 - L * t[:, None, :]
        J = np.empty((len(self.T), k, len(v), p + 2))
        J[:, :, :, :p] = (
            U[:, :, :, None] * dx[:, None, :, :]
            + (W * t)[:, None, :, None] * np.eye(k, p)[None, :, None, :]
        )
        J[:, :, :, p] = a * (2 * B + L * q[:, None, :])
        J[:, :, :, p + 1] = -U * alpha
        J *= self.Gw[None, :, None, None]
        J = np.column_stack([J.reshape(len(e), len(u) - 1), np.zeros(len(e))])
        return e, J

    def cost(self, u, jac=False):
        y = self.y[: self.limit]
        res = resp(self.X[: self.limit], u, jac)
        a = self.target(u, jac)
        if not jac:
            return np.concatenate([res - y, a])
        return np.concatenate([res[0] - y, a[0]]), np.vstack([res[1], a[1]])

    def solve(self, u, steps=60):
        p = self.n
        r, J = self.cost(u, True)
        base = r @ r
        lam = 0.001
        for it in range(steps):
            if base < 2.0e-21 * len(r):
                break
            grad = J.T @ r
            B = J.T @ J
            diag = np.maximum(B.diagonal(), max(B.diagonal()) * 1.0e-10)
            for _ in range(9):
                H = B.copy()
                H.flat[:: len(u) + 1] += lam * diag + 1.0e-22
                d = np.linalg.solve(H, grad)
                d = d / max(1, np.max(abs(d)) / 0.50)
                v0 = u - d
                M = v0[:-1].reshape(-1, p + 2)
                M[:, p] = np.clip(M[:, p], -5.0, 4.4)
                M[:, p + 1] = np.clip(M[:, p + 1], -1.8, 1.8)
                M[:, :p] /= np.maximum(1.0, np.linalg.norm(M[:, :p], axis=1) / 2.2)[
                    :, None
                ]
                z = self.cost(v0)
                loss = z @ z
                if loss < base:
                    gain = (base - loss) / max(1.0e-60, d @ (2 * grad - B @ d))
                    lam = max(
                        3.0e-15,
                        lam * (0.22 if gain > 0.75 else 2.0 if gain < 0.25 else 0.65),
                    )
                    break
                lam *= 6.0
            if loss >= base:
                break
            u = v0
            if base - loss < base * 1.0e-11:
                break
            base = loss
            r, J = self.cost(u, True)
        return u, np.sqrt(base / len(r))


def fitd(R, count):
    Q = Scores(R)
    X = Q.X
    y = Q.y
    p = Q.n
    k = Q.k
    w, curv = loadinfo(R, X, y, Q.V, k)
    rng = np.random.default_rng(4892)
    best = np.inf
    ans = None
    for it in range(count):
        vv = np.eye(p)[:k]
        sign = 1 if it % 2 == 0 else -1
        a = np.geomspace(0.65, 3, k)
        v = vv.copy()
        v[0] = min(0.92, 0.70 - 0.22 * curv) * w + sign * 0.36 * vv[1]
        v[1] = -0.68 * w + sign * 0.75 * vv[1]
        a[0] = max(0.35, 0.88 - curv * 0.6)
        if k <= 3:
            a[1] = 1.7
        else:
            a[1] = 0.68
        if it > 1:
            a[:2] = rng.uniform(0.4, 2.5, 2)
            v[:2] += 0.15 * rng.normal(size=(2, p))
        b = np.full(k, 0.11)
        lim = min(3, k - 1) if it % 3 == 2 else 2
        u = pack(v[:lim], a[:lim], b[:lim], y.max() + 0.31)
        u, _loss = Q.solve(u, 64)
        for j in range(lim, k):
            v, a, b, c = unpack(u, p)
            rr = np.maximum(resp(X, u) - y, 0)
            dir = rr**2 @ X[:, :-1]
            dir /= max(1.0e-15, np.linalg.norm(dir))
            axis = vv[j]
            choices = [(dir, 2.1), (axis, 1.3), (-axis, 1.3)]
            if j == k - 1:
                choices += [(axis, 5.4), (-axis, 5.4)]
            cand = []
            for center, alpha in choices:
                z = pack(
                    np.vstack([v, 0.93 * center]), np.r_[a, alpha], np.r_[b, 0.07], c
                )
                cand.append(Q.solve(z, 23))
            u, _loss = min(cand, key=lambda r: r[1])
            u, _loss = Q.solve(u, 66)
        err = np.sqrt(np.mean((resp(Q.XT, u) - Q.Y) ** 2))
        if err < best:
            ans = u
            best = err
        if err < 1.0e-8:
            break
    return best, ans


def subset(R, mode):
    t = copy(R)
    if mode == 0:
        return t
    if mode == 1:
        idx = np.r_[np.arange(len(R.T)), np.arange(len(R.T) + 1, len(R.X), 2)]
    elif mode == 2:
        idx = np.arange(len(R.X))
        idx = idx[np.argsort(abs(R.y - np.median(R.y)))[:260]]
        np.random.default_rng(7153).shuffle(idx)
    else:
        idx = np.random.default_rng(7153 + mode).permutation(len(R.X))
    t.X = R.X[idx]
    t.y = R.y[idx]
    return t


def choosefit(R):
    Q = Scores(R)
    results = []
    for solver, num, mode in [
        (direct, 4, 0),
        (runfit, 3, 2),
        (runfit, 2, 0),
        (fitd, 2, 0),
        (fitd, 3, 2),
        (fitd, 3, 4),
        (runfit, 4, 0),
        (runfit, 4, 4),
        (runfit, 3, 5),
    ]:
        try:
            T = subset(R, mode) if mode else R
            quality, u = solver(T, num)
            if u is None:
                continue
            if quality < 1.0e-7 and mode == 0:
                w = u
            else:
                w, _ = step(Q.X, Q.y, u, 82)
            err = np.sqrt(np.mean((resp(Q.XT, w) - Q.Y) ** 2))
            if np.isfinite(err):
                results.append((err, w))
            if err < 1.0e-7:
                break
        except (FloatingPointError, UnreliableModel, np.linalg.LinAlgError):
            continue
    if not results:
        raise UnreliableModel
    loss, u = min(results, key=lambda t: t[0])
    return u, loss
