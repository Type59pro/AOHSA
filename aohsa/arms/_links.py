"""Estimate an open chain of radial interactions from matched differences."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space
from scipy.optimize import least_squares, minimize, minimize_scalar

from .._local import curvature
from .._search import UnreliableModel
from ._coupling import extract, improve, smooth_origin


class Difference:
    def __init__(self, N, P):
        self.N = N
        self.P = P
        self.n = N.n
        self.eye = np.eye(N.n)

    def test(self, x):
        return self.batch(x[None, :])[0]

    def batch(self, x):
        return sense(self.N, self.P, x)


def _lowrank(h, v, r=3, *, precise=False):
    """Minimize energy outside the three strongest responses to a common direction."""
    v = v / np.linalg.norm(v)

    def cost(x):
        norm = np.linalg.norm(x)
        t = x / norm
        a = h @ t
        u, b, z = np.linalg.svd(a, full_matrices=False)
        res = (u[:, r:] * b[r:]) @ z[r:]
        g = np.einsum("mji,mj->i", h, res) * 2.0
        return (b[r:] @ b[r:]), (g - (g @ t) * t) / norm

    e = minimize(
        cost,
        v,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 520, "maxcor": 20, "ftol": 1.0e-23, "gtol": 1.0e-13}
        if precise
        else {"maxiter": 100, "ftol": 1.0e-15, "gtol": 1.0e-10},
    )
    return e.fun, e.x / np.linalg.norm(e.x)


def sense(N, V, X):
    y = N.cross(X, V)
    return y[:, 1] - y[:, 0]


def line(N, V, d, m=168, origin=None):
    if origin is None:
        origin = np.full(N.n, 0.5)
    R = 0.488 / max(abs(d))
    t = np.linspace(-R, R, m + 1)
    X = origin + np.outer(t, d)
    y = sense(N, V, X)
    spl = CubicSpline(t, y)
    # Estimate reflection center using a normalized correlation.
    grid = np.linspace(-R, R, 10 * m + 1)
    v = spl(grid)
    v -= v.mean()
    L = len(v)
    c = np.r_[0, np.cumsum(v * v)]
    ff = np.fft.irfft(np.fft.rfft(v, 2 * L) ** 2, 2 * L)
    i = np.arange(int(0.055 * L), int(0.945 * L))
    w = c[np.minimum(2 * i + 1, L)] - c[np.maximum(2 * i + 1 - L, 0)]
    loss = 1 - ff[2 * i] / w + 0.04 * (1 - w / c[-1])
    loc = grid[i[loss.argmin()]]
    radius = (R - abs(loc)) * 0.93
    width = R * 0.008
    z = radius * np.arange(1, 60) / 60

    def value(a):
        l = spl(a + z)
        r = spl(a - z)
        return np.dot(l - r, l - r)

    loc = minimize_scalar(
        value,
        method="bounded",
        bounds=(loc - width, loc + width),
        options={"xatol": 1.0e-11},
    ).x
    return loc, loss.min()


def obtain(M, vals=None):
    x, _err, _w, _V, b = smooth_origin(M) if vals is None else vals
    N = M.reverse()
    a = N.reverse().normal()
    a = improve(N, a, 2)
    P, _ratio = extract(N, a)
    F = Difference(N, P)
    return x, N, P, F, b


def acquire(F, count=11, h=1.6e-5, seed=764):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.14, 0.86, (count, F.n))
    values = [curvature(F, x, h) for x in X]
    H = np.stack([v[0] for v in values])
    G = np.stack([v[1] for v in values])
    return X, H, G


def follow(H, b):
    rng = np.random.default_rng(6215)
    len(H)
    n = len(b)
    h = H / np.linalg.norm(H, axis=(1, 2))[:, None, None]
    primal = []
    dual = [b]
    for i in range(n - 2):
        rows = np.array(dual)
        T = null_space(rows)
        P = null_space(rows[:-1])
        W = T.T @ h @ P
        # Remove the response parallel to the endpoint's own row,
        # then find a direction with just one remaining neighbor.
        W /= np.maximum(1.0e-8, np.linalg.norm(W, axis=(1, 2)))[:, None, None]
        opts = []
        initial = [P.T @ rows[-1], *rng.normal(size=(22, n - i))]
        for v in initial:
            cost, d = _lowrank(W, v, 1, precise=True)
            if abs((P @ d) @ rows[-1]) < 0.3:
                continue
            opts.append((cost, P @ d))
            if cost < 1.0e-10:
                break
        if not opts:
            return
        _val, u = min(opts, key=lambda t: t[0])
        primal.append(u)
        full = h @ u
        A = full @ T
        v = np.linalg.svd(A, full_matrices=False)[2][0] @ T.T
        R = np.stack(primal)
        v -= np.linalg.lstsq(R @ rows.T, R @ v, rcond=None)[0] @ rows
        v /= np.linalg.norm(v)
        dual.append(v)
    P = null_space(np.array(dual[:-1]))
    U = P.T @ dual[-1]
    U /= np.linalg.norm(U)
    primal.append(P @ U)
    primal.append(null_space(np.array(dual))[:, 0])
    return np.array(primal)


def endfit(X, H, G, D):
    x = (X - 0.5) @ np.linalg.inv(D)
    u = x[:, -2]
    v = x[:, -1]
    A = D[-2]
    B = D[-1]
    M = A @ H @ B
    L = B @ H @ B
    g = G @ B
    mag = np.sqrt(M * M + L * L + g * g)

    def fun(z):
        shear, k, t, b = z
        U = u - t
        W = v + shear * u - b
        num = (M - shear * L) * W * W - k * (L * W - g) * U
        return num / np.maximum(mag * np.hypot(W, U) ** 2, 1.0e-10)

    rng = np.random.default_rng(286)
    best = np.inf
    ans = None
    for i in range(45):
        z = rng.uniform([-0.4, 0.35, -0.62, -0.62], [0.4, 2, 0.62, 0.62])
        y = least_squares(fun, z, method="lm", max_nfev=38)
        if (
            y.cost < best
            and abs(y.x[0]) < 1.2
            and 0.06 < y.x[1] < 12
            and max(abs(y.x[2:])) < 1.25
        ):
            best = y.cost
            ans = y.x
            if best < 1.0e-12:
                break
    if ans is None:
        return
    R = D.copy()
    R[-2] -= ans[0] * D[-1]
    return R, ans, best


def core(M, count=11, h=1.0e-5, m=132):
    if getattr(M.q, "tight_links", False):
        count, m = 7, 132
    vals = smooth_origin(M)
    compact = getattr(M.q, "tight_links", False)
    if compact and vals[1] > 1.0e-9:
        M.q.tight_links = False
        try:
            other = smooth_origin(M)
            if other[1] < vals[1]:
                vals = other
        finally:
            M.q.tight_links = True
    p, N, P, F, b = obtain(M, vals)
    if not np.isfinite(p).all() or np.max(abs(p - 0.5)) > 0.51:
        raise UnreliableModel
    A = None
    for k, seed in [(count, 764), (11, 911), (14, 1278)] if compact else [(count, 764)]:
        X, H, G = acquire(F, k, h, seed)
        D = follow(H, b)
        if D is not None:
            attempt = endfit(X, H, G, D)
            if attempt and (not A or attempt[2] < A[2]):
                A = attempt
            if A and A[2] < 5.0e-6:
                break
    if not A:
        return
    R, _ans, _loss = A
    loc = np.array([line(N, P, v, m) for v in R])
    y = 0.5 + loc[:, 0] @ R
    return p, y, N, P, R, vals


def balance(N, P, y, R=None, steps=4, h=2.0e-6, count=None, rho=0.041):
    n = N.n
    if R is None:
        R = np.eye(n)
    if count is None:
        if getattr(N.q, "tight_links", False):
            count = n + 2
            if steps > 4:
                steps = 16
        else:
            count = n + 4
    rng = np.random.default_rng(4543)
    t = rng.uniform(0.55, 1.3, (count, n)) * rng.choice([-1.0, 1.0], (count, n))
    T = rho * t @ R
    T *= np.minimum(
        1, 0.75 * np.min(np.minimum(1 - y, y) / np.maximum(abs(T), 1.0e-17), axis=1)
    )[:, None]
    compact = getattr(N.q, "tight_links", False)
    last = np.inf
    for i in range(steps):
        Q = np.vstack([y + T, y - T])
        Y = sense(N, P, Q).reshape(2, count)
        residue = (Y[0] - Y[1]) / 2
        refresh = (0, 1, 2, 4) if not compact else (0, 2)
        if (
            (compact and i in (5, 8, 11, 14) and last > 3e-08)
            or i in refresh
            or (compact and last > (0.00095 if i == 1 else 0.00026))
        ):
            A = (y + T)[:, None, :] + h * np.eye(n)
            G = (sense(N, P, A.reshape(-1, n)).reshape(count, n) - Y[0, :, None]) / h
        w = np.maximum(np.linalg.norm(G, axis=1), 1.0e-7)
        delta = np.linalg.lstsq(G / w[:, None], residue / w, rcond=1.0e-7)[0]
        if max(abs(delta)) > 0.02:
            break
        y = y - delta
        last = np.linalg.norm(delta)
        if (
            last < 4.0e-16
            or (compact and last < 5e-14)
            or (compact and steps <= 4 and last < 2e-09)
        ):
            break
    return y
