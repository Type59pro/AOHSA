"""Follow a weak radial envelope between coupled periodic valleys.

Align the strongly oscillating coordinates first. Candidates from different
slices share a shape, up to reflection and curvature. Measure the step to a
neighboring valley in local curvature units and follow the train of wells to
the end. Refit the angular component locally before estimating a background
slope. Intersect estimates from distinct troughs in a common metric.
"""

import numpy as np
import scipy.linalg as la
from .._search import UnreliableModel
from . import _alternating as at
from ._oblique import feasible


def picks(s, x, S, k=51, lim=0.78, heads=4):
    def side(T):
        return np.minimum(
            lim,
            np.min(
                (np.where(T > 0, 1.0 - x, x) - 0.002) / np.maximum(1.0e-16, abs(T)),
                axis=1,
            ),
        )

    a = -side(-S)
    b = side(S)
    T = np.linspace(a, b, k).T
    Y = s.batch((x + T[:, :, None] * S[:, None]).reshape(-1, s.n)).reshape(len(S), -1)
    z = []
    v = []
    ds = []
    for u, t, y in zip(S, T, Y):
        init, h = at.rp.ff.shortlist(t, y)
        if not len(init):
            raise UnreliableModel
        r = init[:heads]
        w = s.batch(x + r[:, None] * u)
        i = np.argmin(w)
        z.append(r[i])
        v.append(w[i])
        ds.append(h)
    z = np.array(z)
    v = np.array(v)
    ds = np.array(ds)
    for i, f in enumerate([0.22, 0.052, 0.16]):
        h = ds * f
        a, b = (
            s.batch(x + np.r_[z + h, z - h][:, None] * np.vstack([S, S])).reshape(2, -1)
            - v
        )
        d = (a + b) / h**2
        if i == 2:
            break
        z -= 0.5 * h * np.clip((a - b) / np.maximum(1.0e-10, a + b), -2.3, 2.3)
        v = s.batch(x + z[:, None] * S)
    l = np.quantile(np.ptp(Y, axis=1), 0.7)
    h2 = 0.06 * np.sqrt(l / abs(d))
    c, f = (
        s.batch(x + np.r_[z + h2, z - h2][:, None] * np.vstack([S, S])).reshape(2, -1)
        - v
    )
    w = (c + f) / (h2**2)
    r = ((a - b) / h - (c - f) / h2) / (h * h - h2 * h2)
    e = np.sqrt(l / abs(w))
    return z, v, r * e / abs(w), e, l, T, Y


def periodic(s, x, S, k=49, lim=0.66, heads=5):
    z, v, r, b, l, T, Y = picks(s, x, S, k, lim, heads)
    w = b * np.sign(r)
    ok = abs(abs(r) / np.median(abs(r)) - 1) < 0.19
    R = (T - z[:, None]) / w[:, None]
    P = (Y - v[:, None]) / l
    ids = (R < -1.0) & (P < 0.115) & ok[:, None]
    if not np.isfinite(R).all() or not ids.any():
        raise UnreliableModel
    mask = np.take_along_axis(
        np.where(ids, R, -np.inf),
        np.argmax(np.where(ids, R, -np.inf), axis=1)[:, None],
        axis=1,
    ).ravel()
    u = mask[np.isfinite(mask)]
    if len(u) < 2:
        raise UnreliableModel
    t = np.median(u[u > max(u) - 1.2])
    a = np.arange(len(S))

    def q(ix, uz):
        return (s.batch(x + (z[ix] + w[ix] * uz)[:, None] * S[ix]) - v[ix]) / l

    cur = q(a, t)
    active = np.flatnonzero(ok & (cur < 0.075))
    if not len(active):
        raise UnreliableModel

    def exact(t, ix, h=0.14):
        y = q(ix, t)
        d = q(ix, t + h) - y
        e = q(ix, t - h) - y
        return t - 0.5 * h * (d - e) / np.maximum(1.0e-8, d + e)

    period = -np.median(exact(t, active[:5]))
    isr = ok & (q(a, -period) < 0.085)
    j = np.zeros(len(S))
    ix = np.flatnonzero(isr)
    for _ in range(15):
        if not len(ix):
            break
        val = q(ix, (j[ix] + 1) * period)
        ix = ix[val < 0.06]
        j[ix] += 1
    ix = np.flatnonzero(isr)
    a0 = ix[np.argsort(j[ix])[:3]]
    T0 = np.linspace(1.0, 0.7 * period, 14)
    L = q(
        np.repeat(a0, len(T0)),
        np.repeat(j[a0] * period, len(T0)) + np.tile(T0, len(a0)),
    ).reshape(len(a0), -1)
    c = T0[np.argmin(np.median(L, axis=0))]
    g = exact(c + j[a0] * period, a0) - j[a0] * period
    t = np.median(g)
    out = z.copy()
    out[ix] += w[ix] * (j[ix] * period + t)
    for i in np.flatnonzero(~ok):
        out[i] = at.rp.wells(s, x, S[i : i + 1], count=99)[0]

    return out


def prior(p, X, m=4, nsteps=15):
    R = la.orth(X.T).T
    z = p - 0.5
    z -= z @ R.T @ R
    for i in range(nsteps):
        v = np.abs(z) ** (m - 2)
        H = (R * v) @ R.T
        step = la.solve(H, R @ (z * v)) / (m - 1)
        z -= step @ R
    return 0.5 + z


def center(s, x, X, fast=False):
    q = at.Slice(s, X.T, x)
    if fast:
        q.guided = True
    y = at.trough(q, np.full(q.n, 0.5))
    return x + (y - 0.5) @ X


def par(s, x, J, h):
    y = s.test(x)
    a, b = s.batch(x + h * np.vstack([J, -J])).reshape(2, -1) - y
    return (a - b) * 0.5 / h, (a + b) / (h * h)


def newton(s, p, X, h, H):
    g, _ = par(s, p, X, h)
    return p - la.solve(H, g) @ X


def valley(s, p, J, h, m=4):
    if not len(J):
        return p
    g, d = par(s, p, J, h)
    return p - np.clip(g / np.maximum(1.0e-10, d), -m * h, m * h) @ J


def intersect(A, B, W):
    m = len(B[0])
    M = np.eye(m) - np.array(B)[:, :, None] * np.array(B)[:, None, :]
    w = np.asarray(W)
    w = w**1.3
    w = w / (1.0e-200 + w.sum())
    ld = np.einsum("i,ijk->jk", w, M)
    rhs = np.einsum("i,ijk,ik->j", w, M, A)
    return la.solve(ld, rhs), np.linalg.cond(ld)


def move(x, U, c=0.494):
    r = np.max(U / np.maximum(0.5 + c - x, 1.0e-10))
    l = np.max(-U / np.maximum(x - 0.5 + c, 1.0e-10))
    return x + U / max(r, l, 1.0)


def focus(s, y, X, H, g, h, k=3, base=0.0):
    for j in range(k):
        p = y + la.solve(H, g - base) @ X
        v, _ = par(s, p, X, h)
        if j >= k - 1:
            a, _ = par(s, p, X, 2 * h)
            v = (4 * v - a) / 3
        g = v
    return p, g


def align(s, p, D, E, X, frequencies, seed=806, pr=True, num=3, multi=0):
    rng = np.random.default_rng(seed)
    m = len(X)
    J = np.vstack([D, E])
    T = np.vstack([X, J])
    L = la.pinv(T)[:, :m]
    y = prior(p, X, 5) if pr else p
    H = None
    A = []
    B = []
    W = []
    for it in range(num):
        if it or pr:
            y = valley(s, y, E, 0.007)
            y = valley(s, y, J, 0.00058)
        y = center(s, y, X, True) if H is None else steer(s, y, X, H, 4)
        if H is None:
            H = at.half(s, y, X, 1.8e-6)
            la.cholesky(H)
        y = valley(s, y, J, 0.00003)
        y = newton(s, y, X, 6.5e-7, H)
        if not it:
            y = valley(s, y, E, 1.8e-6)
            y = newton(s, y, X, 3.0e-7, H)
        q = (y - p) @ L
        h = 0.021 if it == 0 else (0.024 if it == 1 else 0.015)
        g, _ = par(s, y, X, h)
        if not it:
            a, _ = par(s, y, X, 2 * h)
            g = (4 * g - a) / 3
        if it:
            g0 = par(s, y, X, 5.0e-7)[0]
            if la.norm(la.solve(H, g0)) > 8e-05:
                # A partial angular fit can invert a subsequently measured ray.
                # Return to a measured stationary slice before extrapolating.
                y = steer(s, y, X, H, 4)
                y = valley(s, y, J, 0.000023)
                y = newton(s, y, X, 3.0e-7, H)
                g0 = par(s, y, X, 5.0e-7)[0]
                g = par(s, y, X, h)[0]
            y, g = focus(s, y, X, H, g, 0.009 if it == 1 else 0.006, 3, g0)
            q = (y - p) @ L
        f = la.norm(g)
        if not f > 0:
            raise UnreliableModel
        v = -la.solve(H, g)
        v /= la.norm(v)
        A.append(q)
        B.append(v)
        W.append(f)
        if it == 0:
            scale = np.median(np.diag(H))
            dist = np.clip(np.log(0.00021 * scale / f) * 0.018, 0.024, 0.245) * np.sqrt(
                m
            )
            tgt = q + dist * v
        else:
            tgt, r = intersect(A[-2:], B[-2:], np.ones(2))
            if (tgt - q) @ v < 0 or la.norm(tgt - q) > 0.74:
                tgt = (
                    q
                    + np.clip(
                        np.log(0.00021 * np.median(np.diag(H)) / f) * 0.018, 0.006, 0.12
                    )
                    * np.sqrt(m)
                    * v
                )
        z = move(y, (tgt - q) @ X)
        yield y, z, v, f, H
        if it == 0:
            jitter = rng.normal(size=m)
            jitter *= 0.085 / la.norm(jitter)
        else:
            jitter = rng.normal(size=m)
            jitter *= 0.074 / la.norm(jitter)
        step = move(y, (tgt - q + jitter) @ X) - y
        if not it:
            probe = 0.235
            h = 0.0084
            u = y + probe * step
            w = s.test(u)
            a, b = s.batch(u + h * np.vstack([E, -E])).reshape(2, -1) - w
            delta = np.arctan2((a - b) * np.tan(h * frequencies * 0.5), a + b) / (
                frequencies * probe
            )
            step -= delta @ E
        y = move(y, step)


def steer(s, p, X, H, strategy=0, rel=0.0001):
    u, V = la.eigh(H)
    Q = (V / np.sqrt(u)).T @ X
    m = len(X)
    current = s.test(p)

    def fun(x):
        v = p + x @ Q
        y = s.test(v)
        a = s.batch(v + 1.1e-5 * Q)
        g = (a - y) / 1.1e-5
        return y - current, g

    x = np.zeros(m)
    go = ox = None
    for j in range(16):
        y, g = fun(x)
        v = la.norm(g)
        if v < rel:
            break
        r = min(3.1, 1.0 + max(0, -y + 0.4))
        if j:
            r = np.clip(
                abs(np.dot(g - go, x - ox)) / np.maximum(1.0e-20, la.norm(g - go) ** 2),
                0.7,
                7.0,
            )
        d = -r * g
        for l in range(4):
            if s.test(p + (x + d) @ Q) < current + y:
                break
            d *= 0.5
        ox = x
        go = g
        x = x + d
    return p + x @ Q


def identify(s, p, E):
    T = np.arange(-3.0, 4.0) * 0.00081
    A = s.batch((p + E[:, None, :] * T[:, None]).reshape(-1, s.n)).reshape(len(E), -1)
    d2 = la.norm(np.diff(A, n=2, axis=1), axis=1)
    d4 = la.norm(np.diff(A, n=4, axis=1), axis=1)
    return d4 / d2


def finish(s, x, K, D, E, X, suppress):
    # Broad and narrow oscillations can appear together in the first fit.
    fast = identify(s, x, E) > 0.02
    X = np.vstack([X, E[fast]])
    E = E[~fast]
    if min(len(E), len(X)) < 4:
        raise UnreliableModel
    X = suppress(X)
    w = periodic(s, x, D, k=49, lim=0.66, heads=5)
    a = feasible(x + w @ D, la.orth(np.vstack([E, X]).T).T, 0.12)
    grid = np.linspace(-0.052, 0.052, 9)
    Y = s.batch((a + grid[:, None, None] * E).reshape(-1, s.n)).reshape(len(grid), -1)
    waves = [at.ow.ri.shiftwave(Y[:, i : i + 1], grid) for i in range(len(E))]
    v = np.array([w[0][0] for w in waves])
    frequencies = np.array([w[2] for w in waves])
    z = feasible(a + v @ E, X, 0.13)
    for h in [0.00083, 0.00018, 0.000033, 0.000005]:
        z = at.ow.interpolate(s, z, D, E, h)
    C = at.shear(s, z, K, D, E)
    z = prior(z, np.vstack([X, C]), 6)
    q = at.Slice(s, C.T, z)
    w, S = solved(q, N=39, r=0.03, steps=1)
    u = z + w @ C
    p = at.ow.interpolate(s, u, D, E, 0.000023)
    s.test(p)
    for j, (y, r, v, f, H) in enumerate(align(s, p, D, E, X, frequencies)):
        if j == 0:
            first = y
        s.test(r)
    W = tangent(s, la.inv(S).T @ C, X, H, first)
    r = r + shifts(s, first, W)
    J = np.vstack([D, E])
    r = valley(s, r, E, 0.0023)
    for h in [0.00048, 0.000007]:
        r = valley(s, r, J, h)
        s.test(r)
    x = r
    for x in beam(s, r, X, H, k=3):
        s.test(x)
    g, diag = par(s, r, J, 0.00006)
    g0 = par(s, x, J, 0.0000017)[0]
    u = x - (g0 / np.maximum(1.0e-5, diag)) @ J
    for u in cusp(s, u, W, h=0.00016, num=13, eta=1.07, decay=0.235):
        pass
    s.test(point(s, u, X, H, h=2.0e-6, num=4))
    return True


from . import _creases as cr
from scipy.optimize import minimize_scalar


def align_u(q, P, u, c, h, a):
    n = q.n
    R = la.null_space(np.ones((1, n))) @ la.null_space(u[None, :]).T
    y = q.batch(np.vstack([P + a * u + h * R, P - a * u + h * R]))
    d = (y[:n] - y[n:]) @ R / (h * c)
    w = u + d
    return w / la.norm(w)


def solved(
    q,
    N=36,
    r=0.027,
    seed=827,
    h=2.2e-12,
    a=6.0e-12,
    h0=3.0e-12,
    repeat=52,
    maxextra=3,
    steps=1,
    h2=7.0e-11,
    a2=0.81e-12,
):
    n = q.n
    rng = np.random.default_rng(seed)
    Q = np.eye(n)
    S = []
    ys = []
    for it in range(n + maxextra):
        p = 0.5 + rng.uniform(-0.036, 0.036, n)
        v = rng.normal(size=len(Q)) @ Q
        v *= np.sqrt(len(Q)) / la.norm(v)
        t = cr.pinpoint(q, p, v, r=r, N=N, repeat=repeat)
        u, g = cr.row(q, p, v, t, a=a, h=h0)
        P = p + t * v
        w, g2 = cr.correct(q, P, u, 0.72 * h, 0.28 * h)
        if la.norm(w - u) > 0.30 or g2 < 0.36 * g or la.norm(Q @ w) < 0.50:
            continue
        for j in range(steps):
            w = align_u(q, P, w, g2, h2 * 11**j, a2)
        S.append(w)
        ys.append(w @ (P - 0.5))
        Q = la.null_space(np.array(S)).T
        if len(S) == n:
            break
    if len(S) != n:
        raise UnreliableModel
    return la.solve(S, ys), np.array(S)


def beam(s, z, X, H, k=5, delta=2.0e-7, h=0.00044, eps=0.001):
    x = z
    y = s.test(x)
    for i in range(k):
        g = par(s, x, X, delta)[0]
        u = la.solve(H, g)
        u = u / la.norm(u)
        d = u @ X
        a = h
        if not i:
            val = s.test(x - a * d)
            if val < y and s.test(x - a * 2 * d) < val:
                a *= 2
        res = minimize_scalar(
            lambda t: s.test(x - a * t * d),
            bounds=(-0.02, 2.0),
            method="bounded",
            options={"xatol": 1.0e-8, "maxiter": 20},
        )
        if res.fun >= y:
            break
        x = x - a * res.x * d
        y = res.fun
        h = max(1.0e-12, abs(res.x) * a * 0.05)
        delta = max(5.0e-13, h * eps)
        yield x


def tangent(s, T, X, H, y, h=9.0e-6):
    v = s.test(y)
    a = s.batch(y + h * T)
    b = s.batch(y + h * X)
    A = s.batch(y + h * (T[:, None, :] + X).reshape(-1, s.n)).reshape(len(T), -1)
    J = (A + v - a[:, None] - b) / h**2
    return T - la.solve(H, J.T).T @ X


def cusp(s, x, T, h=0.00013, eta=1.12, decay=0.29, num=15, mode=0):
    y = s.test(x)
    n = len(T)
    a0 = np.full(n, h)
    for i in range(num):
        b = a0[:, None] * T
        u, v = s.batch(x + np.vstack([b, -b])).reshape(2, -1) - y
        d = u - v
        shift = (
            -a0
            * eta
            * d
            / np.maximum(1.0e-18, np.maximum(abs(d) * 1.18, u + v + abs(d)))
        )
        z = x + shift @ T
        val = s.test(z)
        if not mode or val < y:
            x = z
            y = val
        a0 *= decay
        yield x


def point(s, x, X, H, h=2.0e-6, num=3):
    Q = la.cholesky(H, lower=False)
    A = la.solve_triangular(Q.T, X, lower=True) * np.sqrt(np.mean(np.diag(H)))
    for j in range(num):
        v = s.test(x)
        a, b = s.batch(x + h * np.vstack([A, -A])).reshape(2, -1) - v
        norm = la.norm
        y = 0
        for _ in range(3):
            d = 0.25 * (a - b) * (a + b + 2 * y)
            k = np.mean(0.5 * (a * a + b * b) + (a + b) * y)
            if k <= 0:
                break
            y = norm(d) / np.sqrt(k)
        if k <= 0:
            break
        step = -h * d / k
        if la.norm(step) > h * 3:
            break
        x = x + step @ A
        h *= 0.045
    return x


def shifts(s, y, W):
    v = s.test(y)
    grid = np.array([0.00042, 0.001, 0.0024, 0.004, 0.008, 0.016])
    T = np.r_[grid, -grid]
    u = s.batch(y + (T[:, None, None] * W).reshape(-1, s.n)).reshape(len(T), -1)
    z = np.zeros(s.n)
    for i in np.where(u.min(0) < v)[0]:
        a = np.linspace(-0.023, 0.023, 41)
        p = s.batch(y + a[:, None] * W[i])
        k = np.argmin(p)
        if p[k] < v:
            r, _ = at.rp.jp.close(s, y, W[i], a[k], a[1] - a[0], p[k], cycles=4)
            z += r * W[i]
    return z
