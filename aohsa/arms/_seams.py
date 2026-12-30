"""Separate transverse jump surfaces from a fast carrier on the same block."""

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize_scalar

from .._search import Search, UnreliableModel
from .._local import bfgs, polish
from ._radial import radial, sharpen
from ._sheet import align
from ._projected import locatewaves
from ._fractional import find
from ._cusp import refine
from ._jumps import rough, jump
from ._creases import block


def interval(s, w, x, n=199):
    T = np.linspace(-0.475, 0.475, n)
    Y = s.batch(x + T[:, None] * w)
    second = np.abs(np.diff(Y, 2))
    if not np.ptp(Y) > 0:
        return
    z = abs(np.diff(Y, 3))
    for k in np.argsort(-z)[:6]:
        if z[k] < max(0.014 * np.ptp(Y), 6 * np.median(z)):
            break
        a, b = T[k + 1 : k + 3]
        f, g = Y[k + 1 : k + 3]
        if abs(f - g) < 0.09 * z[k]:
            continue
        mag = abs(f - g)
        pos = 0.5 * (a + b)
        for i in range(35):
            pos = 0.5 * (a + b)
            y = s.test(x + pos * w)
            if abs(y - f) < abs(y - g):
                a, f = pos, y
            else:
                b, g = pos, y
            if i > 3 and abs(f - g) < 0.18 * mag:
                break
        else:
            return (x + pos * w, w, [f, g])


def surfaces(s, seed=783, attempts=10):
    rng = np.random.default_rng(seed)
    Q = s.eye
    columns = []
    miss = 0
    level = None
    for i in range(attempts):
        if columns and not miss:
            a = rng.uniform(-0.19, 0.19, (18, len(Q))) @ Q
            y = s.batch(0.5 + a)
            if np.ptp(y) < 0.54 * level:
                break
        x = rng.uniform(0.459, 0.541, s.n)
        if i % 3 != 2:
            step = 0.0045
            y = s.batch(x + step * np.vstack([Q, -Q])).reshape(2, -1)
            v = (y[0] - y[1]) @ Q
        else:
            v = rng.normal(size=len(Q)) @ Q
        if i % 3 == 1:
            v = (np.sign(v) @ Q.T) @ Q
        v = v / np.max(abs(v))
        guess = interval(s, v, x)
        a = None
        if guess:
            p, v, values = guess
            height = abs(values[0] - values[1])
            if level is not None and abs(height - level) > level * 0.001:
                continue
            a = s.attempt(s.remaining, align, p, v, values, reach=np.sqrt(s.n) * 0.5)
        if a is None:
            miss += 1
            if miss >= 4:
                break
            continue
        _, w, _ = a
        if columns and max(abs(np.array(columns) @ w)) > 1.0e-6:
            raise UnreliableModel
        miss = 0
        columns.append(w)
        level = height
        if len(columns) >= s.n:
            return
        Q = null_space(np.stack(columns)).T
    if columns:
        return np.stack(columns), Q


def wavebasis(s, U):
    if len(U) == 1:
        return U
    from ._projected import second

    x = np.full(s.n, 0.5)
    A = second(s, x, U, 0.00083)
    B = second(s, x, U, 0.00166)
    return np.linalg.eigh(4 * A - B)[1].T @ U


def trough(s, v, k=3):
    top = min(0.4999 / np.max(abs(v)), 0.92)
    T = np.linspace(-top, top, 157)
    y = s.batch(0.5 + T[:, None] * v)
    j = np.flatnonzero((y <= np.roll(y, 1)) & (y <= np.roll(y, -1)))
    if not len(j):
        raise UnreliableModel
    j = j[np.argsort(y[j])[:k]]
    out = []
    for i in j:
        a, b = T[max(0, i - 1)], T[min(len(T) - 1, i + 1)]
        r = minimize_scalar(
            lambda t: s.test(0.5 + t * v),
            bounds=(a, b),
            method="bounded",
            options={"xatol": 1.0e-12, "maxiter": 25},
        )
        out.append((r.fun, r.x))
    return min(out)[1]


def focus(s, U, seed=764, cap=6):
    n = len(U)
    r = Search(
        lambda z: s.test(0.5 + (z - 0.5) @ U),
        n,
        (np.zeros(n), np.ones(n)),
        s.remaining,
        seed,
    )
    R = []
    rng = np.random.default_rng(seed)
    for i in range(cap):
        x = 0.5 + (0.0 if i == 0 else 0.17) * rng.uniform(-1.0, 1.0, n)
        p = r.attempt(1200, radial, x, rng)
        if p is None:
            continue
        R.append(p)
        if len(R) < 2:
            continue
        # A failed local descent sometimes returns a carrier slope.
        # A single strong outlier must not suppress all the other rays.
        if len(R) >= 4:
            R.sort(key=lambda sample: -sample[2])
            if R[0][2] > 35 * R[1][2]:
                R.pop(0)
        cut = 0.009 * max(g for _, _, g in R)
        use = [(x, d) for x, d, g in R if g >= cut]
        if len(use) < 2:
            continue
        M = np.stack([r.eye - np.outer(d, d) for x, d in use])
        q = np.stack([A @ x for A, (x, d) in zip(M, use)])
        t = np.linalg.solve(M.sum(axis=0), q.sum(axis=0))
        if np.linalg.norm(M @ t - q) < 0.00032 and np.max(abs(t - 0.5)) < 0.89:
            return t - 0.5
    # When a weak normal is unreliable, try consistent pairs of stronger rays.
    if len(R) >= 3 and n > 2:
        use = sorted(R, key=lambda v: -v[2])
        for j, (x, u, h) in enumerate(use):
            if h < 0.01 * use[0][2]:
                break
            for y, v, k in use[:j]:
                if abs(u @ v) > 0.985:
                    continue
                A = r.eye - np.outer(u, u)
                B = r.eye - np.outer(v, v)
                t = np.linalg.solve(A + B, A @ x + B @ y)
                if np.linalg.norm(A @ (t - x)) < 0.00012 and max(abs(t - 0.5)) < 0.8:
                    return t - 0.5
    raise UnreliableModel


def cap(s, seed=834):
    from scipy.optimize import least_squares
    from ._fractional import focus

    n = s.n
    rng = np.random.default_rng(seed)
    A = rng.uniform(-0.485, 0.485, (280, n))
    Y = s.batch(0.5 + A)
    offset = Y.mean()
    scale = Y.std()
    y = (Y - offset) / scale
    norm = (A * A).sum(axis=1)
    c0 = np.linalg.lstsq(np.column_stack([A, norm, np.ones(len(A))]), y, rcond=None)[0]
    if c0[n] <= 0:
        raise UnreliableModel
    t = -0.5 * c0[:n] / c0[n]

    def model(R, J=False):
        c = R[:n]
        u = R[n : 2 * n]
        a, b, k = R[-3:]
        V = A - c
        r = (V * V).sum(axis=1)
        f = r - 2 * (V @ u)
        z = (abs(f) + 1.0e-26) ** 0.25
        if J:
            g = -0.5 * b * np.sign(f) / z**3
            return np.column_stack(
                [
                    -2 * a * V + g[:, None] * (V - u),
                    g[:, None] * V,
                    r,
                    z,
                    np.ones(len(V)),
                ]
            )
        return a * r + b * z + k - y

    b = 0.19 * c0[n]
    sel = y > np.quantile(y, 0.27)
    for j in range(7):
        init = np.r_[t, rng.uniform(-0.12, 0.12, n) * (j != 0), c0[n], b, c0[-1]]
        out = least_squares(
            lambda x: model(x)[sel],
            init,
            jac=lambda x: model(x, True)[sel],
            method="lm",
            max_nfev=110,
        )
        if max(abs(model(out.x))) > 1.0e-3:
            continue
        a = least_squares(
            model,
            out.x,
            jac=lambda x: model(x, True),
            method="lm",
            max_nfev=75,
            ftol=1.0e-14,
            xtol=1.0e-14,
            gtol=1.0e-14,
        ).x
        if max(abs(model(a))) > 2.0e-8 or max(abs(a[:n])) > 0.50:
            continue
        x = 0.5 + a[:n]
        s.test(x)
        focus(s, x, scale, offset + scale * a[-1])
        s.attempt(440, refine)
        if n == 2:
            from ._components import neighbors

            s.attempt(480, neighbors)
        return True


def angular(q):
    if q.n < 2:
        return q.attempt(q.remaining, jump)
    verified = False
    for seed, step, b in [
        (725, 0.29, 6.0),
        (883, 0.47, 8.6),
        (524, 0.21, 5.1),
        (291, 0.79, 12.0),
        (745, 0.37, 8.0),
    ]:
        result = q.attempt(q.remaining, block, points=22, h=step, b=b, seed=seed)
        if result is None:
            continue
        v = 1.0e-5 * np.cos(1.394 * np.arange(q.n))
        a, c = q.batch(q.x + np.stack([v, -v])) - q.best
        if abs(a - c) < 1.0e-6 * (abs(a) + abs(c)):
            if verified or q.n < 4:
                return True
            verified = True
    if verified:
        return True
    q.attempt(q.remaining, jump, max(9, 2 * q.n), 20)


def joined(q, waves=False):
    for seed in (783, 1074):
        got = q.attempt(q.remaining, surfaces, seed)
        if got is None:
            continue
        S, U = got
        if len(U) < (1 if waves else 2):
            continue
        p = np.array([trough(q, v) for v in S])
        if waves:
            R = wavebasis(q, U)
            a = locatewaves(q, np.full(q.n, 0.5), R) @ R
        else:
            a = q.attempt(q.remaining, focus, U, seed=764, cap=7)
            if a is None:
                a = q.attempt(
                    q.remaining, focus, U, seed=481 + int(seed != 783) * 955, cap=9
                )
            if a is None:
                continue
            a = a @ U
        x = 0.5 + p @ S + a
        if max(abs(x - 0.5)) > 0.501:
            continue
        q.test(x)
        if not waves:
            q.attempt(130 * q.n, sharpen)
        else:
            q.attempt(66 * q.n, bfgs)
        q.attempt(60 * q.n, polish, high=1.0e-6, low=1.0e-13, cycles=3)
        return True


def triad(s, groups):
    first = groups[0].indices
    if len(first) < 3 or len(first) > 10:
        return
    if groups[0].contrast < 3 * groups[1].contrast:
        return
    a, b = [g.indices for g in groups[1:]]
    from ._creases import detect_ridges

    def angular_probe(I):
        q = s.section(I, s.x, 18)
        return detect_ridges(q, np.cos(1.719 * np.arange(len(I)) + 0.73))

    if not angular_probe(a):
        a, b = b, a
        if not angular_probe(a):
            return
    q = s.section(first, s.x, s.remaining)
    if not joined(q):
        return
    q = s.section(a, s.x, s.remaining)
    q.test(s.x[a])
    q.attempt(4000 + 980 * q.n, angular)
    q = s.section(b, s.x, s.remaining)
    if not q.attempt(q.remaining, cap):
        q.attempt(q.remaining, find)
    if q.x is None:
        return
    q.attempt(q.remaining, refine)
    if q.n == 2 and s.remaining >= 49:
        # Small slices have a coarser grid after normalization.
        j = s.active[b]
        grid = np.arange(-3, 4)
        delta = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
        pts = np.tile(s.point, (len(delta), 1))
        pts[:, j] += delta * np.spacing(s.point[j])
        s.physical_batch(pts)
    return 15


def tilted_cap(s, seed=918):
    """Jointly estimate quadratic curvature, a weak linear term and a fractional power."""
    from scipy.optimize import least_squares
    from ._fractional import focus

    n = s.n
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.482, 0.482, (280, n))
    z = s.batch(0.5 + X)
    offset = z.mean()
    scale = z.std()
    y = (z - offset) / scale
    ii, jj = np.triu_indices(n)
    A = np.column_stack([X[:, ii] * X[:, jj], X, np.ones(len(X))])
    a = np.linalg.lstsq(A, y, rcond=None)[0]

    def matrix(v):
        B = np.zeros((n, n))
        B[ii, jj] = v
        return (B + B.T) * 0.5

    H = matrix(a[: -n - 1])
    if np.min(np.linalg.eigvalsh(H)) <= 0:
        return
    c = -0.5 * np.linalg.solve(H, a[-n - 1 : -1])

    def residual(w, jac=False):
        x = w[:n]
        e = w[n : 2 * n]
        H = matrix(w[2 * n : -2])
        k, l = w[-2:]
        V = X - x
        D = V @ H
        a = (D * V).sum(1)
        G = a + V @ e
        T = (np.abs(G) + 1.0e-26) ** 0.25
        if not jac:
            return a + k * T + l - y
        g = 0.25 * k * np.sign(G) / T**3
        return np.column_stack(
            [
                -2 * D - g[:, None] * (2 * D + e),
                g[:, None] * V,
                (1.0 + g[:, None]) * V[:, ii] * V[:, jj],
                T,
                np.ones(len(T)),
            ]
        )

    for frac in [0.42, 0.23, 0.62]:
        good = y > np.quantile(y, frac)
        for i in range(4):
            start = np.r_[
                c,
                rng.normal(size=n) * (0.15 * i),
                a[: -n - 1],
                0.42,
                a[-1] - 0.42 - c @ H @ c,
            ]
            r = least_squares(
                lambda w: residual(w)[good],
                start,
                jac=lambda w: residual(w, True)[good],
                method="lm",
                max_nfev=105,
            )
            if np.max(abs(residual(r.x))) > 0.02:
                continue
            b = least_squares(
                residual,
                r.x,
                jac=lambda w: residual(w, True),
                method="lm",
                max_nfev=55,
                ftol=1.0e-14,
                xtol=1.0e-14,
                gtol=1.0e-14,
            ).x
            if max(abs(b[:n])) > 0.5 or np.max(abs(residual(b))) > 1.0e-8:
                continue
            x = 0.5 + b[:n]
            s.test(x)
            focus(s, x, scale, offset + scale * b[-1])
            s.attempt(430, refine)
            if n == 2:
                from ._components import neighbors

                s.attempt(480, neighbors)
            return True
