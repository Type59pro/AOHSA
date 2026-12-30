"""Oblique mode separation and refinement on the true feasible box."""

import numpy as np
from .._local import curvature
from .._search import UnreliableModel
from . import _congruence as cg, _fold as ff, _symmetry as sy
from ._crossing import coords


def split(s):
    H = cg.measure(s, k=6 if s.n >= 20 else 10)
    loss, M, L = cg.commute(H, s.n, precond=0.76)
    offers = 5 + np.argsort(-(loss[5:] / np.maximum(loss[4:-1], 1.0e-25)))
    for num in offers[:3]:
        if num > s.n - 2 or loss[num - 1] > 1.0e-4:
            continue
        try:
            parts = cg.identify(H, k=num)
            parts = consistent(H, num, parts)
            if sum(a.shape[1] > 1 for a in parts) != 3:
                continue
            sets = cg.correct(s, parts, again=False)
            if sets is None:
                continue
            sets = cg.correct(s, sets, seed=1241, again=False)
            if sets is None:
                continue
            main = sets[:3]
            K = cg.activity(s, main)
            R = main.pop(np.argmax(K[:, 0]))
            E = main.pop(np.argmax(np.delete(K[:, 2], np.argmax(K[:, 0]))))
            B = main[0]
            return [E, B, R, np.column_stack(sets[3:])]
        except (UnreliableModel, np.linalg.LinAlgError):
            continue
    raise UnreliableModel


def small(s, U, count=45, seed=7357, anchor=None):
    q = cg.Slice(s, U, np.full(s.n, 0.5))
    X = np.random.default_rng(seed).uniform(0.18, 0.82, (count, 2))
    if anchor is not None:
        q = cg.Slice(s, U, 0.5 + U @ anchor)
        X = 0.5 + 0.094 * (X - 0.5)
    P = []
    for x in X:
        H1, g1, *_ = curvature(q, x, 0.00004)
        H2, g2, *_ = curvature(q, x, 0.00008)
        v = np.linalg.solve(4 * H1 - H2, 4 * g1 - g2)
        P.append(np.array([v[1], -v[0]]) / np.linalg.norm(v))
    Y = np.einsum("ij,ij->i", P, X)
    P = np.array(P)
    u = np.linalg.lstsq(P, Y, rcond=None)[0]
    for _ in range(12):
        d = abs(P @ u - Y)
        w = 1.0 / np.maximum(d, max(1.0e-16, np.median(d)))
        u = np.linalg.lstsq(P * w[:, None], Y * w, rcond=None)[0]
    return u - 0.5 + (0 if anchor is None else anchor)


def locate(s, U, V, H, count=14):
    D = V @ U.T
    Z = coords(s, U.T, H, V, count)
    if len(Z):
        # Both incident fits can be weak. Re-estimate only the edges
        # needed to cover the directions with no reliable observation.
        from ._reflection import duet

        weak = set(range(len(D)))
        for i, j, r, t, c, mag in Z:
            if c < 2e-05:
                weak.difference_update([int(i), int(j)])
        for row in sorted(Z, key=lambda r: r[4]):
            i, j = map(int, row[:2])
            if not (i in weak or j in weak) or s.remaining < 3900:
                continue
            ans = duet(s, D[i], D[j], 21)
            if ans is not None and ans[1] < row[4]:
                row[2:4] = ans[0]
                row[4] = ans[1]
                if ans[1] < 2e-05:
                    weak.difference_update([i, j])
    y = np.zeros(len(D))
    w = np.zeros(len(D))
    for a, b, r, t, c, mag in Z:
        ij = np.array([a, b], int)
        z = 1.0 / max(1.0e-13, c) ** 2
        y[ij] += z * np.array([r, t])
        w[ij] += z
    est = y / np.maximum(w, 1.0e-15)
    return est, D, Z


def align(s, z, D):
    k = len(z)
    offsets = np.array([0.009, 0.023, 0.048, 0.081, 0.14, 0.192])[:, None]
    scale = np.clip(0.49 / np.max(abs(D), axis=1) - abs(z), 0.019, 0.195)
    offsets = offsets * scale / 0.195

    def f(z):
        t = z + np.vstack([offsets, -offsets])
        a, b = np.split(
            s.batch((0.5 + t[:, :, None] * D).reshape(-1, s.n)).reshape(-1, k), 2
        )
        return a - b, np.ptp(np.vstack([a, b]), axis=0)

    h = 1.0e-5
    for _ in range(4):
        g = (f(z + h)[0] - f(z - h)[0]) / (2 * h)
        r, p = f(z)
        z = z - np.clip(
            np.sum(r * g, axis=0) / np.maximum(np.sum(g * g, axis=0), 1.0e-15),
            -0.002,
            0.002,
        )
    return z


def newton(s, U, z):
    for h in [0.000021, 0.000004, 0.0000017, 0.0000011, 0.0000007, 0.00000045]:
        q = cg.Slice(s, U, 0.5 + U @ z)
        H, g, x, y = curvature(q, np.full(q.n, 0.5), h)
        dy = -np.linalg.solve(H, g)
        if np.linalg.norm(dy) > 0.007:
            break
        z = z + dy
    return z


def center(s, E):
    if E.shape[1] == 2:
        x = small(s, E)
        return small(s, E, count=32, seed=7758, anchor=x)
    f, H = cg.data(s, E, np.full(s.n, 0.5), k=14)
    V = sy._recover(H, 16)
    if V is None:
        raise UnreliableModel
    est, D, Z = locate(s, E, V, H, 12)
    z = align(s, est, D)
    # Near a radial minimum an error in one axis changes the curvature
    # on its neighbors. Fit in the aligned slice and then move together.
    if s.remaining > 4400:
        v = 0.5 + z @ D
        offset = np.linspace(-0.021, 0.021, 99)
        yy = s.batch((v + offset[:, None, None] * D).reshape(-1, s.n)).reshape(
            len(offset), len(D)
        )
        i, j = np.unravel_index(yy.argmin(), yy.shape)
        z[j] += offset[i]
    return z @ V


def consistent(H, num, parts):
    def residual(c):
        if sum(a.shape[1] > 1 for a in c) != 3:
            return np.inf
        u = np.column_stack(c)
        labels = np.repeat(np.arange(len(c)), [a.shape[1] for a in c])
        h = u.T @ H @ u
        v = np.linalg.norm(h, axis=(0, 2))
        mask = labels != labels[:, None]
        return np.linalg.norm(
            (np.linalg.norm(h, axis=0) / np.sqrt(np.outer(v, v)))[mask]
        )

    if residual(parts) < 0.00026:
        return parts
    pool = [parts] + [cg.identify(H, k=num, seed=r) for r in [46, 2122]]
    return min(pool, key=residual)


def combine(s, C):
    E, B, R, S = C
    Q = np.column_stack(C)
    D = np.linalg.inv(Q)
    w = D[-S.shape[1] :]
    z = np.array([ff.segmented(s, u, v, 181, 1.12, polish=6) for u, v in zip(S.T, w)])
    t = cg.polynomial(s, R)
    e = newton(s, E, center(s, E))
    base = np.full(s.n, 0.5)
    base = base + (S @ z + R @ t + E @ e)
    if np.max(abs(base - 0.5)) > 0.48:
        base = np.full(s.n, 0.5)
    X, y = cg.sampleC(s, B, base, qty=440)
    b = cg.lifted(X, y)
    return np.r_[e, b, t, z]


def likely(s):
    shape = getattr(s, "chord_shape", None)
    if shape:
        rough = shape[1]
    else:
        d = np.cos(1.719 * np.arange(s.n) + 0.73)
        y = s.batch(0.5 + np.arange(-6.0, 7.0)[:, None] * 0.0072 * d)
        rough = np.linalg.norm(np.diff(y, 3)) / np.linalg.norm(np.diff(y))
    if rough < (0.004 if s.n <= 14 else 0.056) or rough > 2.1:
        return False
    rng = np.random.default_rng(616)
    u = rng.choice([-1.0, 1.0], (9, s.n)) * rng.uniform(0.29, 0.492, (9, s.n))
    y0 = s.test(np.full(s.n, 0.5))
    Y = (
        s.batch(
            (0.5 + np.array([-1.0, -0.5, 0.5, 1.0])[:, None, None] * u).reshape(-1, s.n)
        ).reshape(4, -1)
        - y0
    )
    m = Y[1] + Y[2]
    f = Y[0] + Y[3]
    short = (
        s.n <= 14
        and min(f) > -0.01 * max(f)
        and min(f) < 0.22 * max(f)
        and np.median(f) > 4.1 * np.median(m)
        and np.median(f / m) > 4.0
        and 0.046 * np.ptp(Y) < np.median(f) < 1.13 * np.ptp(Y)
    )
    typical = (
        rough >= 0.056
        and np.median(f) > 4.1 * np.median(m)
        and min(f) > 0
        and min(f) < (0.14 if s.n < 18 else 0.39) * max(f)
        and np.median(f / m) > 4.3
        and np.median(f) < 1.13 * np.ptp(Y)
    )
    if not (short or typical):
        return False
    x = 0.5 + np.random.default_rng(921).uniform(-0.016, 0.016, s.n)
    h = 3.0e-5
    g = abs(s.batch(x + h * s.eye) - s.batch(x - h * s.eye))
    # Reject fast local oscillations at a scale that dominates the
    # broad even profile. In that case the split is not economical.
    if s.n >= 17 and np.linalg.norm(g) > 1.5 * h * np.ptp(Y):
        return False
    return np.percentile(g, 20) > (0.014 if typical else 0.083) * max(g) and (
        s.n < 17 or np.percentile(g, 75) > 0.21 * max(g)
    )


def explore(s):
    if not likely(s):
        return False
    C = split(s)
    if C[0].shape[1] == 3 or C[1].shape[1] > 8 or C[2].shape[1] > 14:
        raise UnreliableModel
    z = combine(s, C)
    x = 0.5 + np.column_stack(C) @ z
    s.test(x)
    cg.sharp(s)
    return True
