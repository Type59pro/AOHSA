"""Identify a discontinuity and recover the space of its transverse slopes.

Sample the two sides at two different distances to cancel smooth terms.
All probes, including rejected identifications, use the common FE meter.
"""

from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space

from .._search import UnreliableModel


def promising(s):
    rng = np.random.default_rng(526)
    p = 0.5 + rng.uniform(-0.003, 0.003, s.n)
    v = rng.uniform(-1.0, 1.0, s.n)
    y = s.batch(p + np.arange(-29, 30)[:, None] * 0.001 * v)
    z = abs(np.diff(y, 3))
    if np.max(z) > max(10 * np.median(z), 0.0007 * np.ptp(y)):
        return True
    high = abs(np.diff(y, 6))
    if s.n <= 24 and np.max(high) > 4.0e-8 * np.ptp(y):
        return True
    return np.max(high) > max(12 * np.median(high), 4.0e-10 * np.ptp(y))


def bracket(s, seed=526):
    if seed == 526 and getattr(s, "bracket_cache", None) is not None:
        first = s.bracket_cache
        s.bracket_cache = None
        return first
    rng = np.random.default_rng(seed)
    n = s.n
    for turn in range(3):
        p = 0.5 + rng.uniform(-0.003, 0.003, n)
        v = rng.uniform(-1.0, 1.0, n)
        T = np.arange(-116, 117) * 0.001
        y = s.batch(p + T[:, None] * v)
        if not np.isfinite(y).all():
            return
        d = np.diff(y)
        z = d[1:-1] - (d[:-2] + d[2:]) / 2
        baseline = max(2.0e-9 * np.ptp(y), np.median(abs(z)))
        ids = np.argsort(-abs(z) / (1.0 + abs(T[1:-2]) / 0.01))
        for k in ids[:6]:
            if abs(z[k]) < 10 * baseline:
                continue
            interval = T[k + 1 : k + 3].copy()
            values = y[k + 1 : k + 3].copy()
            ok = True
            abs(values[1] - values[0])
            for j in range(38):
                m = 0.5 * sum(interval)
                val = s.test(p + m * v)
                side = int(abs(val - values[0]) > abs(val - values[1]))
                interval[side] = m
                values[side] = val
                if j in [4, 11, 22, 33]:
                    if abs(values[0] - values[1]) < 0.15 * abs(z[k]):
                        ok = False
                        break
                    if j == 33 and abs(values[0] - values[1]) < 1.0e-8 * np.ptp(y):
                        ok = False
                        break
            if ok:
                return p + m * v, v, values


def binary(s, p, v, r, depth, mag):
    len(p)
    x = p - r * v
    y = p + r * v
    a = s.batch(x)
    b = s.batch(y)
    if min(abs(a - b)) < 0.5 * mag or max(abs(a - b)) > 2.5 * mag:
        raise UnreliableModel
    mid = 0.5 * (a + b)
    inc = np.sign(b - a)
    for i in range(depth):
        t = (x + y) / 2
        q = s.batch(t)
        right = (q - mid) * inc > 0.0
        x[~right] = t[~right]
        y[right] = t[right]
    return (x + y) / 2


def align(s, p, v, values, *, weak=False, reach=0.40, known=None):
    mag = abs(values[1] - values[0])
    # Identify coordinates which displace this jump before bisecting.
    radii = [(5.0e-7, 2.0), (2.0e-8, 19.0)] if weak else [(7.0e-6, 2.0), (6.0e-7, 14.0)]
    root = p + radii[0][0] * s.eye
    h = 8.0e-13 if weak else 4.0e-12
    if known is not None:
        root = root[len(known) :]
    crossing = s.batch(root + h * v) - s.batch(root - h * v)
    active = np.abs(crossing) < 0.5 * mag
    if known is not None:
        active = np.r_[known, active]
    if not active.any():
        return
    I = s.eye[active]
    for delta, span in radii:
        t = s.attempt(
            s.remaining,
            binary,
            p + delta * I,
            v,
            span * delta,
            (21 if weak else 19) if span < 4 else 23,
            mag,
        )
        if t is not None:
            break
    if t is None:
        return
    axis = ((p + delta * I - t) @ v) / (v @ v * delta)
    axis /= np.linalg.norm(axis)
    if abs(axis @ v[active]) < (0.02 if weak else 0.035):
        return
    basis = null_space(axis[None, :]).T @ I
    w = axis @ I
    if len(basis):
        span, depth = (0.000026, 34) if weak else (0.00036, 37)
        for step in [0.019, 0.004, 0.001] if weak else [0.035, 0.008, 0.001]:
            sites = p + step * basis
            t = s.attempt(s.remaining, binary, sites, w, step * span, depth, mag)
            if t is not None:
                break
        if t is None:
            return
        corr = (sites - t) @ w / step
        w = w + corr @ basis
        w /= np.linalg.norm(w)
    offset = (p - 0.5) @ w
    if abs(offset) > reach:
        return
    Q = null_space(w[None, :]).T
    return 0.5 + offset * w, w, Q


class Sheet:
    def __init__(self, s, c, u, D):
        self.s = s
        self.c = c
        self.u = u
        self.D = D
        self.n = len(D)

    def value(self, X, h=1.4e-10, check=False):
        s = self.s
        if max(abs(X - 0.5).ravel()) > 0.4999:
            raise UnreliableModel
        p = np.stack([X + a * h * self.u for a in (-2.0, -1.0, 1.0, 2.0)])
        y = s.batch(p.reshape(-1, s.n)).reshape(4, -1)
        a, b, c, d = y
        v = 2 * (c - b) - (d - a)
        if check and np.max(abs((d - a) - (c - b)) / abs(v)) > 1.0e-3:
            raise UnreliableModel
        return abs(v)

    def log(self, x, h=1.4e-10, check=True):
        if getattr(self, "precise", False):
            h = 4.5e-13
        return np.log(self.value(self.c + x @ self.D, h, check))


def detect(s, seed=526):
    b = bracket(s, seed)
    if b is None:
        return
    level = abs(b[2][1] - b[2][0])
    if (
        s.population is not None
        and np.isfinite(s.population.costs).all()
        and level > 0.004 * np.ptp(s.population.costs)
    ):
        other = s.attempt(870, bracket, seed + 811)
        if (
            other is not None
            and abs(abs(other[2][1] - other[2][0]) - level) < 1.0e-6 * level
        ):
            s.flat_jump = True
            s.major_fold = True
            return
    info = align(s, *b)
    if info is None:
        return
    return Sheet(s, *info)


def jump2(g, X, h=3.0e-12):
    P = g.c + X @ g.D
    v = g.s.batch(np.vstack([P + h * g.u, P - h * g.u])).reshape(2, -1)
    return np.log(abs(v[0] - v[1]))


def project(gate, m=3, rho=0.16, count=12, dense=False):
    n = gate.n
    rng = np.random.default_rng(3865)
    # Query gradients transverse to a common low-dimensional subspace.
    A = np.linalg.qr(rng.normal(size=(n, n)))[0]
    W = A[:m]
    B = A[m:]
    points = np.zeros((count, n))
    for i in range(1, count):
        z = rng.normal(size=m) @ W
        step = min(0.4 / np.max(abs(z @ gate.D)), rho * np.sqrt(n) / np.linalg.norm(z))
        points[i] = z * step * rng.uniform(0.4, 1.15)

    # Finite differences around transverse sites.
    # A short two-sided stencil calibrates the number of directions.
    # Estimate the remaining slopes using one side, then remove the
    # orthogonal displacement with larger chords after the fit.
    if (n >= 40 or (getattr(gate, "broad", False) and n >= 23)) and count <= 8:
        cal = 8 if n < 35 else 8 if getattr(gate, "broad", False) and n <= 64 else 12
        step = 0.0005
        sub = B[:cal]
        X = points[:, None, :] + np.concatenate([sub, -sub])[None, :, :] * step
        y = jump2(gate, X.reshape(-1, n)).reshape(count, 2, -1)
        first = (y[:, 0] - y[:, 1]) / (2 * step)
        a = np.linalg.svd(first, compute_uv=False)
        h = 3e-06
        P = points[:, None, :] + h * B[cal:]
        val = jump2(gate, P.reshape(-1, n)).reshape(count, -1)
        g = (val - jump2(gate, points)[:, None]) / h
        G = np.column_stack([first, g])
        _, _, v = np.linalg.svd(G, full_matrices=False)
        return W, points, G @ B, a, v @ B

    def gradient(h):
        X = points[:, None, :] + np.concatenate([B, -B])[None, :, :] * h
        Y = jump2(gate, X.reshape(-1, n)).reshape(count, 2, -1)
        return (Y[:, 0] - Y[:, 1]) / (2 * h)

    h = 0.0005 if not dense else 0.004
    G = gradient(h)
    if dense:
        G = (4 * G - gradient(2 * h)) / 3
    _u, a, v = np.linalg.svd(G, full_matrices=False)
    v = v @ B
    return W, points, G @ B, a, v


def sample(gate, D, num, rng, initial=None):
    n = gate.n
    p = len(D)
    Z = rng.normal(size=(num, p))
    X = Z @ D
    radius = np.linalg.norm(X, axis=1)
    limits = (0.489 - np.max(abs(gate.c - 0.5))) / np.max(abs(X @ gate.D), axis=1)
    step = np.minimum(0.30 * np.sqrt(n) / radius, limits)
    if initial is None:
        return X * (step * rng.uniform(0.08, 1.0, (num,)))[:, None]


def modes(a):
    ratios = a[:-1] / np.maximum(1.0e-20, a[1:])
    if (
        len(a) <= 7
        and a[-1] > 8.0e-8
        and not np.any((ratios > 90) & (a[1:] < 1.0e-6) & (a[:-1] > 1.0e-5))
    ):
        return len(a)
    candidates = np.flatnonzero((ratios > 55) & (a[1:] < 3.0e-6) & (a[:-1] > 3.0e-6))
    if len(candidates):
        return int(candidates[-1] + 1)
    return int(np.sum(a > 1.0e-6))


def get(s, num=430, design="tails", count=11, seed=526, g=None):
    for j in range(3 if g is None else 0):
        g = s.attempt(s.remaining, detect, seed + 811 * j)
        if getattr(s, "major_fold", False):
            return
        if g is not None:
            break
        if (
            j == 0
            and s.population is not None
            and s.budget < 1500 * s.population.size
            and s.n <= 40
        ):
            from ._activity import ratios

            b, _, u, e = np.median(ratios(s), axis=0)
            if (
                (-9.0 < b < -4.0 or (s.n <= 18 and -4.0 < b < -2.0))
                and -0.99 < u < -0.11
                and e < -5.0
            ):
                break
    if g is None:
        raise UnreliableModel
    # When almost every coordinate displaces the sheet, the weakest
    # singular directions can fall below the resolution of a pilot.
    if s.n >= 40 and count == 7 and np.count_nonzero(abs(g.u) > 1e-9) > 0.8 * s.n:
        count = 9
        num = 520
    # A stationary jump has no radial mixture to infer.
    compact = getattr(g, "broad", False) and 34 < s.n <= 64
    X = np.random.default_rng(948).uniform(-0.102, 0.102, (3 if compact else 8, g.n))
    val = s.attempt(32, lambda s: g.log(X, check=False))
    if val is not None and np.ptp(val) < 1.0e-5:
        s.flat_jump = True
        return
    n = s.n
    used = s.ne
    W, T, G, a, v = project(g, count=count, dense=n <= 18)
    used2 = s.ne
    k = modes(a)
    robust = getattr(g, "broad", False) and n > 64
    if robust:
        ratios = a[:-1] / np.maximum(1.0e-20, a[1:])
        sep = np.flatnonzero((ratios > 100) & (a[1:] < 2.0e-8) & (a[:-1] > 5.0e-7))
        if len(sep) and len(a) >= 7 and sep[-1] >= 4:
            k = int(sep[-1] + 1)
    if not 2 <= k <= 7:
        raise UnreliableModel
    if getattr(g, "broad", False) and k >= 6 and n >= 20:
        num = max(num, 156 if n <= 34 else 158 if n <= 64 else 264)
    V = np.vstack([v[:k], W])
    rng = np.random.default_rng(477)
    if design == "tails":
        X = sample(g, V, num, rng)
        # Give the less visible independent directions extra coverage.
        Z = V[rng.integers(0, k, size=num)]
        m = np.arange(0, num, 2)
        Z = Z[m] * rng.choice([-1.0, 1.0], len(m))[:, None]
        Z += (
            rng.normal(size=(len(m), len(V)))
            @ V
            * rng.uniform(0.015, 0.24, (len(m), 1))
        )
        scale = (0.483 - np.max(abs(g.c - 0.5))) / np.max(abs(Z @ g.D), axis=1)
        X[m] = Z * (scale * rng.uniform(0.45, 0.98, len(m)))[:, None]
    else:
        X = sample(g, V, num, rng)
    if compact and k >= 6:
        y = jump2(g, X, h=7e-14)
        probe = jump2(g, T, h=7e-14)
    else:
        y = g.log(X, check=False)
        probe = g.log(T, check=False)
    X = np.vstack([T, X])
    y = np.r_[probe, y]
    m = num // 5
    ans = SimpleNamespace(
        W=W,
        T=T,
        G=G,
        a=a,
        v=v,
        D=V,
        X=X[:-m],
        y=y[:-m],
        XT=X[-m:],
        test=y[-m:],
        used=used,
        used2=used2,
        center=g.c,
        normal=g.u,
        directions=g.D,
        d=n,
    )
    if robust:
        ans.rank = k
    return ans


def edge(s, width=64, dx=0.0015, seed=526):
    n = s.n
    rng = np.random.default_rng(seed)
    p = 0.5 + rng.uniform(-0.003, 0.003, n)
    v = rng.uniform(-1.0, 1.0, n)
    t = np.arange(-width, width + 1) * dx
    z = s.batch(p + t[:, None] * v)
    if not np.isfinite(z).all():
        return
    d = np.diff(z)
    e = abs(d[1:-1] - 0.5 * (d[:-2] + d[2:]))
    strength = max(1.5e-8 * np.ptp(z), 7 * np.median(e))
    ids = np.argsort(-e / (1 + abs(t[1:-2]) / 0.01))
    for k in ids[:5]:
        if e[k] <= strength:
            continue
        a = t[k + 1 : k + 3].copy()
        b = z[k + 1 : k + 3].copy()
        for j in range(39):
            m = 0.5 * sum(a)
            y = s.test(p + m * v)
            u = int(abs(y - b[0]) > abs(y - b[1]))
            a[u] = m
            b[u] = y
            if j in (4, 12, 28) and abs(b[1] - b[0]) < 0.16 * e[k]:
                break
        else:
            return p + m * v, v, b


def contrast(s, root, h=6.0e-6, offset=0.016):
    p, v, b = root
    # Compare the extrapolated size of the same jump after moving the chord.
    dirs = np.random.default_rng(834).uniform(-1, 1, (2, s.n))
    X = p + np.vstack((np.zeros(s.n), dirs)) * h * offset
    k = np.array([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
    vals = s.batch((X[:, None, :] + np.outer(k * h, v)).reshape(-1, s.n)).reshape(
        len(X), -1
    )
    w = np.array([1.0, -4.0, 6.0, -4.0, 4.0, -6.0, 4.0, -1.0])
    mag = vals @ w
    level = abs(np.diff(b)[0])
    return np.ptp(mag) / level, np.max(abs(mag - (b[1] - b[0]))) / level


def verify(s, root, offset=0.00005, depth=32):
    p, v, b = root
    level = np.abs(b[1] - b[0])
    w = np.random.default_rng(755).uniform(-1, 1, s.n)
    q = p + offset * w
    interval = np.array([-1.0, 1.0]) * offset * 4.0
    vals = s.batch(q + np.outer(interval, v))
    if abs(vals[1] - vals[0]) < 0.45 * level:
        return
    for j in range(depth):
        m = 0.5 * (interval[0] + interval[1])
        y = s.test(q + m * v)
        i = int(abs(y - vals[1]) < abs(y - vals[0]))
        interval[i] = m
        vals[i] = y
        if j in (5, 16) and abs(vals[1] - vals[0]) < 0.68 * level:
            return
    return abs((vals[1] - vals[0]) / (b[1] - b[0]) - 1)


def prompt(s):
    from ._lift import pipeline

    r = edge(s, width=43, dx=0.001)
    if not r:
        return
    change = verify(s, r)
    if s.n <= 18:
        if change is None:
            change = verify(s, r, offset=3.0e-6)
        if change is None:
            change = verify(s, r, offset=2.0e-7)
        if change is not None and change <= 2.0e-6:
            s.simple_edge = True
    if not change or not 2.0e-6 < change < 0.2:
        return
    if contrast(s, r, h=3.0e-6)[1] > 1.0e-4:
        return
    if s.n <= 18:
        p, v, b = r
        X = p + 7.0e-6 * s.eye[: min(5, s.n)]
        if np.all(
            abs(s.batch(X + 4.0e-12 * v) - s.batch(X - 4.0e-12 * v))
            < 0.5 * abs(b[1] - b[0])
        ):
            X = p + 7.0e-6 * s.eye[5:]
            if np.all(
                abs(s.batch(X + 4.0e-12 * v) - s.batch(X - 4.0e-12 * v))
                < 0.5 * abs(b[1] - b[0])
            ):
                return
    else:
        p, v, b = r
        X = p + 7.0e-6 * s.eye[:9]
        active = abs(s.batch(X + 4.0e-12 * v) - s.batch(X - 4.0e-12 * v)) < 0.5 * abs(
            b[1] - b[0]
        )
        if active.all():
            return
        from ._steep import noisy

        if getattr(s, "power_chain", False) and noisy(s):
            return
    sheet = align(s, *r, known=active if 34 < s.n <= 64 else None)
    if sheet is None:
        return
    gate = Sheet(s, *sheet)
    samples, fine, count, margin = (
        (116, 96, 7, 1)
        if s.n <= 18
        else (156, 20, 6, 0)
        if s.n <= 34
        else (129, 6, 6, 0)
        if s.n <= 64
        else (209, 180, 7, 0)
    )
    gate.broad = True
    block = s.attempt(s.remaining, get, g=gate, num=samples, count=count)
    if (
        34 < s.n <= 64
        and (block is None or len(block.D) - len(block.W) >= 6)
        and not getattr(s, "flat_jump", False)
    ):
        from ._lift import rapid_jump

        if block is not None and s.attempt(58 * s.n + 400, rapid_jump, block):
            return True
        # A poorly separated direction warrants a fully paired refit.
        gate.broad = False
        block = get(s, g=gate, num=267, count=6)
        if block is not None:
            return pipeline(s, block, quick=(140, 1))
    if block is not None:
        if 18 < s.n <= 64 and len(block.D) - len(block.W) >= 6:
            fine, margin = (12, 0) if s.n <= 34 else (140, 1)
        return pipeline(s, block, quick=(fine, margin))
