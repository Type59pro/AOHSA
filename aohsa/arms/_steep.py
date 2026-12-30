"""Resolve weak discontinuities on a rough, steep background."""

from types import SimpleNamespace

import numpy as np

from .._search import UnreliableModel
from ._mixture import choosefit, unpack
from ._sheet import Sheet, align, sample


def noisy(s):
    rng = np.random.default_rng(1036)
    v = rng.uniform(-1.0, 1.0, s.n)
    p = 0.5 + rng.uniform(-0.003, 0.003, s.n)
    hs = np.array([1.0e-8, 1.0e-6])
    y = s.batch(
        (p + np.arange(-4.0, 5.0)[:, None] * v * hs[:, None, None]).reshape(-1, s.n)
    ).reshape(len(hs), 9)
    z = np.linalg.norm(np.diff(y, 3, axis=1), axis=1)
    w = np.ptp(y, axis=1)
    return z[0] > 3.0e-8 * w[0] and z[1] > 1.0e-5 * w[1]


def stronger(s, seed=526, radius=0.003, tries=3, wide=False):
    rng = np.random.default_rng(seed)
    n = s.n
    for turn in range(tries):
        p = 0.5 + rng.uniform(-radius, radius, n)
        if wide:
            v = rng.choice([-1.0, 1.0], n)
            T = np.arange(-127, 128) * 0.0035
        else:
            v = rng.uniform(-1.0, 1.0, n)
            T = np.arange(-116, 117) * 0.001
        y = s.batch(p + T[:, None] * v)
        if not np.isfinite(y).all():
            return
        z = np.diff(y, 5) / 6
        baseline = max(1.0e-11 * np.ptp(y), np.median(abs(z)))
        score = abs(z) / (1.0 + abs(T[2:-3]) / 0.023)
        peaks = (
            np.flatnonzero((score[1:-1] > score[:-2]) & (score[1:-1] > score[2:])) + 1
        )
        for k in peaks[np.argsort(-score[peaks])[:7]]:
            if abs(z[k]) < 5.5 * baseline:
                continue
            center = 0.5 * (T[k + 2] + T[k + 3])
            ok = True
            radii = [0.00085, 0.00022] if wide else [0.00024]
            for h in radii + [0.000045, 0.000009, 0.0000016]:
                t = center + h * np.arange(-7, 8)
                yy = s.batch(p + t[:, None] * v)
                diff = np.diff(yy, 5) / 6
                kk = abs(diff).argmax()
                if abs(diff[kk]) < 0.28 * abs(z[k]):
                    ok = False
                    break
                center = (t[kk + 2] + t[kk + 3]) / 2
            if not ok:
                continue
            interval = t[kk + 2 : kk + 4].copy()
            values = yy[kk + 2 : kk + 4].copy()
            for j in range(33):
                m = 0.5 * sum(interval)
                val = s.test(p + m * v)
                side = int(abs(val - values[0]) > abs(val - values[1]))
                interval[side] = m
                values[side] = val
                if j in [4, 11, 22, 31] and abs(values[0] - values[1]) < 0.22 * abs(
                    z[k]
                ):
                    ok = False
                    break
            if ok:
                return p + m * v, v, values


def find_sheet(s, seed=526):
    scan = getattr(s, "weak_sheet", False)
    initial = 1 if scan else 3
    wide = scan and s.n <= 18
    for ii in range(initial + (10 if scan else (6 if s.n >= 65 else 0)) + int(wide)):
        if ii < initial:
            b = stronger(s, seed + ii * 811)
        elif wide and ii == initial:
            b = stronger(s, seed, 0.003, 1, True)
        else:
            # Weak discontinuities can be hidden by the slope of the
            # background near the central anchor.
            k = ii - initial - int(wide)
            b = stronger(s, seed + k * 811, 0.15 if k < 4 else 0.28, 1)
        if not b:
            continue
        if s.n >= 65:
            p, v, y = b
            m = abs(y[1] - y[0])
            flag = False
            for span, delta in [(2.0, 5.0e-7), (19.0, 2.0e-8)]:
                X = p + delta * s.eye[::6]
                h = delta * span * v
                diff = abs(s.batch(X + h) - s.batch(X - h))
                if np.max(diff) <= 2.5 * m:
                    flag = True
                    break
            if not flag:
                continue
        g = s.attempt(s.remaining, align, *b, weak=True)
        if g is not None:
            return Sheet(s, *g)


def transverse(gate, count=10, step=0.009, m=3, rho=0.112):
    n = gate.n
    rng = np.random.default_rng(3865)
    A = np.linalg.qr(rng.normal(size=(n, n)))[0]
    W = A[:m]
    B = A[m:]
    points = np.zeros((count, n))
    for i in range(1, count):
        z = rng.normal(size=m) @ W
        dist = min(0.4 / np.max(abs(z @ gate.D)), rho * np.sqrt(n) / np.linalg.norm(z))
        points[i] = z * dist * rng.uniform(0.4, 1.15)
    # An extended fit shares the first gradient sites with the pilot.
    X = points[:, None, :] + np.concatenate([B, -B])[None, :, :] * step
    previous = getattr(gate, "slope_cache", None)
    if (
        previous is not None
        and len(previous[0]) < count
        and np.array_equal(X[: len(previous[0])], previous[0])
    ):
        m = len(previous[0])
        tail = gate.log(X[m:].reshape(-1, n), check=False).reshape(count - m, 2, -1)
        Y = np.concatenate([previous[1], tail])
    else:
        Y = gate.log(X.reshape(-1, n), check=False).reshape(count, 2, -1)
    gate.slope_cache = X, Y
    G = (Y[:, 0] - Y[:, 1]) / (2 * step)
    _u, a, v = np.linalg.svd(G, full_matrices=False)
    v = v @ B
    return W, points, G @ B, a, v


def field(s, g, step=0.009, count=10, rho=0.112, num=450, k=3):
    g.precise = True
    W, T, G, a, v = transverse(g, count, step, rho=rho)
    k = max(3, int(np.sum(a > 0.001 * a[0])))
    if k > 6:
        raise UnreliableModel
    V = np.vstack([v[:k], W])
    rng = np.random.default_rng(477)
    X = sample(g, V, num, rng)
    Z = V[rng.integers(0, k, size=num)]
    m = np.arange(0, num, 2)
    Z = Z[m] * rng.choice([-1.0, 1.0], len(m))[:, None]
    Z += rng.normal(size=(len(m), len(V))) @ V * rng.uniform(0.015, 0.24, (len(m), 1))
    scale = (0.483 - np.max(abs(g.c - 0.5))) / np.max(abs(Z @ g.D), axis=1)
    X[m] = Z * (scale * rng.uniform(0.45, 0.98, len(m)))[:, None]
    y = g.log(X, check=False)
    probe = g.log(T, check=False)
    X = np.vstack([T, X])
    y = np.r_[probe, y]
    m = num // 5
    return SimpleNamespace(
        W=W,
        T=T,
        G=G,
        a=a,
        rank=k,
        v=v,
        D=V,
        X=X[:-m],
        y=y[:-m],
        XT=X[-m:],
        test=y[-m:],
        center=g.c,
        normal=g.u,
        directions=g.D,
        d=s.n,
        sv=a,
    )


def excess(s, x, y, h, t, parts, fit=(0, 0.5, 1, 2)):
    t = np.array(t, float)
    n = s.n
    Y = s.batch((x + h * np.r_[t, -t][:, None, None] * s.eye).reshape(-1, n)).reshape(
        2, len(t), n
    )
    dif = (Y[0] - Y[1]) * 0.5
    even = (Y[0] + Y[1]) * 0.5
    G = t[:, None] ** np.array(fit)
    even0 = even - even[0] if 0 in fit else even - y
    C = np.linalg.lstsq(G, even0, rcond=None)[0]
    a = np.median(C[fit.index(1)]) / h
    M = t[:, None] ** np.array(parts)
    odd = np.linalg.lstsq(M, dif, rcond=None)[0]
    step = odd[parts.index(0)] / a
    mag = np.linalg.norm(step)
    if a <= 0 or mag > h:
        return x, y, mag
    nx = x - step
    v = s.test(nx)
    return nx, v, mag


def phys_step(s, z, h, t, parts, fit=(0, 0.5, 1.0, 2.0)):
    t = np.asarray(t, float)
    points = np.repeat(z[None, None, :], len(t) * 2, axis=0)
    points = np.repeat(points, s.n, axis=1)
    points[:, np.arange(s.n), s.active] += h * np.r_[t, -t][:, None] * s.width
    Y = s.physical_batch(points.reshape(-1, len(z))).reshape(2, len(t), s.n)
    odd = (Y[0] - Y[1]) * 0.5
    even = (Y[0] + Y[1]) * 0.5
    G = t[:, None] ** np.array(fit)
    C = np.linalg.lstsq(G, even - even[0], rcond=None)[0]
    a = np.median(C[fit.index(1)]) / h
    M = t[:, None] ** np.array(parts)
    weights = np.linalg.pinv(M)[parts.index(0)]
    step = (weights @ odd) / a
    p = z.copy()
    p[s.active] -= step * s.width
    y = s.physical_batch(p[None, :])[0]
    return p, y, step, a


def strong(s, x, y):
    for h in [1.0e-4, 7.0e-5, 9.0e-6, 9.0e-7]:
        x, y, m = excess(s, x, y, h, [1, 2, 4], [0.0, 1.0, 2.0], (0, 1, 2))
        if m > h:
            # Increase the chords for a more distant tentative center.
            for scale in [7.0e-4, 0.0025, 0.0007, 0.00021, 0.00008]:
                x, y, m = excess(s, x, y, scale, [1, 2, 4], [0.0, 1.0, 2.0], (0, 1, 2))
                if m < scale * 0.12:
                    break
        if m < 3.0e-8:
            break
    z = s._decode(x)
    t = [1, 2, 4, 8, 16]
    parts = [0.0, -0.5, 1.0, 1.5, 2.0]
    for h in [3.0e-7, 7.0e-8, 1.6e-8, 5.0e-9, 3.0e-9]:
        z, y, _step, _a = phys_step(s, z, h, t, parts)
    for h in [3.0e-8, 1.0e-8, 3.0e-9, 1.7e-8]:
        if s.remaining < 12 * s.n + 2:
            break
        z, y, _step, _a = phys_step(
            s, z, h, [1, 2, 4, 8, 16, 32], [0.0, -0.5, 1.0, 1.5, 2.0, 3.0]
        )
    # Recheck the nearest representable points around the physical incumbent.
    for level in (1, 2, 4, 8, 16, 32):
        if s.remaining < 2 * s.n:
            break
        pts = np.tile(s.point, (2 * s.n, 1))
        i = np.arange(s.n)
        shift = level * np.spacing(s.point[s.active])
        pts[i, s.active] += shift
        pts[i + s.n, s.active] -= shift
        s.physical_batch(pts)
    if s.remaining > 18:
        rng = np.random.default_rng(673)
        for magnitude in (2.0e-16, 6.0e-16, 2.0e-15, 4.0e-15):
            n = min(100, s.remaining)
            pts = np.tile(s.point, (n, 1))
            jitter = rng.normal(size=(n, s.n))
            pts[:, s.active] += magnitude * s.width * jitter / np.sqrt(s.n)
            s.physical_batch(pts)
    return z, y


def rays(s, y, rng, h, size):
    n = s.n
    t = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    t = np.asarray(t)
    V = np.vstack([np.linalg.qr(rng.normal(size=(n, n)))[0] for i in range(size)])
    step = h * s.width * V
    P = np.tile(y, (2 * len(t), len(V), 1))
    P[:, :, s.active] += np.r_[t, -t][:, None, None] * step
    vals = s.physical_batch(P.reshape(-1, len(y))).reshape(2, len(t), len(V))
    g = (vals[0] - vals[1]) / 2
    E = (vals[0] + vals[1]) / 2
    J = E - E[0]
    B = t[:, None] ** np.array([0, 0.5, 1, 2, 2.5])[None, :]
    A = np.linalg.lstsq(B, J, rcond=None)[0]
    w = np.maximum(abs(A[1]), 1.0e-20)
    a = np.median(A[2])
    fit = [0, -0.5, 1, 1.5, 2]
    coef = np.linalg.lstsq(t[:, None] ** np.array(fit), g, rcond=None)[0]
    dist = coef[0] * h / a
    return V, dist, w, a


def balance(V, d, w, cut=0.35, order=1):
    wi = w / np.median(w)
    wi = np.clip(wi, 1.0e-8, 2.0) ** order
    wi[wi < cut] = 1.0e-6
    return np.linalg.lstsq(V * wi[:, None], d * wi, rcond=None)[0]


def seek(s, p, d, rng, h0=2.0e-11, trials=240):
    t = d * s.width
    best = s.physical_batch(p[None])[0]
    base = p.copy()
    h = h0
    for j in range(12):
        P = np.tile(p, (4, 1))
        P[:, s.active] += np.array([-1, 1, -4, 4])[:, None] * t * h
        y = s.physical_batch(P)
        a, b = y[:2] - y[0] - y[1] + 0.5 * (y[2] + y[3])
        if min(a, b) <= 0:
            break
        step = h * (a * a - b * b) / (a * a + b * b)
        z = p.copy()
        z[s.active] += step * t
        val = s.physical_batch(z[None])[0]
        if val < best:
            base = z.copy()
            best = val
        p = z
        h *= 0.13 if abs(step) < 0.75 * h else 0.82
    if trials:
        pts = np.tile(base, (trials, 1))
        pts[:, s.active] += (
            rng.normal(size=(trials, s.n))
            * s.width
            * np.geomspace(5.0e-18, 5.0e-15, trials)[:, None]
            / np.sqrt(s.n)
        )
        s.physical_batch(pts)
    return base


def hunt(s, seed=709):
    """Reconcile radial displacements across independent orthogonal probes.

    Estimate the linear radial part from odd differences after removing
    the leading fractional power. Downweight directions for which the
    even fractional response is too weak to determine its correction.
    """
    size = 2
    sequences = [3.0e-7, 2.0e-8, 3.0e-9]
    rng = np.random.default_rng(seed)
    y = s.point.copy()
    for h in sequences:
        if s.remaining < 12 * size * s.n + 305:
            break
        V, d, w, a = rays(s, y, rng, h, size)
        if not a > 0 or not np.all(np.isfinite(d)):
            continue
        step = balance(V, d, w, 0.3, 2)
        if np.linalg.norm(step) > 0.44 * h:
            continue
        z = y.copy()
        z[s.active] -= step * s.width
        y = seek(s, z, V[np.argmax(w)], rng, min(2.0e-11, 0.014 * h))
    return s.best


def steep(s):
    from ._lift import fine, improve, outside

    s.scanned_sheet = True
    g = find_sheet(s)
    if g is None:
        return
    from ._lift import candidates

    R = field(s, g, count=5, num=112)
    u, loss = choosefit(R)
    s.batch(candidates(R, u))
    if s.n >= 8 and np.count_nonzero(abs(g.u) > 1e-9) > 0.75 * s.n and loss < 8.0e-7:
        u, err = fine(R, u, s, 186 if s.n >= 65 and s.remaining < 85 * s.n else 228)
        P = outside(R, u, s, 2, h=1.0e-11)
        a = unpack(u, len(R.D))[1]
        vals = s.batch(P)
        i = int(a.argmax())
        j = int(i + len(a) * (vals[i + len(a)] < vals[i]))
        s.attempt(s.remaining, exact, P[j], vals[j])
        if (
            s.n <= 40
            and s.remaining >= 39 * s.n + 315
            and np.linalg.norm(s.x - P[j]) < 0.001
        ):
            s.attempt(s.remaining, hunt)
        if (
            s.n <= 40
            and s.remaining > 130 * s.n + 930
            and np.linalg.norm(s.x - P[j]) < 0.0008
        ):
            s.attempt(s.remaining, exact, s.x, s.best)
        return err < 1.0e-5
    if loss > 2.0e-7 and s.remaining > (77 if s.n >= 65 else 110) * s.n + 3900:
        T = (
            field(s, g, count=7, num=236)
            if s.n >= 65
            else field(s, g, count=9, num=353)
        )
        v, err = choosefit(T)
        if err < loss:
            R, u, loss = T, v, err
    if loss > 2.0e-7:
        u, loss = improve(R, u, s, 282)
    if loss > 0.002:
        return
    dense = s.n >= 65 and np.count_nonzero(abs(g.u) > 1.0e-9) > 0.75 * s.n
    u, err = fine(R, u, s, 200 if dense else 294)
    P = outside(R, u, s, 2, h=1.0e-11 if dense else 1.4e-10)
    a = unpack(u, len(R.D))[1]
    vals = s.batch(P)
    # Include the narrowest basin, even if another center looks better
    # before the final removal of a steep radial term.
    i = int(a.argmax())
    j = int(i + len(a) * (vals[i + len(a)] < vals[i]))
    if dense:
        s.attempt(s.remaining, exact, P[j], vals[j])
    else:
        s.attempt(min(149 * s.n + 580, s.remaining), strong, P[j], vals[j])
    if s.remaining > 50 * s.n and j != vals.argmin() and s.best >= np.min(vals):
        j = int(vals.argmin())
        s.attempt(min(149 * s.n + 580, s.remaining), strong, P[j], vals[j])
    if (
        s.n <= 40
        and s.remaining >= 39 * s.n + 315
        and np.linalg.norm(s.x - P[j]) < 0.001
    ):
        s.attempt(s.remaining, hunt)
    return err < 1.0e-5


def combine(s, z, c):
    T = np.linspace(-0.24, 1.24, 45)
    X = z + T[:, None] * (c - z)
    Y = s.physical_batch(X)
    lam = T[np.argmin(Y)]
    T = lam + np.linspace(-0.036, 0.036, 15)
    X = z + T[:, None] * (c - z)
    s.physical_batch(X)


def exact(s, x, y):
    """Extrapolate the odd component, then interpolate across the cusp.

    Use binary multiples of the physical width to reduce cancellation.
    Once the linear radial term is small, even a decrease in distance
    can be hidden by a fractional-power term. Search between estimates.
    """
    unit = 2.0 ** np.floor(np.log2(s.width[0])) / s.width[0]

    if s.n >= 65:
        x, y, m = excess(s, x, y, 1.0e-4, [1, 2, 4], [0.0, 1.0, 2.0], (0, 1, 2))
        if m > 3.0e-6:
            x, y, m = excess(s, x, y, 2.5e-5, [1, 2, 4], [0.0, 1.0, 2.0], (0, 1, 2))
    z = s._decode(x)
    rng = np.random.default_rng(386)
    seq = (
        [-17, -19, -21, -23, -24, -25, -23, -22, -24]
        if s.n >= 20
        else [-20, -22, -24, -25, -26, -27, -28, -25, -24]
    )
    if s.n >= 65:
        seq = [-18, -22, -24, -27, -25, -26, -23, -24, -25]
    if s.n < 65:
        seq += [-20, -22, -24, -25, -26, -27, -28, -25, -24]
    for i, k in enumerate(seq):
        if s.remaining < (17 if s.n >= 65 else 11) * s.n + 110:
            break
        h = unit * 2.0**k
        parts = [0.0, -0.5, 1.0, 1.5, 2.0]
        t = [1, 2, 4, 8, 16] if i < 2 else [1, 3, 8, 17, 45]
        z0 = z.copy()
        z, y, step, a = phys_step(s, z, h, t, parts)
        if i > 1:
            combine(s, z, z0)
            n = 40
            jitter = rng.normal(size=(n, s.n))
            v = np.tile(z, (n, 1))
            v[:, s.active] += (
                np.geomspace(0.2e-16, 2.0e-13, n)[:, None]
                * s.width
                * jitter
                / np.sqrt(s.n)
            )
            s.physical_batch(v)
        if np.linalg.norm(s.x - x) < 0.0008:
            z = s.point.copy()
    from ._modulation import match

    s.attempt(s.remaining, match)
    if s.n <= 18 and s.remaining > 4500:
        for l in [1, 2, 4, 8, 16, 32, 8, 4, 2, 1, 1]:
            X = np.tile(s.point, (2 * s.n, 1))
            offset = l * np.spacing(s.point[s.active])
            i = np.arange(s.n)
            X[i, s.active] += offset
            X[i + s.n, s.active] -= offset
            s.physical_batch(X)
        if s.remaining > 132 * s.n + 1950:
            s.attempt(s.remaining, strong, s.x, s.best)
