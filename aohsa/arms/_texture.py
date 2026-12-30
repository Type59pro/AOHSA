"""Resolve a rough periodic profile when its finest scale is locally smooth."""

import numpy as np

from .._local import curvature, polish, segment
from .._search import UnreliableModel
from .._structure import joint


def frame(q, h, tries=3):
    X = np.random.default_rng(2761).uniform(0.17, 0.83, (tries, q.n))
    M = np.stack(
        [(4 * curvature(q, x, h)[0] - curvature(q, x, 2 * h)[0]) / 3 for x in X]
    )
    return joint(M, tolerance=0.2)


def close(s, x, d, t, sz, Y, cycles=5):
    lo, hi = segment(x, d)
    edge = 0
    for i in range(cycles):
        # Dense intervals in a nested grid, keeping the measured center.
        scale = sz / 3.0
        slots = [-2, -1, 1, 2]
        if not i or edge == -3:
            slots.insert(0, -3)
        if not i or edge == 3:
            slots.append(3)
        a = t + np.array(slots) * scale
        a = a[(a > lo) & (a < hi)]
        if not len(a):
            break
        v = s.batch(x + a[:, None] * d)
        j = v.argmin()
        edge = 0
        if v[j] < Y:
            edge = round((a[j] - t) / scale)
            t = a[j]
            Y = v[j]
        sz = scale
    return t, Y


def project(q, v, r=0.86, n=46, cycles=3):
    x = np.full(q.n, 0.5)
    r = min(r, 0.4995 / np.max(abs(v)))
    u = np.linspace(-r, r, n + 1)
    y = q.batch(x + np.outer(u, v))
    delta = 2 * r / n
    i, j = np.argmin(y), np.argmax(y)
    a, f = close(q, x, v, u[i], delta, y[i], cycles)
    # Find a crest as well to estimate the interval between equivalent troughs.
    b, g = u[j], y[j]
    s = delta
    for _ in range(cycles):
        s /= 3
        # Neighbors at the previous spacing were already measured.
        t = b + np.array([-2, -1, 1, 2]) * s
        t = t[abs(t) <= r]
        w = q.batch(x + np.outer(t, v))
        if w.max() > g:
            b = t[w.argmax()]
            g = w.max()
    # Complementarity of values at half-period shifts.
    df = abs(b - a)
    opt = np.inf
    period = 0
    for l in [1, 3, 5, 7]:
        h = df / l
        if h < 0.115:
            break
        if 2 * r - h < 5 * delta:
            continue
        T = np.linspace(-r, r - h, 50)
        P = np.abs(np.interp(T, u, y) + np.interp(T + h, u, y) - f - g)
        loss = np.mean(P) / (g - f)
        if loss < 0.073:
            opt = loss
            period = 2 * h
            continue
        if opt < 0.073:
            continue
        if loss < opt:
            opt = loss
            period = h * 2
    if not period or not g > f:
        raise UnreliableModel
    return a, period, f, g, opt


def lattice(D, T, L):
    T = T - L * np.rint(T / L)
    x = T @ D

    def score(z):
        return np.max(np.abs(z), axis=1)

    best = max(abs(x))
    if best < 0.444:
        return x
    R = D * L[:, None]
    # Build feasible alternatives along increasing local shell lengths.
    signs = np.sign(T)
    signs[signs == 0] = 1.0
    I = np.argsort(-abs(T / L))
    vals = x[None, :]
    for j in I:
        A = vals - signs[j] * R[j]
        B = vals + signs[j] * R[j]
        vals = np.vstack([vals, A, B])
        m = score(vals)
        if min(m) < 0.435:
            return vals[m.argmin()]
        if len(m) > 1024:
            ix = np.argpartition(m, 1024)[:1024]
            vals = vals[ix]
    m = score(vals)
    return vals[m.argmin()]


def solve(q, h, fine=False):
    D = frame(q, h)
    P = np.array([project(q, d) for d in D])
    if not np.isfinite(P).all() or np.median(P[:, 4]) > 0.1:
        raise UnreliableModel
    amp = P[:, 3] - P[:, 2]
    mid = np.median(amp)
    for j, d in enumerate(D):
        if P[j, 4] > 0.062 or amp[j] < 0.945 * mid:
            retry = q.attempt(q.remaining, project, d, 0.62, 67, 4)
            if retry is not None and (
                retry[4] < P[j, 4] or retry[3] - retry[2] > amp[j] * 1.03
            ):
                P[j] = retry
    # A trough and a crest may be several half-periods apart. Verify
    # suspicious long lags against both extrema before using the lattice.
    for j in np.flatnonzero(P[:, 1] > 2.35 * np.median(P[:, 1])):
        center, period, lo, hi, _ = P[j]
        cap = 0.4999 / np.max(abs(D[j]))
        for divisor in (7, 5, 3):
            t = period / divisor
            if t < 0.45 * np.median(P[:, 1]):
                continue
            u = center + np.array([-0.5, 0.5, -1.0, 1.0]) * t
            ok = abs(u) < cap
            if not (np.any(ok[:2]) and np.any(ok[2:])):
                continue
            pts = q.batch(0.5 + u[ok, None] * D[j])
            predicted = np.array([hi, hi, lo, lo])[ok]
            if np.max(abs(pts - predicted)) < 0.16 * (hi - lo):
                P[j, 1] = t
                break
    shift = lattice(D, P[:, 0], P[:, 1])
    q.test(0.5 + shift)
    steps = (
        [0.014, 8.5e-5, 7.8e-7, 1.21e-08] if fine else [0.014, 6.0e-5, 3.0e-7, 1.5e-9]
    )
    for step in steps:
        for d in D:
            close(
                q, q.x, d, 0.0, step, q.best, cycles=6 if fine and step < 1.0e-7 else 5
            )
    q.attempt(34 * q.n, polish, high=4.0e-11, low=4.0e-14, cycles=3, directions=D)
    return D


def revisit(q, D):
    if q.remaining > 96 * q.n:
        # A short geometric sweep can escape a coarser periodic basin.
        radii = np.geomspace(1.6e-9, 0.0005, 71)
        offsets = np.r_[-radii, radii]
        for _ in range(2):
            best = q.best
            cost = q.batch((q.x + offsets[:, None, None] * D).reshape(-1, q.n))
            if q.best >= best:
                break
            i, j = divmod(np.argmin(cost), q.n)
            step = abs(offsets[i]) * 0.24
            while step > 1.0e-12:
                close(q, q.x, D[j], 0.0, step, q.best, cycles=5)
                step /= 180
            q.attempt(
                34 * q.n, polish, high=4.0e-11, low=4.0e-14, cycles=3, directions=D
            )


def scaling(q):
    # Estimate the power-law decay of second differences and check for
    # a much faster decay at the smallest measurable scales.
    rng = np.random.default_rng(821)
    x = rng.uniform(0.15, 0.85, q.n)
    v = rng.normal(size=q.n)
    v /= np.linalg.norm(v)
    powers = np.arange(13, 41)
    points = x + np.power(2.0, -powers)[:, None] * v
    dif = q.batch(points) - q.test(x)
    second = abs(dif[:-1] - 2 * dif[1:])
    if not np.isfinite(second).all() or not max(second) > 0:
        return
    a = np.log2(np.maximum(second, 1.0e-25))
    c = np.polyfit(powers[:18], a[:18], 1)
    r = a - np.polyval(c, powers[:-1])
    if not -0.95 < c[0] < -0.26 or np.mean(r[-4:]) > -2.5:
        return
    # Adapt the curvature step to measured fourth differences. The
    # initial spacing resolves both coordinates and the small-scale ripple.
    rng = np.random.default_rng(905)
    h = 0.8 * np.finfo(float).eps ** (2 / 3)
    m = 14
    U = rng.choice([-1.0, 1.0], (m, q.n))
    x = rng.uniform(0.18, 0.82, (m, q.n))
    y0 = q.batch(x)
    G = q.batch(np.vstack([x + t * h * U for t in [-2, -1, 1, 2]])).reshape(4, m) - y0
    a = G[2] + G[1]
    b = G[0] + G[3]
    ratio = np.linalg.norm(b - 4 * a) / np.linalg.norm(a)
    if not 0.07 < ratio < 8.0:
        return
    return h * np.sqrt(0.32 / np.clip(ratio, 0.85, 3.2))


def measure(s, groups, h=None):
    if h is None:
        h = scaling(s)
    if not h:
        return
    frames = []
    for ids in groups:
        q = s.section(ids, s.x, s.remaining)
        D = q.attempt(q.remaining, solve, h, s.n >= 24)
        if D is None:
            return
        frames.append(D)
    if s.remaining > 168 * s.n:
        for ids, D in zip(groups, frames):
            q = s.section(ids, s.x, s.remaining)
            q.test(s.x[ids])
            q.attempt(q.remaining, revisit, D)
    return True


def explore(s, tasks):
    groups = sorted([t.indices for t in tasks], key=len)
    if not 2 <= len(groups) or len(groups[0]) < 2 or len(groups[-1]) > 24:
        return
    strength = np.asarray([t.contrast for t in tasks])
    if min(strength) < 0.01 * max(strength) or max(strength) <= 0:
        return
    if s.remaining < 185 * s.n:
        return
    if not getattr(s, "oscillatory", False) and getattr(
        s, "initial_bend", 0.0
    ) < 4.0e-5 * np.linalg.norm(strength):
        return
    before = s.ne
    with s.stage("texture"), s.numerics():
        ok = s.attempt(
            min(0.985 * s.remaining, (580 if s.n < 55 else 360) * s.n + 350),
            measure,
            groups,
        )
    s.texture_calls = s.ne - before
    s.texture_fit = bool(ok)
    if ok:
        s.population.admit(s)
    return ok


def early(s, wave):
    """Check for a persistent small-scale response before the long opening."""
    from .._structure import partition

    d = np.cos(1.719 * np.arange(s.n) + 0.73)
    y = s.batch(0.5 + np.array([-1.0e-8, 1.0e-8])[:, None] * d)
    if max(abs(y - wave[4])) < 5.0e-7 * np.ptp(wave):
        return
    h = scaling(s)
    if not h:
        return
    groups = s.attempt(0.06 * s.remaining, partition)
    if not groups or len(groups) < 2:
        return
    G = sorted(groups, key=len)
    if len(G[0]) < 2 or len(G[-1]) > 20:
        return
    return measure(s, G, h)
