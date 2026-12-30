"""Recover a minimum near a pair of low troughs on a folded profile.

Search for a short interval between two deep troughs with a substantial
crest in between. Prefer the side whose outer flank is less oscillatory.
Measure missing probes only on a feasible part of the same line.
"""

import numpy as np
from .._local import bfgs
from .._search import UnreliableModel
from ._scatter import modes


def infer(s, u, t, y, weight=0.46, outward=True):
    ids = np.flatnonzero((y[1:-1] < y[2:]) & (y[1:-1] < y[:-2])) + 1
    ids = ids[np.argsort(y[ids])]
    if len(ids) < 2:
        return t[y.argmin()]
    idx = ids[:13]
    a, b, c = y[idx - 1], y[idx], y[idx + 1]
    h = t[1] - t[0]
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    Y = b + 0.25 * (c - a) * delta
    T = t[idx] + h * delta
    aa, bb = np.triu_indices(len(T), 1)
    gap = abs(T[aa] - T[bb])
    med = np.median(y)
    peak = np.min(Y)
    z = (Y - peak) / (med - peak)
    crest = np.interp(0.5 * (T[aa] + T[bb]), t, y)
    height = (crest - peak) / (med - peak)
    w = np.maximum(z[aa], z[bb]) + weight * gap / 0.12 + np.maximum(0.0, 0.8 - height)
    j = w.argmin()
    i, k = aa[j], bb[j]
    left, right = sorted([T[i], T[k]])
    mid = (left + right) / 2
    span = right - left
    offsets = np.linspace(3.3, 4.2, 9) * span
    v = np.interp(mid + offsets, t, y) - med
    a = np.interp(mid - offsets, t, y) - med
    if outward:
        for side, vals in [(1, v), (-1, a)]:
            positions = mid + side * offsets
            missing = abs(positions) > t[-1]
            if np.any(missing):
                good = missing & (abs(positions) * max(abs(u)) < 0.499)
                if np.any(good):
                    vals[good] = s.batch(0.5 + positions[good, None] * u) - med
                bad = missing & ~good
                if np.any(bad):
                    partial = (
                        np.mean(abs(vals[~bad]))
                        if np.any(~bad)
                        else 0.27 * (med - peak)
                    )
                    vals[bad] = partial
    # A truncated second well near an endpoint can make a much higher
    # interior minimum look like its twin. Prefer the deep well then.
    if abs(z[i] - z[k]) > 0.32 and abs(T[0]) > t[-1] - 6 * h:
        return T[0]
    x = left if np.linalg.norm(a) < np.linalg.norm(v) else right
    return x


def scan(s, D, size=77, scale=0.74, weight=0.46):
    Q = np.linalg.inv(D).T
    X = []
    for u, w in zip(D, Q):
        r = min(0.49 / max(abs(u)), scale * np.linalg.norm(w))
        t = np.linspace(-r, r, size)
        y = s.batch(0.5 + t[:, None] * u)
        # If the smallest sampled value is on the edge, extend
        # the same grid. A wider grid at fixed count would undersample
        # the interior and can merge neighboring minima.
        edge = min(y.argmin(), len(y) - 1 - y.argmin())
        if (s.n >= 35 and edge < 5) and (r + 8 * (t[1] - t[0])) * max(abs(u)) < 0.493:
            dt = (t[1] - t[0]) * np.arange(1, 9)
            extra = np.r_[t[0] - dt[::-1], t[-1] + dt]
            costs = s.batch(0.5 + extra[:, None] * u)
            t = np.r_[extra[:8], t, extra[8:]]
            y = np.r_[costs[:8], y, costs[8:]]
        x = infer(s, u, t, y, weight)
        X.append(x)
    s.test(0.5 + np.array(X) @ D)


def segmented(s, u, w, size, scale, weight=0.46, options=None, index=None, polish=0):
    # Recenter endpoint probes along the dual direction near a face of the box.
    cap = 0.5 * np.sum(abs(w))
    inside = 0.49 / max(abs(u))
    top = min(0.93 * cap, scale * np.linalg.norm(w))
    radius = min(top, inside)
    pieces = [(-radius, radius, 0.5)]
    for sign in [-1, 1]:
        L = radius
        while L + 1e-9 < top:
            c = (L + inside) / (cap + inside)
            R = min(top, 2 * cap * c - L)
            if R - L < 1.0e-8:
                raise UnreliableModel
            a, b = sorted([sign * L, sign * R])
            base = 0.5 + 0.5 * sign * c * np.sign(w) - sign * c * cap * u
            pieces.append((a, b, base))
            L = R
    pieces.sort(key=lambda p: p[0])
    h = 2 * top / (size - 1)
    T = np.linspace(-top, top, size)
    Y = np.zeros(size)
    shift = None
    adjustments = []
    for i, (l, r, x) in enumerate(pieces):
        ix = np.flatnonzero((T >= l) & (T <= r))
        t = T[ix]
        if i:
            t = np.r_[l, t]
        if i < len(pieces) - 1:
            t = np.r_[t, r]
        y = s.batch(x + np.outer(t, u))
        off = 0 if shift is None else shift - y[0]
        y += off
        adjustments.append(off)
        shift = y[-1]
        Y[ix] = y[int(i > 0) : int(i > 0) + len(ix)]
    if options is not None:
        options[index] = shortlist(T, Y)
    if polish:
        roots, h = shortlist(T, Y)
        if len(roots):
            # Compare the troughs in their original feasible intervals,
            # including those reachable only from a displaced baseline.
            upper = np.array([v for _, v, _ in pieces])
            base = np.stack([np.broadcast_to(x, (s.n,)) for _, _, x in pieces])
            corr = np.asarray(adjustments)

            def values(t):
                ids = np.minimum(len(base) - 1, np.searchsorted(upper, t))
                return s.batch(base[ids] + t[:, None] * u) + corr[ids]

            a = roots[:polish]
            y = values(a)
            for mag in [0.17, 0.031, 0.003]:
                r = h * mag
                p, m = values(a + r), values(a - r)
                den = p + m - 2 * y
                new = a - 0.5 * r * np.clip(
                    (p - m) / np.maximum(1.0e-14, den), -1.8, 1.8
                )
                yn = values(new)
                a = np.where(yn < y, new, a)
                y = np.minimum(yn, y)
                ids = np.argsort(y)[: min(3, len(a))]
                a, y = a[ids], y[ids]
            return a[np.argmin(y)]
    return infer(s, u, T, Y, weight, outward=False)


def blocked(s, D, size, scale):
    n = s.n
    V = np.linalg.inv(D).T
    X = [segmented(s, u, w, size, scale) for u, w in zip(D, V)]
    s.test(0.5 + np.array(X) @ D)
    return finish(s, D)


def repeated(s):
    n = s.n
    size = 79 if n >= 75 else 97
    if s.remaining < 1.5 * n * n + (size + 9) * n:
        return
    out = s.attempt(s.remaining, modes, h=2.3e-6, strict=0.003)
    if out is None:
        if s.remaining < 1.5 * n * n + (size + 9) * n:
            return
        out = modes(s, h=1.94e-6, seed=448, strict=0.003)
    D, _ = out
    scan(s, D, size=size, scale=0.74)
    finish(s, D)
    if n <= 64 and s.remaining > 70 * n:
        # A central chord can end before a low neighboring well. At
        # the fitted point the other coordinates provide a new offset.
        V = np.linalg.inv(D).T
        x = s.x.copy()
        cur = (x - 0.5) @ V.T
        for i, (u, w) in enumerate(zip(D, V)):
            if 0.49 / max(abs(u)) >= 0.74 * np.linalg.norm(w):
                continue
            v = segmented(s, u, w, size, 0.78, polish=6)
            if abs(v - cur[i]) > 0.003:
                s.test(s.x + (v - (s.x - 0.5) @ w) * u)
        if not np.all(s.x == x):
            finish(s, D)
    return True


def finish(s, D):
    n = s.n
    for step in [0.00012, 2.0e-5, 1.0e-6, 1.0e-7]:
        x = s.x
        c = s.best
        a, b = s.batch(x + step * np.vstack([D, -D])).reshape(2, n)
        q = a + b - 2 * c
        keep = q > max(1.0e-16, 1.0e-4 * max(abs(q)))
        if not keep.any():
            break
        dx = 0.5 * step * (a[keep] - b[keep]) / q[keep]
        s.test(x - np.clip(dx, -0.004, 0.004) @ D[keep])
    s.attempt(
        31 * n, bfgs, economical=True, working_set=True, diagonal=0.13, delta=2.0e-9
    )
    return True


def early(s, ids, size=89, scale=0.86, step=1.35e-6):
    """Give an independent folded block a turn before slower smooth models."""
    from ._sheet import bracket, promising

    n = len(ids)
    q = s.section(ids, s.x, s.remaining)
    origin = q.test(s.x[ids])
    if not promising(q):
        return
    a = q.attempt(660, bracket)
    if a is None:
        return
    b = q.attempt(660, bracket, 1337)
    if b is None:
        return
    mag = abs(a[2][1] - a[2][0])
    if not mag > 0 or abs(abs(b[2][1] - b[2][0]) - mag) > 1.0e-6 * mag:
        return
    D, _ = modes(q, h=step, strict=0.003)
    V = np.linalg.inv(D).T
    shift = (s.x[ids] - 0.5) @ V.T
    for i, (u, w) in enumerate(zip(D, V)):
        shift[i] = segmented(q, u, w, size, scale, polish=6 if n <= 7 else 0)
        if i % 3 == 2 or i + 1 == n:
            q.test(0.5 + shift @ D)
    z = 0.5 + shift @ D
    t = q.section(np.arange(n), z, q.remaining)
    t.test(z)
    finish(t, D)
    if t.best < origin and t.best <= q.best:
        s.folded = set(ids)
        return True


def shortlist(t, y):
    ids = np.flatnonzero((y[1:-1] < y[2:]) & (y[1:-1] < y[:-2])) + 1
    ids = ids[np.argsort(y[ids])[:9]]
    h = t[1] - t[0]
    a, b, c = y[ids - 1], y[ids], y[ids + 1]
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    return t[ids] + h * delta, h


def improve(s, D, options, loops=1):
    V = np.linalg.inv(D).T
    for _ in range(loops):
        for j, u in enumerate(D):
            x = s.x.copy()
            w = V[j]
            z = (x - 0.5) @ w
            T, h = options[j]
            a = T - z
            a = a[
                (abs(a) > 0.41 * h)
                & (np.max(abs(x + a[:, None] * u - 0.5), axis=1) < 0.499)
            ]
            if not len(a):
                continue
            c = s.batch(x + a[:, None] * u)
            good = c.argsort()[:4]
            a, c = a[good], c[good]
            for i, factor in enumerate([0.32, 0.074, 0.008, 0.0007]):
                h0 = h * factor
                p, m = s.batch(
                    x + (a + np.array([[h0], [-h0]])).reshape(-1, 1) * u
                ).reshape(2, -1)
                den = p + m - 2 * c
                pos = den > 0.0
                if not np.any(pos):
                    break
                b = a[pos] - 0.5 * h0 * np.clip((p[pos] - m[pos]) / den[pos], -1.7, 1.7)
                b = b[np.max(abs(x + b[:, None] * u - 0.5), axis=1) < 0.5]
                if not len(b):
                    break
                cost = s.batch(x + b[:, None] * u)
                k = cost.argsort()[: (3 if i < 1 else 2)]
                a, c = b[k], cost[k]
    finish(s, D)
