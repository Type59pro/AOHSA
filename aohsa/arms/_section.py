"""Find the flat section of a quartic dominated by one linear projection."""

import numpy as np
from .._search import UnreliableModel


def cross(s, quick=False):
    """Compute a cubic contrast on parallel chords, then fit in the flat section."""
    n = s.n
    # A cubic contrast annihilates the hidden quadratic background.
    base = np.full(n, 0.5)
    v = np.random.default_rng(361).choice([-0.29, 0.29], (3, n))
    t = np.array([-1.0, -0.5, 0.5, 1.0])

    def values(x, v):
        return s.batch(
            (x[:, None, :] + t[None, :, None] * v[:, None, :]).reshape(-1, n)
        ).reshape(-1, 4)

    def cubic(z):
        return ((z[:, 3] - z[:, 0]) - 2 * (z[:, 2] - z[:, 1])) / 1.5

    z = values(base[None, :], v) - s.test(base)
    if not np.isfinite(z).all():
        return
    quart = ((z[:, 0] + z[:, 3]) - 4 * (z[:, 1] + z[:, 2])) / 1.5
    k = quart.argmax()
    if quart[k] <= 1.0e-8 * abs(z).max():
        return
    if quick:
        other = (k + 1) % len(v)
        r = values(base[None, :], (0.5 * (v[k] + v[other]))[None, :])[0]
        r -= s.test(base)
        mixed = ((r[0] + r[3]) - 4 * (r[1] + r[2])) / 1.5 / quart[k]
        amp = max(0.0, quart[other] / quart[k]) ** 0.25
        if (
            min(abs(mixed - ((1 + amp) / 2) ** 4), abs(mixed - ((1 - amp) / 2) ** 4))
            > 1.0e-6
        ):
            return
    u = v[k][None, :]
    a = cubic(z)[k]
    c = a / (4 * quart[k])
    g = (cubic(values(base + 0.19 * s.eye, u)) - a) / (0.19 * 4 * quart[k])
    if np.max(abs((v @ g) ** 4 - quart / quart[k])) > 1.0e-6:
        return
    norm = np.linalg.norm(g)
    if not norm > 0:
        return
    # Keep the largest symmetric feasible cube about the projected site.
    x = base - c * np.sign(g) / np.sum(abs(g))
    h = min(0.16, 0.4 * np.min(np.minimum(x, 1 - x)))
    if h < 1.0e-6:
        return
    # Construct a Householder basis for the tangent subspace.
    g /= norm
    g[0] += np.copysign(1.0, g[0])
    H = s.eye - (2 / (g @ g)) * np.outer(g, g)
    P = h * H[1:]
    y = s.test(x)
    q = s.batch(x + P) - y
    r = s.batch(x - P) - y
    if not (np.isfinite(q).all() and np.isfinite(r).all()):
        return
    m = np.diag(q + r)
    b = (q - r) * 0.5
    if np.min(q + r) <= 0:
        return

    if quick and np.ptp(q + r) < 1.0e-6 * max(q + r):
        trial = x - (b / (q + r)) @ P
        target = y - 0.5 * b @ (b / (q + r))
        v = s.test(trial)
        if abs(v - target) < 1.0e-9 * max(q + r):
            return True
    if len(q) >= 40:
        # Known diagonal probes allow H v using one evaluation per row.
        # Keep directions far enough apart to resolve mixed terms.
        target = np.zeros_like(q)
        residual = -b.copy()
        diagonal = np.ones_like(q)
        pre = residual / diagonal
        d = pre.copy()
        scalar = residual @ pre
        initial = scalar
        for it in range(min(36, (n - 3) // 2)):
            scale = np.linalg.norm(d)
            if not scale > 0 or not scalar > 0:
                break
            step = d / scale
            # Use a displacement of length h inside the tangent plane.
            site = x + step @ P
            hs = scale * (s.batch(site + P) - s.test(site) - q)
            curvature = d @ hs
            if not curvature > 0:
                return
            alpha = scalar / curvature
            target += alpha * d
            residual -= alpha * hs
            pre = residual / diagonal
            updated = residual @ pre
            if it in (1, 5, 9) or updated < 1.0e-8 * initial:
                trial = x + target @ P
                value = s.test(trial)
            if updated <= 1.0e-18 * initial:
                gap = target @ b
                if (
                    trial.min() >= 0
                    and trial.max() <= 1
                    and abs(value - y - 0.5 * gap)
                    < 1.0e-7 * max(abs(gap), abs(diagonal).max())
                ):
                    return True
                break
            d = pre + (updated / scalar) * d
            scalar = updated
    i, j = np.triu_indices(n - 1, 1)
    pair = s.batch(x + P[i] + P[j]) - y
    if not np.isfinite(pair).all():
        return
    m[i, j] = m[j, i] = pair - q[i] - q[j]
    np.linalg.cholesky(m)
    l = np.linalg.solve(m, -b)
    star = x + l @ P
    if min(star) < 0 or max(star) > 1:
        return
    mid = s.test(0.5 * (x + star))
    gap = b @ l
    if abs(mid - y - 0.375 * gap) > 1.0e-6 * max(abs(gap), abs(m).max()):
        return
    res = s.test(star)
    if abs(res - y - 0.5 * gap) > 1.0e-6 * max(abs(gap), abs(m).max()):
        return
    return True


def dominant(s, a):
    """Find the law of a dominant fourth power on an existing pivot.

    For paired arguments t ± h/2 the midpoint and the difference obey
    m=t⁴+1.5 h²t²+h⁴/16+offset and d=4h t³+h³t. Estimate h by removing
    the offset and solving this one-dimensional regression. Only a tiny
    residual justifies further probes on the underlying objective.
    """
    if len(a) < 10:
        return
    pairs = np.asarray(a)
    if not np.isfinite(pairs).all():
        return
    u, v = pairs.T
    y = (u + v) * 0.5
    y -= y.min()
    scale = max(y)
    if scale <= 0:
        return
    y /= scale
    diff = abs(u - v) / scale
    power = diff ** (4.0 / 3)
    power -= power.mean()
    y -= y.mean()
    mag = power @ power
    if mag <= 0:
        return
    slope = power @ y / mag
    if slope <= 0 or np.linalg.norm(slope * power - y) > 0.3 * np.linalg.norm(y):
        return
    h = 0.25 / slope**0.75
    for it in range(6):
        q = np.cbrt(diff / (4 * h))
        for _ in range(7):
            q -= (4 * h * q**3 + h**3 * q - diff) / (12 * h * q * q + h**3)
        predicted = q**4 + 1.5 * h * h * q * q + 0.0625 * h**4
        r = predicted - predicted.mean() - y
        jac = (
            3 * h * q * q
            + h**3 / 4
            - (4 * q**3 + 3 * h * h * q) ** 2 / (12 * h * q * q + h**3)
        )
        jac -= jac.mean()
        err = max(abs(r))
        if err < 1.0e-7:
            return True
        h -= jac @ r / (jac @ jac)
        if h <= 0:
            return
    return err < 1.0e-4


def projected_normal(s, d, y, trial=5, h=0.14):
    """Use second differences of paired offsets to isolate a quartic normal.

    A quadratic background cancels in the difference of differences.
    Choose an endpoint with a long baseline, and step back into the box.
    """
    n = s.n
    # The leading coefficient of the projected cubic locates a normal.
    # A displaced three-point contrast also isolates it when the line
    # is not centered on the minimum.
    X = np.full(n, 0.5)
    L = np.random.default_rng(744).choice([-1.0, 1.0], (trial, n)) * 0.338
    L[0] = 0.43 * d
    t = np.array([-1.0, -0.5, 0.5, 1.0])
    z = (
        np.vstack(
            [
                y[[0, 2, 6, 8]],
                s.batch((X + t[:, None] * L[1:, None]).reshape(-1, n)).reshape(-1, 4),
            ]
        )
        - y[4]
    )
    q = (z[:, 0] + z[:, 3] - 4 * (z[:, 1] + z[:, 2])) / 1.5
    j = np.argmax(q)
    if q[j] < np.ptp(y) * 1.0e-10:
        raise UnreliableModel
    u = L[j]
    r = q[j] ** 0.25
    b = (z[j, 3] - z[j, 0] - 2 * (z[j, 2] - z[j, 1])) / (6 * r**3)
    if not np.isfinite(r) or r <= 0:
        raise UnreliableModel
    sg = 1.0 if b >= 0 else -1.0
    far = sg * r
    a = np.array([0.0, 0.5, 1.0]) * sg
    hh = np.where(sg * u > 0, -h, h)
    v = (
        s.batch(
            (X + hh[:, None, None] * s.eye[:, None] + a[:, None] * u).reshape(-1, n)
        ).reshape(n, 3)
        - y[4]
    )
    g = np.r_[0.0, z[j, [2, 3] if sg > 0 else [1, 0]]]
    C = np.diff(v - g, 2, axis=1).ravel() / (3 * r * r)
    b0 = b + 0.5 * far
    k1 = b0 * b0 + C
    if np.min(k1) <= 0:
        raise UnreliableModel
    w = (sg * np.sqrt(k1) - b0) / hh
    mismatch = max(abs((L @ w) ** 4 - q)) / q[j]
    if mismatch > 1.0e-7:
        raise UnreliableModel
    return w, b


def projected_groups(s, d, values, mag=2.0, tau=8e-05, ln=11):
    """Fit small interaction groups after projecting away a quartic ridge."""
    w, b = projected_normal(s, d, values)
    if not np.isfinite(w).all() or sum(abs(w)) == 0:
        raise UnreliableModel
    n = s.n
    x = 0.5 - (b / sum(abs(w))) * np.sign(w)
    if max(abs(x - 0.5)) > 0.33:
        raise UnreliableModel
    y = s.test(x)
    h = np.minimum(0.078, mag / np.maximum(abs(w), 1.0e-12))
    Z = h[:, None] * s.eye
    u = w * h
    a, c = s.batch(x + np.vstack([Z, -Z])).reshape(2, n) - y
    # For opposing displacements the cubic and quartic contributions
    # cancel in the gradient and the off-diagonal signal stays small.
    r1 = (a - c) * 0.5 / h
    diag = ((a + c) * 0.5 - u**4) / h**2

    def pair(i, j):
        q = Z[i] - Z[j]
        f = s.batch(x + q) - y - a[i] - c[j]
        return -0.5 * (f - (u[i] - u[j]) ** 4 + u[i] ** 4 + u[j] ** 4) / (h[i] * h[j])

    i, j = np.triu_indices(n, 1)
    mask = (abs(u[i]) > 0.06 * mag) & (abs(u[j]) > 0.06 * mag)
    if np.count_nonzero(mask) < ln:
        raise UnreliableModel
    hits = np.random.default_rng(517).choice(np.flatnonzero(mask), ln, replace=False)
    I, J = i[hits], j[hits]
    y1 = pair(I, J)
    lam = np.median(y1 / (w[I] * w[J]))
    base = diag - lam * w * w
    level = np.median(abs(base))
    if not (level > 0 and min(base) > 0.008 * level):
        raise UnreliableModel
    peak = np.min(base)
    ij = np.flatnonzero(abs(base - peak) > tau * level)
    if len(ij) > 0.8 * n and n >= 17:
        raise UnreliableModel
    M = np.diag(base)

    while len(ij) > 1:
        pivot = ij[np.argmax(base[ij])]
        ids = ij[ij != pivot]
        vals = pair(pivot, ids) - lam * w[pivot] * w[ids]
        use = abs(vals) > tau * level
        g = ids[use]
        M[pivot, g] = M[g, pivot] = vals[use]
        if len(g) > 18:
            raise UnreliableModel
        if len(g) > 1:
            a1, b1 = np.triu_indices(len(g), 1)
            L, R = g[a1], g[b1]
            M[L, R] = M[R, L] = pair(L, R) - lam * w[L] * w[R]

        ij = ids[~use]
    if not np.isfinite(M).all():
        raise UnreliableModel
    np.linalg.cholesky(M)
    inv = np.linalg.solve(M, np.stack([w, r1], axis=1))
    q = -0.5 * inv[:, 1]
    q -= inv[:, 0] * ((q @ w) / (w @ inv[:, 0]))
    z = x + q
    if np.max(abs(z - 0.5)) > 0.5:
        raise UnreliableModel
    val = s.test(z)
    gap = r1 @ q
    if abs(val - y - 0.5 * gap) > 1.0e-6 * max(abs(gap), 1.0e-12):
        raise UnreliableModel
    if abs(s.test(x + 0.5 * q) - y - 0.375 * gap) > 1.0e-6 * max(abs(gap), 1.0e-12):
        raise UnreliableModel
    if s.remaining > 2 * n:
        a, c = s.batch(z + np.vstack([Z, -Z])).reshape(2, n)
        step = np.linalg.solve(M, (a - c) * 0.25 / h)
        step -= inv[:, 0] * ((step @ w) / (w @ inv[:, 0]))
        s.test(z - step)
    return True
