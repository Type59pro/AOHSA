"""Economical models of approximately isotropic components.

Verify a near-common curvature before estimating the background radius.
Use a second projected stencil only for unresolved eigenvalue clusters.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from .._search import UnreliableModel
from ._radial import focus


def envelope(s, D, d, l=0.011, count=4, repeat=6):
    """A common period cancels the oscillation in the slope measurement."""
    n = s.n
    # Use the most isolated eigenvalues to estimate the common period.
    sig = abs(d[:, None] - d[None, :])
    np.fill_diagonal(sig, np.inf)
    ids = np.argsort(-sig.min(1))[:count]
    T = np.arange(-3.0, 4.0)
    Z = 0.5 + (D[ids, None, :] * l * T[T != 0, None]).reshape(-1, n)
    y = s.test(np.full(n, 0.5))
    v = np.insert(s.batch(Z).reshape(len(ids), -1), 3, y, axis=1)
    r = np.diff(v, 3, axis=1)
    h = np.sum((r[:, 2:] + r[:, :-2]) * r[:, 1:-1], axis=1) / np.sum(
        2 * r[:, 1:-1] ** 2, axis=1
    )
    if not np.isfinite(h).all() or np.max(abs(h)) >= 0.99999 or np.ptp(h) > 2.0e-4:
        return
    ang = np.median(np.arccos(h))
    design = np.stack([np.ones(7), T, T * T, np.cos(T * ang), np.sin(T * ang)], axis=1)
    fit = np.linalg.lstsq(design, v.T, rcond=None)[0]
    freq = ang / l
    a = np.median(fit[2]) * 2 / l**2
    b = np.median(np.hypot(*fit[3:]))
    period = 2.0 * np.pi / freq
    k = a + b * freq * freq
    if a <= 0.0 or period > 0.38 or k <= 0:
        return
    plus, minus = s.batch(0.5 + period * np.vstack([D, -D])).reshape(2, n)
    if max(abs(plus + minus - 2 * y - a * period**2)) > 0.08 * a * period**2:
        return
    dx = (plus - minus) / (2 * period * a)
    z = 0.5 - dx @ D
    if max(abs(z - 0.5)) > 0.49 or not np.isfinite(z).all():
        return
    v = s.test(z)
    for j in range(repeat):
        delta = 4.0e-6 * 0.5**j
        g = (s.batch(z + delta * s.eye) - v) / delta - 0.5 * k * delta
        z = z - g / k
        v = s.test(z)
        if max(abs(g / k)) < 3.0e-8:
            return 4


def single(s, step=8e-07, gap=0.045, seed=147, fast=False):
    from ._scatter import stencil
    from ._components import turn

    n = s.n
    P = 0.5 + np.random.default_rng(seed).uniform(-0.16, 0.16, (2, n))
    H = stencil(s, P[0], step)
    d, R = np.linalg.eigh(H)
    D = R.T
    p = P[1]
    u = step * D
    i, j = np.where(np.triu(abs(d[:, None] - d) < gap * max(abs(d)), 1))
    y = s.test(p)
    v = s.batch(p + u) - y
    w = s.batch(p + 2 * u) - y - 2 * v
    a = s.batch(p + u[i] + u[j]) - y - v[i] - v[j]
    B = np.diag(w)
    B[i, j] = B[j, i] = a
    A = np.diag(d)
    # Joint rotations reduce the cross response on both probes.
    for k in range(4):
        r = B.diagonal()[i] - B.diagonal()[j]
        h = (A.diagonal()[i] - A.diagonal()[j]) * step * step
        ratio = (B[i, j] * r + step * step * A[i, j] * h) / (r * r + h * h + 1.0e-24)
        J = np.eye(n)
        J[i, j] = ratio * 0.5
        J[j, i] = -ratio * 0.5
        Q = np.linalg.solve(J.T, J)
        D = Q @ D
        A = Q @ A @ Q.T
        B = Q @ B @ Q.T
    if fast and s.attempt(s.remaining, envelope, D, d):
        return 4
    return turn(s, D, 0.004)


def slide(
    s, x, seed=0.0048, maxiter=14, stop=0.012, eps=2.0e-8, boost=1.2, cap=0.44, rate=1
):
    """Use successive slopes to estimate a local step. Backtrack on a rise."""
    v = s.test(x)
    for k in range(maxiter):
        g = (s.batch(x + eps * s.eye) - v) / eps
        n = np.linalg.norm(g)
        if k == 0:
            if not n > 1.0e-16:
                raise UnreliableModel
            speed = n
            mult = seed / n
        else:
            if n < stop * speed:
                return x
            dg = g - go
            dx = x - xo
            alpha = (dg @ dx) / np.maximum(dg @ dg, 1.0e-20)
            if rate == 1:
                mult = (
                    np.clip(alpha, 0.29 * mult, 2.6 * mult)
                    if alpha > 0.0
                    else mult * 1.4
                )
            elif rate == 2:
                mult = np.clip(abs(alpha), 0.33 * mult, 3.0 * mult)
            elif rate == 3:
                mult = np.clip(
                    (dx @ dx) / np.maximum(abs(dg @ dx), 1e-16), 0.3 * mult, 2.5 * mult
                )
            mult *= boost if k < 5 else 1.0
        go, xo = g, x
        mult = min(mult, 0.007 / max(1.0e-14, n))
        for j in range(5):
            y = x - mult * g
            w = s.test(y)
            if w < v:
                break
            mult *= cap
        v = w
        x = y
    return x


def estimate(s, length=0.024, repeat=3, eps=1.4e-6, k=41):
    s.guided = True
    s.short_radial = True
    x = slide(
        s, np.full(s.n, 0.5), **{"seed": 0.008, "stop": 0.01, "rate": 1, "boost": 1.25}
    )
    n = s.n

    def pair(x, h):
        a, b = s.batch(x + h * np.vstack([s.eye, -s.eye])).reshape(2, n)
        return (a - b) * 0.5 / h, a + b

    g, f = pair(x, eps)
    dg = (f - 2 * s.test(x)) / eps**2
    scale = np.median(dg)
    sc = np.ptp(dg) / max(scale, 1.0e-10)
    if sc > 0.04 or scale <= 0:
        return False
    y = x.copy()
    for j in range(repeat):
        h = length if j == 0 else (length * 0.61 if j == 1 else length * 0.42)
        slope = pair(y, h)[0]
        if j + 1 == repeat:
            slope = (4.0 * slope - pair(y, 2 * h)[0]) / 3
        update = (slope - g) / scale
        y = x + update
    norm = np.linalg.norm(slope)
    if not np.isfinite(norm) or norm < 1.0e-14:
        return False
    v = slope / norm
    lim = 0.48 / max(abs(v))
    lin = np.linspace(0.0, lim, k)
    vals = s.batch(y - lin[:, None] * v)
    u = lin[vals.argmin()]
    h = lin[1]
    for m in range(2):
        t = u + np.linspace(-1.0, 1.0, 11) * h
        u = t[s.batch(y - t[:, None] * v).argmin()]
        h *= 0.2
    minimize_scalar(
        lambda d: s.test(y - d * v),
        bounds=(u - h, u + h),
        method="bounded",
        options={"xatol": 1.0e-14, "maxiter": 24},
    )
    s.carrier_metric = np.eye(n)
    focus(s)
    z = s.x.copy()
    h = 1.0e-7
    check = (
        s.batch(z + h * np.array([1.0, -1.0, 0.5, -0.5])[:, None] * s.eye[0]) - s.best
    )
    a0 = check[0] + check[1]
    b0 = check[2] + check[3]
    return a0 > 0 and abs(a0 - 2 * b0) < 0.001 * a0
