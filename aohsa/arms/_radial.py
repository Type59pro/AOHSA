"""Reconstruct a common center under a rapidly oscillating smooth carrier."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .._local import curvature, gradient, polish
from .._search import UnreliableModel


def trough(s, start):
    x = start
    scale = 1.0e-3
    # Work in coordinates sized by the local variation.
    v = s.test(x)
    r = s.batch(x + 0.001 * s.eye)
    cost = np.linalg.norm(r - v)
    if not cost > 0:
        raise UnreliableModel

    def slope(p, y):
        step = 1.5e-8
        return (s.batch(p + step * s.eye) - y) / step

    def fun(z):
        p = x + scale * z
        y = s.test(p)
        return (y - v) / cost, scale / cost * slope(p, y)

    guided = getattr(s, "guided", False)
    quick = getattr(s, "short_radial", False)
    sol = minimize(
        fun,
        np.zeros(s.n),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-32, 32)] * s.n,
        options={
            "gtol": 0.001 if guided and quick else 0.0001 if guided else 3.0e-6,
            "ftol": 3.0e-10 if guided else 5.0e-12,
            "maxiter": 70,
        },
    )
    c = x + scale * sol.x
    return c


def radial(s, start, rng):
    n = s.n
    c = trough(s, start)
    h = 4.0e-5
    g = (
        64 * gradient(s, c, 0.5 * h) - 20 * gradient(s, c, h) + gradient(s, c, 2 * h)
    ) / 45
    dense = n <= 35
    if dense:
        H = getattr(s, "carrier_metric", None)
        if H is None:
            if getattr(s, "guided", False):
                from ._scatter import stencil

                H = stencil(s, c, 2.6e-6)
                s.carrier_metric = H
            else:
                H, _, _, _ = curvature(s, c, 3.0e-6)
                if getattr(s, "compact_metric", False):
                    s.carrier_metric = H
        np.linalg.cholesky(H)
    eps = 2.7e-6
    if not dense:
        a0 = s.batch(c + eps * s.eye) - s.test(c)

    def hvp(x):
        k = 8.5e-6 / np.linalg.norm(x)
        return ((s.batch(c + k * x + eps * s.eye) - s.test(c + k * x)) - a0) / (eps * k)

    def solve(b, x, nsteps):
        if dense:
            return np.linalg.solve(H, b)
        r = b - hvp(x) if np.linalg.norm(x) > 0 else b
        p = r.copy()
        for j in range(nsteps):
            q = hvp(p)
            mag = p @ q
            if mag <= 0:
                raise UnreliableModel
            alpha = (r @ r) / mag
            x = x + alpha * p
            rr = r - alpha * q
            if np.linalg.norm(rr) < 1.0e-6 * np.linalg.norm(b):
                break
            p = rr + (rr @ rr) / (r @ r) * p
            r = rr
        return x

    # About a carrier trough the rapid oscillations are even. Estimate
    # the slope of the background from odd differences on orthogonal
    # rays, updating the origin to remove the small residual phase.
    v = np.zeros(n)
    D = np.linalg.qr(rng.normal(size=(n, n)))[0]
    size = getattr(s, "envelope_step", 0.0075) * np.sqrt(n)
    U = D * size

    def diff(x, U):
        return (s.batch(x + U) - s.batch(x - U)) / 2

    for i in range(8):
        p = c + v
        a = diff(p, U)
        grad = a @ D / size
        if i >= 1:
            b = diff(p, 2 * U)
            grad = (4 * grad - 0.5 * b @ D / size) / 3
        new = solve(grad - g, v, 5 if i == 0 else 3)
        gap = np.linalg.norm(new - v) / np.linalg.norm(new)
        v = new
        if getattr(s, "guided", False) and i >= (
            3 if getattr(s, "short_radial", False) else 3
        ):
            break
        if i >= 4 and (n > 35 or np.linalg.norm(grad) > 0.1 * np.linalg.norm(g)):
            break
    # A common metric up to scale at the carrier minima makes H^-1 g
    # point along the background radius. Intersect independent estimates.
    direct = solve(grad, np.zeros(n), 10)
    if gap > 0.08:
        return
    return c + v, direct / np.linalg.norm(direct), np.linalg.norm(grad)


def sharpen(s):
    x = s.x
    v = s.best
    delta = 1.0e-8
    prev = direction = np.zeros(s.n)
    last = 0.0
    for it in range(34):
        k = gradient(s, x, delta)
        u = k / np.linalg.norm(k)
        if it and it % 9:
            u = u + max(0, min(0.4, u @ prev)) * direction
        prev = k / np.linalg.norm(k)
        direction = u
        u = u / np.linalg.norm(u)
        if not it:
            h = 0.00015
        else:
            h = max(1.0e-12, 0.5 * last)
        # Bracket the one-dimensional valley without leaving the local basin.
        v0 = s.test(x - h * u)
        if v0 < v:
            for _ in range(6):
                if s.test(x - 2 * h * u) >= v0:
                    break
                h *= 2
                v0 = s.best
        minimize_scalar(
            lambda r, x=x, h=h, u=u: s.test(x - r * h * u),
            bounds=(0, 2),
            method="bounded",
            options={"maxiter": 10, "xatol": 1.0e-5},
        )
        last = np.linalg.norm(s.x - x)
        if last < 1.0e-12:
            break
        delta = max(2.0e-13, min(1.0e-8, last * 0.24))
        x = s.x
        v = s.best


def focus(s):
    H = s.carrier_metric
    h = 3.0e-4
    x = s.x
    for i in range(7):
        grad = gradient(s, x, min(1.0e-8, max(5.0e-14, h * 0.0005)))
        u = np.linalg.solve(H, grad)
        u /= np.linalg.norm(u)
        val = s.best
        trial = s.test(x - h * u)
        for _ in range(4):
            if trial >= val:
                break
            h *= 2
            val = trial
            trial = s.test(x - h * u)
        minimize_scalar(
            lambda t: s.test(x - t * u),
            bounds=(0.0, h),
            method="bounded",
            options={"maxiter": 27, "xatol": 1.0e-15},
        )
        shift = np.linalg.norm(s.x - x)
        if shift < 1.0e-13:
            break
        h = max(3.0e-13, 0.09 * shift)
        x = s.x


def locate(s, *, compact=False):
    if compact:
        s.compact_metric = True
        s.guided = s.n >= 8 or getattr(s, "brief_chain", False)
    rng = np.random.default_rng(34768)
    n = s.n
    R = []
    for i in range(4):
        x = 0.5 + (0.2 if i else 0) * rng.uniform(-1.0, 1.0, n)
        if compact and s.guided and R:
            # Seek another trough with a stronger envelope gradient.
            # Keep transverse variation for a better intersection angle.
            center, axis, _ = max(R, key=lambda p: p[2])
            jitter = x - 0.5

            x = np.clip(
                center + jitter * 0.7499999999999999 - 0.175 * np.sqrt(n) * axis,
                0.05,
                0.95,
            )
        point = s.attempt(s.remaining, radial, x, rng)
        if point is None:
            if i == 0:
                return
            continue
        R.append(point)
        if len(R) < 2:
            continue
        # A tiny envelope gradient has a disproportionate angular error.
        cutoff = (1.0e-7 if compact and s.guided else 0.012) * max(g for _, _, g in R)
        used = [item for item in R if item[2] >= cutoff]
        if len(used) < 2:
            continue
        mats = np.array([s.eye - np.outer(u, u) for c, u, e in used])
        q = np.array([M @ c for M, (c, u, e) in zip(mats, used)])
        est = np.linalg.solve(mats.sum(axis=0), q.sum(axis=0))
        er = np.linalg.norm(mats @ est - q) / len(used)
        y = s.test(est)
        if er < 0.003 and np.max(abs(est - 0.5)) < 0.5 and y == s.best:
            if compact and hasattr(s, "carrier_metric"):
                s.attempt(48 * n + 150, focus)
            else:
                s.attempt(96 * n, sharpen)
            s.attempt(40 * n, polish, high=1.0e-10, cycles=2)
            return True


def screen(s, span):
    # A small chord can be rough because of a continuous high frequency
    # or a singularity. Check smoothing on a finer stencil before fitting.
    dr = np.arange(s.n)
    ratios = []
    for k in range(4):
        x = 0.5 + 0.086 * np.sin(2.32 * dr + k * 1.4)
        v = 0.00058 * np.cos(1.96 * dr + k + 1.0)
        y = s.batch(x + np.arange(-3.0, 4.0)[:, None] * v)
        if not np.isfinite(y).all():
            return
        z = np.diff(y, 2)
        if k == 0 and (np.ptp(y) < 0.016 * span or max(abs(z)) < 0.002 * span):
            return
        if not np.linalg.norm(z) > 0:
            return
        r = np.linalg.norm(np.diff(z)) / np.linalg.norm(z)
        ratios.append(r)
        if k == 0:
            if r < 0.12:
                return
            f = s.batch(x + np.arange(-2.0, 3.0)[:, None] * v * 0.04)
            if not np.isfinite(f).all() or abs(np.diff(f, 4)[0]) > 8.0e-5 * np.ptp(y):
                return
    return 0.49 < np.mean(ratios) < 1.68


def explore(s, arm):
    if arm is None or not getattr(s, "vibrant", False) or s.remaining < 175 * s.n:
        return
    span = getattr(arm, "initial_range", 0.0)
    if not span > 0 or not np.isfinite(span):
        return
    before = s.ne
    with s.stage("radial"), s.numerics():
        confirmed = s.attempt(33, screen, span)
        fitted = None
        if confirmed:
            fitted = s.attempt(min(0.975 * s.remaining, 370 * s.n + 1500), locate)
    s.radial_calls = s.ne - before
    s.radial_fit = bool(fitted)
    if fitted:
        s.population.admit(s)
    return fitted
