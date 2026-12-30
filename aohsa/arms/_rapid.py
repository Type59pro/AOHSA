"""Resolve a high-frequency smooth carrier early in modest dimensions."""

import numpy as np

from .._local import curvature
from ._reflection import vector
from ._symmetry import _lowrank, _recover, _refine


def frequency(s):
    # Use relative directional curvature, then verify that fourth
    # differences decay with spacing. Avoid spending the fit on jumps.
    if not 4 <= s.n <= 18 or s.remaining < 190 * s.n:
        return
    span = np.ptp(s.population.costs)
    if not np.isfinite(span) or span <= 0:
        return
    d = np.cos(1.719 * np.arange(s.n) + 1.0)
    h = 0.00088
    X = np.arange(-2, 3)[:, None] * h * d
    Y = s.batch(0.5 + X)
    c = np.linalg.norm(np.diff(Y, 2))
    if c < 0.0075 * span or np.ptp(Y) < 0.031 * span:
        return
    fine = s.batch(0.5 + 0.08 * X)
    if np.linalg.norm(np.diff(fine, 4)) > 0.001 * c:
        return
    fourth = np.linalg.norm(np.diff(Y, 4))
    if fourth > 0.6 * c:
        from ._radial import locate

        if 7 <= s.n <= 15:
            from ._log_surface import fit

            if s.attempt(32 * s.n, fit):
                return True
        return s.attempt(210 * s.n, locate, compact=True)
    if fourth < 0.002 * c or s.n > 12:
        return
    # Let the best individual explore distant values one direction at
    # a time before identifying a common reflection center.
    for _ in range(2):
        for i in s.rng.permutation(s.n):
            pts = np.tile(s.x, (11, 1))
            pts[:, i] = s.rng.uniform(0, 1, 11)
            pts[0, i] = 0.5
            s.batch(pts)
    return s.attempt(360 * s.n, fast)


def fast(s, k=8, scale=0.26, h=0.0000125, npts=8, project=False):
    X = 0.5 + scale * np.random.default_rng(101).uniform(-1, 1, (k, s.n))
    H = np.stack([curvature(s, x, h)[0] for x in X])
    D = _recover(H, min(14, 2 * k - 1), project=project)
    if D is None:
        return
    G = H / np.linalg.norm(H, axis=(1, 2))[:, None, None]
    for i, v in enumerate(D):
        err = np.linalg.svd(G @ v, compute_uv=False)[3:]
        if err @ err > 4.0e-10:
            D[i] = _lowrank(G, v, precise=True)[1]
    D = _refine(D, H)
    z = vector(s, D, H, npts)
    v = s.test(z)
    if v != s.best:
        return
    for j in range(3):
        B, g, x, _w = curvature(s, s.x, 1.0e-5 * 0.27**j)
        d = np.linalg.solve(B, g)
        s.test(x - d)
    return True
