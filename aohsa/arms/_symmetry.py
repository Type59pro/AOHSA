"""Find latent reflection axes when a direction couples to only a few neighbors."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, minimize_scalar

from .._local import curvature


def _lowrank(h, v, r=3, *, precise=False):
    """Minimize energy outside the three strongest responses to a common direction."""
    v = v / np.linalg.norm(v)

    def cost(x):
        norm = np.linalg.norm(x)
        t = x / norm
        a = h @ t
        u, b, z = np.linalg.svd(a, full_matrices=False)
        res = (u[:, r:] * b[r:]) @ z[r:]
        g = np.einsum("mij,mj->i", h, res) * 2.0
        return (b[r:] @ b[r:]), (g - (g @ t) * t) / norm

    e = minimize(
        cost,
        v,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 520, "maxcor": 20, "ftol": 1.0e-23, "gtol": 1.0e-13}
        if precise
        else {"maxiter": 100, "ftol": 1.0e-15, "gtol": 1.0e-10},
    )
    return e.fun, e.x / np.linalg.norm(e.x)


def _complement(z, candidates, init):
    """Search the orthogonal complement before trying the full frame again."""
    n = z.shape[-1]
    a = np.asarray(candidates)
    if len(a) > n // 2:
        q = np.linalg.qr(a.T, mode="complete")[0][:, len(a) :]
        reduced = q.T @ z[len(a) % len(z)] @ q
        v = np.linalg.eigh(reduced)[1][:, -1]
        return q @ v
    basis = np.linalg.qr(a.T)[0].T
    direction = init - basis.T @ (basis @ init)
    return direction if np.linalg.norm(direction) > 1.0e-9 else init


def _recover(h, limit, *, project=False):
    z = h / np.linalg.norm(h, axis=(1, 2))[:, None, None]
    n = z.shape[1]
    u = np.linalg.eigh(z)[1].transpose(0, 2, 1)
    candidates = []
    misses = 0

    for i in range(limit * n):
        init = u[
            i % len(u),
            -1 - i // (2 * len(u)) if i // len(u) % 2 == 0 else i // (2 * len(u)),
        ]
        if project and candidates and misses < 3:
            init = _complement(z, candidates, init)
        err, v = _lowrank(z, init)
        misses += 1
        if err < 2e-7 and all(abs(v @ d) < 0.91 for d in candidates):
            if candidates and np.linalg.cond([*candidates, v]) > 4:
                continue
            candidates.append(v)
            misses = 0
            if len(candidates) == n:
                break
        if i >= 9 and not candidates:
            return None
    if len(candidates) < n:
        return None
    a = np.array(candidates)
    if np.linalg.cond(a) < 1.001:
        u, _b, v = np.linalg.svd(a, full_matrices=False)
        a = u @ v
    return a


def _refine(a, h):
    n = h.shape[1]
    h = h / np.linalg.norm(h, axis=(1, 2))[:, None, None]
    ortho = np.linalg.cond(a) < 1.35
    if not ortho:
        return a
    u, _b, v = np.linalg.svd(a, full_matrices=False)
    z = u @ v

    # Only penalize interactions outside the strongest local neighborhoods.
    strength = np.linalg.norm(z @ h @ z.T, axis=0)
    np.fill_diagonal(strength, np.inf)
    mask = np.ones_like(strength)
    ids = np.arange(n)
    mask[ids[:, None], np.argsort(-strength, axis=1)[:, :3]] = 0
    mask = np.minimum(mask, mask.T)

    def residual(q):
        w = q.reshape(n, n)
        m = w @ h
        off = (m @ w.T) * mask
        orth = w @ w.T - np.eye(n)
        g = 2 * ((off @ m).sum(axis=0) + orth @ w)
        return 0.5 * ((off * off).sum() + (orth * orth).sum()), g.ravel()

    fit = minimize(
        residual,
        z.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-16, "gtol": 1.0e-10, "maxiter": 160},
    )
    return fit.x.reshape(n, n)


def _center(s, frame, npts):
    n = s.n
    loc = np.full(n, 0.5)

    width_limit = 1.22
    if n >= 12:
        width_limit = 0.84
        npts = min(370, int((s.remaining - 34 * n - 100) / (2 * width_limit * n)))
    if npts < 100:
        return
    shifts = []
    resid = []
    for d in frame:
        width = min(width_limit, 0.50 / np.max(np.abs(d)))
        count = max(101, int(2 * width * npts) + 1)
        grid = np.linspace(-width, width, count)
        y = s.batch(loc + grid[:, None] * d)
        if not np.isfinite(y).all() or np.ptp(y) <= 0:
            return
        # Upsample the line before measuring its mirror mismatch.
        spline = CubicSpline(grid, y)
        grid = np.linspace(-width, width, 6 * (count - 1) + 1)
        z = spline(grid)
        a = z.mean()
        z = z - a
        z /= max(abs(z).max(), 1e-30)
        L = len(grid)
        mid = np.arange(int(0.07 * L), int(0.93 * L))
        k = 2 * mid
        left = np.maximum(0, k - L + 1)
        right = np.minimum(k + 1, L)
        p = np.r_[0, np.cumsum(z * z)]
        e = p[right] - p[left]
        c = np.fft.irfft(np.fft.rfft(z, 2 * L) ** 2, 2 * L)[: 2 * L - 1]
        score = (e - c[k]) / np.maximum(e, 1e-30)
        score += 0.04 * (1 - e / p[-1])
        m = mid[np.argmin(score)]
        x = grid[m]
        offsets = np.linspace(
            0, width - abs(x) - 3 * (grid[1] - grid[0]), min(140, L // 4)
        )

        def diff(t, spline=spline, offsets=offsets):
            q = spline(t - offsets) - spline(t + offsets)
            return q @ q

        a = minimize_scalar(
            diff,
            bounds=(grid[m - 2], grid[m + 2]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        resid.append(score.min())
        shifts.append(a.x)
    if max(resid) > 0.22:
        return
    return loc + np.array(shifts) @ frame


def locate(s, k, density, *, precise=False):
    """Recover a sparse frame and test its candidate center of reflection."""
    # Use the same design at every visit, independent of the arm RNG.
    design = 0.5 + 0.26 * np.random.default_rng(101).uniform(-1.0, 1.0, (k, s.n))
    h = np.stack([curvature(s, p, 7.0e-6)[0] for p in design])
    if not np.isfinite(h).all() or not np.all(np.linalg.norm(h, axis=(1, 2)) > 1.0e-20):
        return False
    frame = _recover(h, 13, project=precise and s.n >= 12)
    if frame is None:
        return False
    if precise:
        # Correct unresolved directions before fitting the neighborhood mask.
        # All curvature samples are reused here.
        z = h / np.linalg.norm(h, axis=(1, 2))[:, None, None]
        for i, v in enumerate(frame):
            tail = np.linalg.svd(z @ v, compute_uv=False)[3:]
            if tail @ tail >= 5.0e-11:
                frame[i] = _lowrank(z, v, precise=True)[1]
    frame = _refine(frame, h)
    center = _center(s, frame, density)
    if center is None or not np.isfinite(center).all():
        return False
    if np.any((center < 0.0) | (center > 1.0)):
        return False
    before = s.best
    return s.test(center) <= before
