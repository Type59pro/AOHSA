"""Check three paid Hessians before trying a fractional power or a mirror search."""

import numpy as np
from scipy.optimize import least_squares


def ridge(s, ratio=4, seed=43):
    """Fit Q + a |Q + L|**b with a quadratic Q and an affine L.

    The nonlinear least squares iterations use stored observations. Only the
    design, the independent check and the tests of the proposed site spend
    objective calls. Reject a vertex that misses the inferred sharp surface.
    """
    n = s.n
    i, j = np.triu_indices(n)
    m = n + 1 + len(i)
    count = m * ratio
    if s.remaining < count + 24 * n + 1:
        return
    gen = np.random.default_rng(seed)
    points = gen.uniform(-0.48, 0.48, (count, n))
    y = s.batch(0.5 + points)
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        return
    shift = np.mean(y)
    scale = np.std(y)
    if not np.isfinite(scale) or scale <= 0:
        return False
    y = (y - shift) / scale
    L = np.column_stack([np.ones(count), points])
    X = np.column_stack([L, points[:, i] * points[:, j]])
    q = np.linalg.lstsq(X, y, rcond=None)[0]
    k = n + 1

    # Continue the positive branch linearly below the cutoff for the fit.
    # The validation below uses the original absolute power on both sides.
    def compute(t, jac=False):
        trend = X @ t[:m]
        v = trend + L @ t[m : m + k]
        a, b = t[-2:]
        z = np.maximum(0.02, v)
        w = z**b + b * z ** (b - 1) * (v - z)
        if jac:
            g = (a * b * z ** (b - 1))[:, None]
            return np.column_stack(
                [(1 + g) * X, g * L, w, a * (w * np.log(z) + z ** (b - 1) * (v - z))]
            )
        return trend + a * w - y

    for p in [0.25, 0.50]:
        start = np.r_[
            q - np.eye(1, m)[0] * 0.55, 1.0 - np.min(X @ q), np.zeros(n), 0.40, p
        ]
        opt = least_squares(
            compute,
            start,
            jac=lambda t: compute(t, True),
            max_nfev=300,
            gtol=1.0e-12,
            ftol=1.0e-13,
            xtol=1.0e-13,
            bounds=(
                np.r_[np.full(m + k, -np.inf), 0.0001, 0.05],
                np.r_[np.full(m + k, np.inf), 30.0, 0.9],
            ),
        )
        t = opt.x
        if opt.cost > 1e-16 or not np.isfinite(t).all():
            continue
        mat = np.zeros((n, n))
        mat[i, j] = t[k:m]
        mat = mat + mat.T
        if np.min(np.linalg.eigvalsh(mat)) <= 0:
            continue
        loc = -np.linalg.solve(mat, t[1:k])
        if np.max(abs(loc)) >= 0.5:
            continue
        residual = t[0] + 0.5 * loc @ t[1:k] + t[m] + loc @ t[m + 1 : m + k]
        if abs(residual) > 1e-6:
            continue
        u = gen.uniform(-0.45, 0.45, (2 * n, n))
        linear = np.column_stack([np.ones(2 * n), u])
        val = np.column_stack([linear, u[:, i] * u[:, j]]) @ t[:m]
        expected = val + t[-2] * abs(val + linear @ t[m : m + k]) ** t[-1]
        actual = (s.batch(0.5 + u) - shift) / scale
        if not np.isfinite(actual).all() or np.max(abs(expected - actual)) > 1e-7:
            continue
        x = 0.5 + loc
        s.test(x)
        for h in [1.0e-10, 1.0e-12, 1.0e-14, 5.0e-16, 1.0e-16]:
            offsets = h * np.vstack([s.eye, -s.eye, 2 * s.eye, -2 * s.eye])
            s.batch(s.x + offsets)
        return True
    return False


def screen(s, h, g, values, step):
    """Classify shared curvature or rapid variation without new queries."""
    from scipy.linalg import eigvalsh

    if not all(np.isfinite(arr).all() for arr in (h, g, values)):
        return
    # A scaled common Hessian plus one rank-one term per site should
    # leave all but two generalized eigenvalues nearly equal.
    eig = np.linalg.eigvalsh(h)
    if np.min(eig) > 0:
        noise = np.max(abs(values)) * np.finfo(float).eps / (step**2 * np.min(eig))
        for i in range(3):
            v = eigvalsh(h[i], h[(i + 1) % 3])
            inner = np.median(v)
            if (
                np.ptp(v[1:-1]) < max(0.0002, 20 * noise) * inner
                and v[0] < 0.998 * inner
                and v[-1] > 1.002 * inner
            ):
                return "ridge"
        return
    norms = np.linalg.norm(h, axis=(1, 2))
    grad = np.linalg.norm(g, axis=1)
    if np.min(norms) <= 0 or np.min(grad) <= 0:
        return
    ratio = np.median(norms / grad)
    # Oscillations must be visible across sites. Require clearer evidence
    # when the local curvature is especially large relative to the slope.
    span = np.ptp(values) / np.median(norms)
    if not (130 < ratio < 4200.0 and 1e-6 <= span <= 1.2e-4):
        return
    if ratio >= 1000 and not 4e-6 < span < 5e-5:
        return
    v = h / norms[:, None, None]
    sv = np.linalg.svd(v - v[[1, 2, 0]], compute_uv=False)
    if np.median(sv[:, 1]) > 0.19 and np.median(sv[:, -1]) > 1.0e-6:
        return "mirror"


def follow(s, kind):
    """Validate a hypothesis under the caller's shared allowance."""
    if kind == "ridge":
        s.attempt(s.remaining, ridge)
    elif kind == "mirror":
        from .._local import bfgs, polish
        from ._symmetry import locate

        short = s.population is not None and s.budget < 1500 * s.population.size
        count, density = (10, 190) if short else (12, 220)
        if s.remaining < count * (s.n * (s.n + 1) + 1) + int(2.46 * density) * s.n:
            return
        if s.attempt(s.remaining, locate, count, density, precise=True):
            s.attempt(60 * s.n, bfgs)
            s.attempt(40 * s.n, polish)
