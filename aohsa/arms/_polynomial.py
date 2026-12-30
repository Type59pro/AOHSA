"""Low-degree models built from metered samples in the unit box."""

import numpy as np
from scipy.optimize import minimize

from .._search import UnreliableModel


def _slice(s):
    """Test the degree on a line through the box before buying a full model."""
    if s.degree_line is not None:
        line = s.degree_line
        s.degree_line = None
        s.recovered_calls += 7
        return line
    direction = np.cos(1.9 * np.arange(s.n))
    y = s.batch(0.5 + np.linspace(-0.42, 0.42, 7)[:, None] * direction)
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        raise UnreliableModel
    return direction, y


def short_form(s, x, plus, minus, value, h):
    """Test an isotropic Hessian plus one eigendirection.

    Each principal pair sharing the pivot has a common eigenvalue.
    Verify the reconstructed form on independent directions.
    """
    n = s.n
    d = plus + minus - 2 * value
    i = np.argmax(abs(d - np.median(d)))
    if d[i] == np.median(d):
        return
    rest = np.delete(np.arange(n), i)
    b = s.batch(x + h * (s.eye[i] + s.eye[rest])) - plus[rest] - plus[i] + value
    gap = np.hypot(d[rest] - d[i], 2 * b)
    sign = 1.0 if d[i] > np.median(d) else -1.0
    e = 0.5 * (d[i] + d[rest] - sign * gap)
    u = np.median(e)
    scale = max(abs(d))
    if scale <= 0 or np.ptp(e) > 5.0e-12 * scale or abs(d[i] - u) < 0.02 * scale:
        return
    w = np.empty(n)
    w[i] = d[i] - u
    w[rest] = b
    A = np.eye(n) * u + np.outer(w, w) / w[i]
    V = np.random.default_rng(584).uniform(-1.8, 1.8, (3, n))
    z = s.batch(x + h * V) - value - V @ ((plus - minus) * 0.5)
    err = z - 0.5 * np.sum(V * (V @ A), axis=1)
    if max(abs(err)) < 2.0e-11 * scale:
        return A


def _stencil(s, x):
    """Curvature and slope scaled by the squared probe spacing.

    Use just one corner per coordinate pair. The bias in mixed entries is
    affine in x for quartics and cancels in the second difference below.
    """
    h = 0.2
    value = s.test(x)
    plus = s.batch(x + h * s.eye)
    minus = s.batch(x - h * s.eye)
    if getattr(s, "test_isotropic", False):
        short = short_form(s, x, plus, minus, value, h)
        if short is not None:
            s.common_eigenvalue = True
            return short, (plus - minus) * 0.5 * h
    matrix = np.diag(plus + minus - 2 * value)
    for j in range(1, s.n):
        pair = s.batch(x + h * (s.eye[:j] + s.eye[j]))
        matrix[j, :j] = matrix[:j, j] = pair - plus[j] - plus[:j] + value
    if not np.isfinite(matrix).all():
        raise UnreliableModel
    return matrix, (plus - minus) * 0.5 * h


def quadratic(s):
    """Offer a minimum on the resolved positive subspace of a short group."""
    _, y = _slice(s)
    if np.max(abs(np.diff(y, n=3))) > 1e-5 * np.ptp(y):
        return
    center = np.full(s.n, 0.5)
    matrix, slope = _stencil(s, center)
    s.even_stencil = (matrix, slope)
    values, frame = np.linalg.eigh(matrix)
    if values[-1] <= 0 or values[0] < -1e-4 * values[-1]:
        return
    keep = values > 1e-9 * values[-1]
    step = frame[:, keep] @ ((frame[:, keep].T @ slope) / values[keep])
    s.test(center - step)


def recover(frame, step, slope, origin, offsets, pair):
    """Use the even and odd parts of two translated curvature measurements.

    Diagonal fourth powers determine the linear bias in the mixed entries.
    The corrected odd matrices then determine the two directed cubic terms
    for each pair. Remove both biases from the midpoint measurement.
    """
    n = len(frame)
    R = frame.T * (step / 0.2)
    A = np.linalg.inv(R)
    V = np.stack(offsets) @ A / 0.2
    P, M = pair[:, 0], pair[:, 1]
    even = R @ (P + M - 2 * origin) @ R.T
    d = np.sum(V * V, axis=0)
    if d.min() < 1.0e-9 or np.linalg.cond(R) > 35:
        raise UnreliableModel
    U = np.diagonal(even.sum(0)) / (24 * d)
    i, j = np.triu_indices(n, 1)
    diag = np.arange(n)
    A2 = A * A
    bias = 6 * ((A2[None, :, :] * (U * V)[:, None, :]) @ A.T)
    bias[:, diag, diag] = 0.0
    B = R @ ((P - M) * 0.25 - bias - bias.transpose(0, 2, 1)) @ R.T
    eq = np.stack((V[:, i], V[:, j]), axis=2).transpose(1, 0, 2)
    ci, cj = np.linalg.solve(eq, B[:, i, j].T[:, :, None])[:, :, 0].T
    C = np.zeros_like(A)
    C[i, j] = ci
    C[j, i] = cj
    C[diag, diag] = np.sum(V * (B[:, diag, diag] - V @ C.T), axis=0) / (3 * d)
    ac = A @ C.T
    G = (A2 @ C + 2 * A * ac + 4 * A2 * A * U) @ A.T
    K = G + G.T + 6 * (A2 * U) @ A2.T
    K[diag, diag] = 2 * (A2 * A2) @ U
    Q = 0.5 * R @ (origin - K) @ R.T
    L = R @ (slope / 0.2 - np.sum(A2 * ac, axis=1))
    return L, Q, C, U


def _frame(s, x, direction):
    """Jointly diagonalize two contractions of the fourth derivative."""
    origin, slope = _stencil(s, x)
    pair = []
    offsets = []

    def change(offset):
        P = _stencil(s, x + offset)[0]
        M = _stencil(s, x - offset)[0]
        pair.append((P, M))
        offsets.append(offset)
        return P + M - 2 * origin

    left = change(0.28 * direction)
    right = change(0.27 * np.sin(2.39 * (np.arange(s.n) + 1)))
    values, basis = np.linalg.eigh(left + right)
    if values[-1] <= 0 or values[0] < -1e-8 * values[-1]:
        raise UnreliableModel

    # Whiten only directions with measurable fourth-order variation.
    keep = values > 1e-9 * values[-1]
    white = basis[:, keep] / np.sqrt(values[keep])
    _, rotation = np.linalg.eigh(white.T @ left @ white)
    columns = white @ rotation
    basis[:, keep] = columns / np.linalg.norm(columns, axis=0)
    if getattr(s, "share_stencil", False):
        s.contractions = (slope, origin, offsets, np.array(pair))
    return basis


def _coefficients(s, center, value, basis):
    """Fit linear, quadratic, pairwise cubic and diagonal quartic terms."""
    pos, neg, far, rev = (s.batch(center + t * basis) - value for t in (1, -1, 2, -2))
    even = (pos + neg) / 2
    odd = (pos - neg) / 2
    fourth = ((far + rev) / 2 - 4 * even) / 12
    diagonal = ((far - rev) / 2 - 2 * odd) / 6
    linear = odd - diagonal
    square = np.diag(even - fourth)
    cubic = np.diag(diagonal)
    for j in range(1, s.n):
        pp = s.batch(center + basis[j] + basis[:j]) - value - pos[j] - pos[:j]
        mp = s.batch(center - basis[j] + basis[:j]) - value - neg[j] - pos[:j]
        pm = s.batch(center + basis[j] - basis[:j]) - value - pos[j] - neg[:j]
        cubic[j, :j] = (pp + mp) / 2
        cubic[:j, j] = (pp + pm) / 2
        square[j, :j] = square[:j, j] = -(mp + pm) / 4
    return linear, square, cubic, fourth


def quartic(s):
    """Try a rotated polynomial valley, checking the fitted values off-axis."""
    direction, y = _slice(s)
    # Do not preempt an affordable, independently validated global model.
    # If its fit fails the outer caller can still reuse this line.
    s.deferred_metric = bool(eligible(s) and stable(y))
    if s.deferred_metric:
        from ._fractional import short_line

        s.curved_line = s.attempt(s.remaining, short_line, y)
        s.shared_rays = [y]
    fourth_diff = np.diff(y, n=4)
    spread = np.ptp(y)
    if (
        np.max(abs(np.diff(fourth_diff))) > 1e-10 * spread
        or abs(fourth_diff[0]) < 1e-6 * spread
    ):
        return False
    x = np.full(s.n, 0.5)
    frame = _frame(s, x, direction)
    h = 0.22
    shared = getattr(s, "share_stencil", False)
    if not shared:
        coeff = _coefficients(s, x, y[3], h * frame.T)
    check = 0.33 * np.sin(1.37 * (np.arange(s.n) + 1))
    probes = ((0.42 * direction, y[-1]), (check, s.test(x + check)))
    if getattr(s, "share_stencil", False):
        try:
            coeff = recover(frame, h, *s.contractions)
            if offer(s, frame, y[3], h, coeff, spread, probes):
                return True
        except (UnreliableModel, np.linalg.LinAlgError, FloatingPointError):
            pass
        coeff = _coefficients(s, x, y[3], h * frame.T)
    return offer(s, frame, y[3], h, coeff, spread, probes)


def offer(s, frame, origin, h, coeff, spread, probes):
    """Accept a polynomial fit only after a prediction test in physical space."""
    x = np.full(s.n, 0.5)
    inverse = np.linalg.inv(frame)
    basis = h * frame.T
    linear, square, cubic, fourth = coeff

    def model(z):
        u = z * z
        return linear @ z + z @ square @ z + u @ (cubic @ z + fourth * u)

    def gradient(z):
        u = z * z
        return (
            linear + 2 * square @ z + 2 * z * (cubic @ z + 2 * fourth * u) + cubic.T @ u
        )

    def hessian(z):
        mixed = z[:, None] * cubic
        return 2 * (square + mixed + mixed.T + np.diag(cubic @ z + 6 * fourth * z * z))

    for delta, value in probes:
        residual = model(inverse @ delta / h) - (value - origin)
        if not np.isfinite(residual) or abs(residual) > 1e-7 * spread:
            return False

    # Remove the pure cubic terms by translation for an independent start.
    center = np.divide(
        -np.diag(cubic),
        4 * fourth,
        out=np.zeros(s.n),
        where=fourth > 1e-6 * np.max(abs(fourth)),
    )
    for start in (center, inverse @ (s.x - x) / h):
        try:
            result = minimize(
                model,
                start,
                method="trust-exact",
                jac=gradient,
                hess=hessian,
                options={"gtol": 1e-9, "maxiter": 8 * s.n + 20},
            )
        except ValueError as error:
            raise UnreliableModel from error
        # Only a true function call may improve the incumbent.
        s.test(x + result.x @ basis)
        if getattr(s, "reflections", False):
            # A quartic with a sparse cubic coupling can have opposite local
            # branches. Check reflections about each translated quartic center
            # and minimize analytically in the directions without quartic terms.
            active = fourth > 1.0e-6 * max(fourth)
            null = np.where(~active)[0]
            base = result.x
            best = model(base)
            selected = None
            for j in np.where(active)[0]:
                alt = base.copy()
                alt[j] = 2 * center[j] - alt[j]
                if len(null):
                    sub = hessian(alt)[np.ix_(null, null)]
                    alt[null] -= np.linalg.solve(sub, gradient(alt)[null])
                value = model(alt)
                if value < best - 1.0e-10 * spread:
                    best = value
                    selected = alt
            if selected is not None:
                try:
                    alt = minimize(
                        model,
                        selected,
                        method="trust-exact",
                        jac=gradient,
                        hess=hessian,
                        options={"gtol": 1e-9, "maxiter": 8 * s.n + 20},
                    )
                except ValueError as error:
                    raise UnreliableModel from error
                s.test(x + alt.x @ basis)
    return True


def _bounded_minimum(matrix, slope):
    """Solve a positive definite quadratic on the centered unit box."""
    n = len(slope)
    y = np.zeros(n)
    active = np.zeros(n, dtype=bool)
    tol = 1.0e-12 * max(abs(matrix).max(), abs(slope).max(), 1.0e-25)
    np.linalg.cholesky(matrix)
    for _ in range(5 * n + 10):
        free = ~active
        grad = matrix @ y + slope
        if free.any():
            move = np.zeros(n)
            move[free] = np.linalg.solve(matrix[free][:, free], -grad[free])
            moving = free & (abs(move) > 1.0e-15)
            if moving.any():
                times = np.full(n, np.inf)
                wall = np.copysign(0.5, move)
                times[moving] = (wall[moving] - y[moving]) / move[moving]
                k = times.argmin()
                y = np.clip(y + min(1.0, times[k]) * move, -0.5, 0.5)
                if times[k] < 1:
                    y[k] = wall[k]
                    active[k] = True
                    continue
                grad = matrix @ y + slope
        # The multiplier is non-negative at a stationary bound.
        violation = np.where(active, np.sign(y) * grad, 0.0)
        if violation.max() <= tol:
            return y + 0.5
        active[violation.argmax()] = False
    raise UnreliableModel


def bounded(s):
    """Require a quadratic response on independent oblique lines first."""
    if s.remaining < (s.n + 1) * (s.n + 2) // 2 + 16:
        return
    ids = np.arange(s.n)
    t = np.linspace(-1.0, 1.0, 7)
    for a, b in ((1.17, 0.43), (2.37, 1.01)):
        delta = 0.32 * np.cos(ids * a + b)
        base = 0.5 + 0.12 * np.sin(ids * b + a)
        values = s.batch(base + t[:, None] * delta)
        if not np.isfinite(values).all():
            return
        scale = np.ptp(values)
        if scale <= 0 or np.max(abs(np.diff(values, n=3))) > 1.0e-10 * scale:
            return
    center = np.full(s.n, 0.5)
    matrix, slope = _stencil(s, center)
    s.even_stencil = (matrix, slope)
    # Validate the multivariate fit using the last line, up to an offset.
    shifts = base - center + t[:, None] * delta
    pred = (shifts @ slope + 0.5 * np.sum((shifts @ matrix) * shifts, axis=1)) / 0.04
    if np.ptp(pred - values) > 1.0e-8 * scale:
        return
    s.test(_bounded_minimum(matrix, slope))
    return True


def _metric(s, x, value, h):
    """Estimate local derivatives from a feasible simplex of probes."""
    sign = np.where(x < 0.5, h, -h)
    dz = sign[:, None] * s.eye
    plus = s.batch(x + dz) - value
    inside = (x >= h) & (x <= 1 - h)
    second = s.batch(x + np.where(inside, -1.0, 2.0)[:, None] * dz) - value
    diag = np.where(inside, plus + second, second - 2 * plus)
    grad = (plus - 0.5 * diag) / sign
    model = np.diag(diag)
    for j in range(1, s.n):
        pair = s.batch(x + dz[j] + dz[:j]) - value
        model[j, :j] = model[:j, j] = pair - plus[j] - plus[:j]
        # Positive definiteness requires every leading principal block to
        # be positive definite. Doubling keeps the checks inexpensive.
        size = j + 1
        if size & (size - 1) == 0:
            block = model[:size, :size]
            if not np.isfinite(block).all():
                raise UnreliableModel
            np.linalg.cholesky(block)
    if not np.isfinite(model).all() or not np.isfinite(grad).all():
        raise UnreliableModel
    return model / np.outer(sign, sign), grad


def constrained(s):
    """Take bounded quasi-Newton steps with an initially dense local metric."""
    x, value = s.x, s.best
    mat, grad = _metric(s, x, value, 1e-5)
    # The bounded subproblem verifies positive definiteness on every step.
    for _ in range(2 * s.n):
        if s.remaining < 5:
            break
        target = _bounded_minimum(mat, grad + mat @ (0.5 - x))
        step = target - x
        prediction = -(grad + 0.5 * mat @ step) @ step
        if prediction <= 0:
            return
        trial = s.test(target)
        for _ in range(8):
            if trial < value:
                break
            step *= 0.5
            target = x + step
            trial = s.test(target)
        if trial >= value:
            return
        if np.max(abs(step)) < 1.0e-9 or s.remaining < 2 * s.n:
            break
        # Remove the first-order bias of inward finite differences with
        # the current metric diagonal. One new probe per coordinate.
        h = 1e-7
        sign = np.where(target < 0.5, h, -h)
        plus = s.batch(target + sign[:, None] * s.eye) - trial
        updated = plus / sign - 0.5 * sign * np.diag(mat)
        change = updated - grad
        if not np.isfinite(change).all():
            return
        b = mat @ step
        sy = step @ change
        sb = step @ b
        if sb <= 0 or sy <= 0:
            return
        mat += np.outer(change, change) / sy - np.outer(b, b) / sb
        x, value, grad = target, trial, updated


def eligible(s):
    """Keep a reserve for gradient updates after fitting the local metric."""
    return (
        s.n >= 40
        and s.population is not None
        and s.budget < 1500 * s.population.size
        and s.counts.get("roughness") == 4
        and not s.rough_search
        and s.remaining > s.n * (s.n + 3) // 2 + 20 * s.n
    )


def stable(y):
    """Look for sustained positive curvature with moderate higher differences."""
    if not np.isfinite(y).all():
        return False
    c = np.diff(y, n=2)
    spread = np.ptp(y)
    return (
        c.min() > 0.1 * c.max()
        and np.max(abs(np.diff(c, n=2))) > 1.0e-6 * spread
        and np.max(abs(np.diff(c, n=3))) < 0.02 * spread
    )


def verify(s):
    """Cross-check the screen on oblique lines before buying pair probes."""
    if getattr(s, "local_checks", 0):
        return False
    i = np.arange(s.n)
    for vec in (np.sin(1.71 * i + 0.6), np.cos(2.67 * i + 1.2)):
        test = s.batch(0.5 + np.linspace(-0.4, 0.4, 7)[:, None] * vec)
        s.local_checks = getattr(s, "local_checks", 0) + len(test)
        if getattr(s, "shared_rays", None):
            s.shared_rays.append(test)
        if not stable(test):
            return False
    if len(getattr(s, "shared_rays", [])) == 3:
        from ._fractional import shared

        s.curved_line = s.curved_line or s.attempt(s.remaining, shared, s.shared_rays)
    if getattr(s, "curved_line", False):
        from ._fractional import attempt

        if attempt(s):
            return True
    before = s.best
    at = s.ne
    s.attempt((s.n + 3) * s.n // 2 + 115 * s.n, constrained)
    s.metric_calls = s.ne - at
    return s.best < before


def block_quadratic(s, blocks):
    if not blocks or len(blocks) < 2:
        return False
    n = s.n
    x = np.full(n, 0.5)
    for k, d in enumerate([np.cos(1.9 * np.arange(n)), np.sin(3.5 * np.arange(n))]):
        y = s.batch(x + np.linspace(-0.42, 0.42, 6)[:, None] * d)
        if (
            not np.isfinite(y).all()
            or np.ptp(y) <= 0
            or np.max(abs(np.diff(y, 3))) > 1.0e-9 * np.ptp(y)
        ):
            return
    center = s.test(x)
    plus = s.batch(x + 0.25 * s.eye)
    minus = s.batch(x - 0.25 * s.eye)
    H = (plus - center) + (minus - center)
    g = (plus - minus) * 0.125
    mats = []
    for ids in blocks:
        A = np.diag(H[ids])
        for i in range(1, len(ids)):
            t = s.batch(x + 0.25 * (s.eye[ids[:i]] + s.eye[ids[i]]))
            A[:i, i] = A[i, :i] = (t - plus[ids[i]]) - (plus[ids[:i]] - center)
        mats.append(A)

    def solve(G):
        return np.concatenate(
            [np.linalg.lstsq(A, G[ix], rcond=1e-12)[0] for ix, A in zip(blocks, mats)]
        )

    step = solve(g)
    key = np.concatenate(blocks)
    z = x.copy()
    z[key] -= step
    s.test(z)
    if max(abs(step)) > 0.5:
        return
    return True


def sparse_model(s, d, y, h=0.33, tol=2.0e-10, extra=7):
    """Recover a nearly block-diagonal quadratic using paid parent responses.

    A displacement at a shared endpoint gives each row sum against
    a fixed direction. Interrogate one row of each suspected group,
    then fit unresolved couplings against the parent population and
    the row sums. A separate check catches missing or weak links.
    """
    import scipy.linalg as la

    n = s.n
    x = np.full(n, 0.5)
    center = y[len(y) // 2]
    scale = np.ptp(y)
    plus, minus = s.batch(x + h * np.vstack([s.eye, -s.eye])).reshape(2, n) - center
    H = plus + minus
    g = (plus - minus) / 2
    if (
        n >= 64
        and s.budget < 1500 * s.population.size
        and np.min(H) > 1.0e-12 * np.max(abs(H))
    ):
        # Offer a damped diagonal step before measuring the off-diagonal links.
        s.test(x - 0.85 * h * g / H)
    t = 0.43 * d / h
    a = np.where(t > 0.0, 1.0, -1.0)
    B = s.batch(x + h * (t - a[:, None] * s.eye))
    w = (y[-1] - B + np.where(a > 0, minus, plus)) * a - H * t
    level = max(max(abs(H)), max(abs(w)), scale)
    ix = np.flatnonzero(abs(w) > tol * level)
    known = np.diag(H)
    free = []

    while len(ix) > 1:
        v = np.argmax(abs(w[ix]))
        i = ix[v]
        ix = np.delete(ix, v)
        val = s.batch(x + h * (s.eye[i] + s.eye[ix])) - center - plus[i] - plus[ix]
        known[ix, i] = val
        known[i, ix] = val
        active = abs(val) > tol * level
        a = ix[active]
        if len(a) > 18:
            return False
        ix = ix[~active]
        if len(a) > 1:
            j, k = np.triu_indices(len(a), 1)
            free.extend(zip(a[j], a[k]))

    if free:
        i, j = np.array(free).T
        order = np.unique(np.r_[i, j])
        A = (s.eye[i] * t[j, None] + s.eye[j] * t[i, None]).T
        rhs = w - (known @ t - H * t)
        if len(i) > max(50, 5 * n):
            return False
        P = A[order]
        q = rhs[order]
        X = (s.population.points - x) / h
        Y = s.population.costs
        trial = max(0, len(i) + extra - len(Y) - np.linalg.matrix_rank(P))
        if trial > 0:
            rng = np.random.default_rng(714)
            Z = rng.uniform(-0.48, 0.48, (trial, n))
            X = np.vstack([X, Z / h])
            Y = np.r_[Y, s.batch(x + Z)]
        U = X[:, i] * X[:, j]
        W = Y - center - X @ g - 0.5 * np.sum(X * (X @ known), axis=1)
        L = np.vstack([P, U])
        u = np.r_[q, W]
        fit, res, rank, sv = la.lstsq(L, u)
        known[i, j] = fit
        known[j, i] = fit
        if rank != len(i) or la.norm(L @ fit - u) > 1.0e-8 * level:
            return False
    if not np.isfinite(known).all():
        return False
    z = _bounded_minimum(known / (h * h), g / h)
    Z = np.random.default_rng(571).uniform(-0.455, 0.455, (3, n))
    V = Z / h
    predicted = V @ g + 0.5 * np.sum(V * (V @ known), axis=1)
    if np.max(abs(s.batch(x + Z) - center - predicted)) > 2.0e-9 * level:
        return False
    s.test(z)
    return True
