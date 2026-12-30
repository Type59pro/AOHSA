"""Infer a shared quadratic trend below a fractional power.

Only observed values enter the model. Its lower bound gives a candidate,
never an objective value. Test the fit on independent rays and check that
the vertex and the cusp nearly coincide before local refinement.
"""

import numpy as np
from scipy.optimize import least_squares

from .._search import UnreliableModel


def changing(s, h):
    """Look for a positive but nonconstant shape in measured curvatures."""
    if not np.isfinite(h).all():
        return False
    e = np.linalg.eigvalsh(h)
    if np.min(e) <= 1.0e-4 * np.max(abs(e)):
        return False
    a = h / np.linalg.norm(h, axis=(1, 2))[:, None, None]
    return bool(np.linalg.norm(a - a[0]) > 1.0e-4)


def curved(v):
    """Reject polynomials, nonsmooth profiles and poorly resolved fifth differences."""
    wide = v[::8]
    c = np.diff(v, n=2)
    span = np.ptp(v)
    d5 = np.max(abs(np.diff(wide, n=5)))
    d7 = np.max(abs(np.diff(wide, n=7)))
    if not (
        c.min() > 0.5 * c.max()
        and np.max(abs(np.diff(c, n=3))) < 1.0e-7 * span
        and d5 > 1.0e-9 * span
        and d7 > max(1.0e-11 * span, 1.0e-5 * d5)
    ):
        return False
    u = np.linspace(-1, 1, len(v))
    a = root2(u, v)
    if a is not None and a[8] < 1.0e-9:
        return True
    b, err = logarithm(u, (v - v[len(v) // 2]) / span)
    return bool(b[1] > 0 and err < 1.0e-8)


def short_line(s, y):
    """An existing convex slice can also support a five-parameter test."""
    c = np.diff(y, n=2)
    if min(c) < 0.5 * max(c) or max(abs(np.diff(c, n=3))) < 1.0e-7 * np.ptp(y):
        return False
    fit = root4(np.linspace(-1, 1, 7), y)
    return fit is not None and fit[8] < 1.0e-10


def attempt(s):
    n = s.n
    cost = 16 * (n + int(0.32 * n) + 3) + n * (n + 1) // 2 + 14 * n + 259
    if getattr(s, "root_calls", 0) or n < 6 or n > 256 or cost > s.remaining:
        return False
    start = s.ne
    with s.numerics(), s.stage("fractional"):
        result = s.attempt(cost, find)
    s.root_calls = s.ne - start
    s.root_order = int(result or 0)
    return bool(result)


def rays(n, extra=0.35):
    rng = np.random.default_rng(21273)
    # Lines centered at the box midpoint, dense directions avoid tiny signals.
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    Q *= 0.49 / np.amax(abs(Q), axis=1)[:, None]
    K = int(n * extra) + 3
    return np.vstack((Q, rng.uniform(-0.48, 0.48, (K, n))))


def root2(t, y):
    span = np.ptp(y)
    ref = y[len(y) // 2]
    if not (span > 0):
        return
    z = (y - ref) / span
    M = np.array([2 * z, 2 * z * t, 2 * z * t * t] + [t**i for i in range(5)]).T
    a, _, rank, ev = np.linalg.lstsq(M, z**2, rcond=1.0e-13)
    if rank < 8:
        return
    q0 = a[0] * span + ref
    g = a[1] * span
    p = a[2] * span
    h0 = ref - q0
    h1 = (a[4] + 2 * a[0] * a[1]) * span**2
    h2 = (a[5] + 2 * a[0] * a[2] + a[1] ** 2) * span**2
    h3 = (a[6] + 2 * a[1] * a[2]) * span**2
    h4 = (a[7] + a[2] ** 2) * span**2
    if h0 <= 0 or p <= 0 or h4 <= 0:
        return
    return np.array(
        [
            q0,
            g,
            p,
            h0,
            h1,
            h2,
            h3 / p,
            h4 / p**2,
            abs(M @ a - z**2).max(),
            ev[0] / ev[-1],
        ]
    )


def logarithm(t, u, alpha=0.25):
    if len(t) > 40:
        scale = t[1] - t[0]
        r = np.arange(-6, 7)
        w = np.linalg.solve(r[None, :] ** np.arange(13.0)[:, None], np.eye(13)[1])
        d = np.correlate(u, w, "valid") / scale
        u, t = u[6:-6], t[6:-6]
    else:
        # Barycentric coefficients on extrema of a Chebyshev polynomial
        w = np.ones(len(t))
        w[[0, -1]] *= 0.5
        w[::2] *= -1
        M = t[:, None] - t[None, :]
        D = (w[None, :] / w[:, None]) / (M + np.eye(len(t)))
        d = (D @ (u[:, None])).ravel() - D.sum(axis=1) * u
        u, t, d = u[1:-1], t[1:-1], d[1:-1]

    B = np.column_stack((d, t * d - alpha * u, t * t * d - 2 * alpha * t * u))
    Q = np.linalg.qr(np.vander(t, 4), mode="complete")[0][:, 4:]
    mat = Q.T @ B
    p = np.linalg.lstsq(mat[:, 1:], -mat[:, 0], rcond=None)[0]
    return p, abs(mat[:, 0] + mat[:, 1:] @ p).max()


def root4(t, y, a0=None):
    span = np.ptp(y)
    ref = y[len(y) // 2]
    if not span > 0:
        return
    u = (y - ref) / span
    D = np.array([t, t * t]).T

    # Fit a positive branch with the measured center held fixed.
    def fun(p, jac=False):
        w = D @ p[3:]
        v = np.maximum(1.0e-6, w + 1)
        a = v**0.25
        b = 0.25 * a / v
        c = a - 1 + b * (w + 1 - v)
        if jac:
            return np.column_stack((D, c, p[2] * b[:, None] * D))
        return D @ p[:2] + p[2] * c - u

    c0, c1 = np.linalg.lstsq(D, u, rcond=None)[0]
    a, b, v = c0, c1, 1.0 if a0 is None else a0 / span
    init = [a, b * 0.7, v, 0, 1.0]
    if len(t) == 17 and a0 is None:
        params, _ = logarithm(t, u)
        raw = 1 + D @ params
        if np.min(raw) > 0.001 and params[1] > 0:
            s1, s2, s3 = np.linalg.lstsq(
                np.column_stack((D, raw**0.25 - 1)), u, rcond=None
            )[0]
            if s3 > 0:
                init = [s1, s2, s3, *params]
    opt = least_squares(
        fun,
        init,
        jac=lambda p: fun(p, 1),
        max_nfev=55,
        gtol=1e-14,
        ftol=1e-14,
        xtol=1e-14,
    )
    g, r, h0 = opt.x[:3] * span
    v = h0**4 * opt.x[3:]
    if h0 <= 0 or r <= 0:
        return
    return np.array(
        [ref - h0, g, r, h0, v[0], v[1], 0.0, v[1] / r, abs(opt.fun).max(), opt.nfev]
    )


def shared(s, lines):
    """After eliminating three nuisance terms on each ray, two coefficients
    vary affinely with a shared unknown offset. Check whether their ratio
    d/q² can agree on a third line at any intersection of the first two.
    """
    t = np.linspace(-1.0, 1.0, 7)
    lines = np.asarray(lines)
    lines = (lines - lines[:, [3]]) / np.max(np.ptp(lines, axis=1))

    # Residuals vanish at t=0, so eliminate the corresponding row.
    Q = np.linalg.qr(np.array([t, t * t, t**3, t == 0]).T, mode="complete")[0][:, 4:]
    C = (
        np.stack(
            (2 * t * lines, 2 * t * t * lines, np.broadcast_to(t**4, lines.shape)),
            axis=1,
        )
        @ Q
    )
    R = np.stack((lines**2, 2 * lines), axis=1) @ Q
    coef = R @ np.linalg.inv(C)
    q, d = coef[:, :, 1], coef[:, :, 2]

    def eq(a, b):
        return np.convolve(d[a], np.convolve(q[b], q[b])) - np.convolve(
            d[b], np.convolve(q[a], q[a])
        )

    roots = np.roots(eq(0, 1)[::-1])
    best = np.inf
    for r in roots:
        if not np.isreal(r) or r.real <= 0:
            continue
        z = r.real
        a = q[:, 0] + z * q[:, 1]
        if a.min() <= 0:
            continue
        k = (d[:, 0] + z * d[:, 1]) / a**2
        if np.min(k) <= -1:
            continue
        best = min(best, np.ptp(k) / max(np.max(abs(k)), 1))
    return bool(best < 1.0e-5)


def focus(s, x, scale, floor, compact=False):
    # Minimize on a line. Check the point's neighbors at representable spacing.
    def test(t):
        return s.test(x + t * u)

    h = min(0.003, 0.35 * np.min(np.minimum(x, 1 - x)))
    if h < 1.0e-10:
        return
    a = s.batch(x + h * s.eye)
    b = s.batch(x - h * s.eye)

    k = np.argmax(np.maximum(a, b))
    u = s.eye[k]
    lo, hi = -h, h
    gr = (np.sqrt(5) - 1) * 0.5
    p, q = hi - gr * (hi - lo), lo + gr * (hi - lo)
    yp, yq = test(p), test(q)
    for _ in range(86):
        if yp < yq:
            hi = q
            q = p
            yq = yp
            p = hi - gr * (hi - lo)
            yp = test(p)
        else:
            lo = p
            p = q
            yp = yq
            q = lo + gr * (hi - lo)
            yq = test(q)
        if hi - lo < 1.0e-17:
            break
    w = s.x.copy()
    for jumps in (1, 3, 12, 100, 1000, 1.0e4):
        off = jumps * np.spacing(w) * s.eye
        s.batch(w + off)
        s.batch(w - off)
        if abs(s.best - floor) < (5.0e-10 if compact else 1.0e-12) * scale:
            return
    # A changed rounding grid can recover a point lost at the first crossing.
    if abs(s.best - floor) < 1.0e-9 * scale:
        return
    for index in np.argsort(-np.maximum(a, b))[1:4]:
        x = s.x.copy()
        u = s.eye[index]
        # A perturbation before the second, local crossing reduces repeated ties.
        x = x + 1.0e-9 * s.eye[k]
        lo, hi = -1.0e-6, 1.0e-6
        p, q = hi - gr * (hi - lo), lo + gr * (hi - lo)
        yp, yq = test(p), test(q)
        for _ in range(51):
            if yp < yq:
                hi = q
                q = p
                yq = yp
                p = hi - gr * (hi - lo)
                yp = test(p)
            else:
                lo = p
                p = q
                yp = yq
                q = lo + gr * (hi - lo)
                yq = test(q)
        if abs(s.best - floor) < 1.0e-9 * scale:
            return


def simplify(t, Y, fits, mode):
    # Fit one background and one dominant-root ratio jointly.

    if mode == 4:
        good = np.array([a is not None and a[8] < 1e-10 for a in fits])
        if good.sum() < 2:
            return fits
        ref = np.median(np.array([a for a, ok in zip(fits, good) if ok]), axis=0)
        a0 = ref[3]
        k = ref[7]
        a, g = t[None, :], (t * t)[None, :]
        init = np.linalg.lstsq(np.column_stack([t, t * t]), Y.T, rcond=None)[0]
        B = init[0]
        Q = init[1] / (1.0 + k / (4 * a0**3))
        first = np.zeros(len(Y))
        for i in range(20):
            X = a0**4 + np.outer(first, t) + np.outer(k * Q, t * t)
            m = np.maximum(X, 0.05 * a0**4)
            v = m**0.25
            w = 0.25 * v / m
            err = -a0 + np.outer(B, t) + np.outer(Q, t * t) + v + w * (X - m) - Y
            J = np.stack([a + 0 * w, g * (1 + k * w), a * w], axis=-1)
            step = (np.linalg.pinv(J) @ err[:, :, None]).squeeze(2)
            B -= step[:, 0]
            Q -= step[:, 1]
            first -= step[:, 2]
            if abs(step).max() < 1.0e-13:
                break
        return [
            np.array([-a0, b, q, a0, f, k * q, 0, k, r, 20])
            for b, q, f, r in zip(B, Q, first, np.max(abs(err), axis=1))
        ]

    ok = np.asarray([a is not None and a[8] < 1.0e-9 for a in fits])
    if ok.sum() < 3:
        return fits
    F = np.asarray([f for f, o in zip(fits, ok) if o])
    y = Y[ok]
    a0, k = np.median(F[:, [3, 7]], axis=0)
    # Remove terms t, t^2, t^3 with a fixed projection.
    H = np.linalg.qr(np.array([t, t**2, t**3]).T, mode="complete")[0][:, 3:]

    def dot(z):
        return z @ H

    yb = dot(y * y)
    ya = dot(2 * y)
    yg = dot(-2 * t * y)
    yp = dot(-2 * t * t * y)
    rr = t**4 @ H
    b = F[:, 1]
    q = F[:, 2]
    for it in range(6):
        v = yp - 2 * (k - 1) * np.outer(q, rr)
        residual = (
            yb
            + a0 * ya
            + b[:, None] * yg
            + q[:, None] * yp
            - (k - 1) * np.outer(q * q, rr)
        )
        G = np.stack([yg, v], axis=-1)
        S = np.stack([ya, -np.outer(q * q, rr), residual], axis=-1)
        coef = np.linalg.pinv(G) @ S
        rest = (S - G @ coef).reshape(-1, 3)
        delta = np.linalg.lstsq(rest[:, :2], -rest[:, 2], rcond=None)[0]
        d = coef @ np.r_[delta, 1]
        b -= d[:, 0]
        q -= d[:, 1]
        a0 += delta[0]
        k += delta[1]
    values = y + a0 - np.outer(b, t) - np.outer(q, t * t)
    h1, h2, h3 = np.linalg.lstsq(
        np.stack([t, t**2, t**3], axis=1),
        (values**2 - a0 * a0 - k * np.outer(q * q, t**4)).T,
        rcond=None,
    )[0]
    ans = [None] * len(fits)
    for i, row in zip(np.flatnonzero(ok), zip(b, q, h1, h2, h3, F[:, 8], F[:, 9])):
        v, w, o, p, z, res, c = row
        ans[i] = np.array([-a0, v, w, a0, o, p, z / w, k, res, c])
    return ans


def round_fit(s, V, pilot, t, offset, length=6):
    """Fit the common quadratic curvature using projected line residuals.

    After squaring, the shared parameters are linear. Eliminate the
    four local coefficients on each line before pooling the equations.
    """
    n = s.n
    m = len(pilot)
    unit = np.median(np.ptp(pilot, axis=1))
    if not unit > 0:
        return
    if getattr(s, "small_radial", 0) == 1:
        length = 5
    T = np.linspace(-1.0, 1.0, length + (length % 2 == 0))
    if getattr(s, "small_radial", 0) == 2:
        T = np.array([-1.0, -0.57, -0.32, 0.52, 1.0])
    T = T[T != 0.0]
    X = V[m:n]
    B = (s.batch(0.5 + (X[:, None] * T[:, None]).reshape(-1, n)) - offset).reshape(
        len(X), -1
    )
    Y = list(pilot / unit) + list(B / unit)
    T1 = [t] * m + [T] * (n - m)
    A = []
    b = []
    data = []
    for h, y, w in zip(T1, Y, np.sum(V[:n] ** 2, axis=1)):
        q = h * h * w
        G = np.column_stack([2 * y, 2 * y * q, q * q])
        P = np.column_stack([2 * y * h, h, h * h, h**3])
        F = np.column_stack([G, y * y])
        R = np.linalg.lstsq(P, F, rcond=None)[0]
        Z = F - P @ R
        A.append(Z[:, :3])
        b.append(Z[:, 3])
        data.append(R[0])
    C, res, rank, sv = np.linalg.lstsq(np.vstack(A), np.hstack(b), rcond=1.0e-11)
    q0, p, beta = C
    g = np.asarray(data) @ np.r_[-C, 1.0]
    grad = np.linalg.solve(V[:n], g)
    x = -0.5 * grad / p
    floor = offset + unit * (q0 + 0.5 * x @ grad)
    if p <= 0 or beta <= 0 or rank != 3 or np.max(abs(x)) > 0.49:
        return
    v = s.test(0.5 + x)
    if abs(v - floor) > unit * 0.025:
        return
    focus(s, 0.5 + x, unit, floor, compact=True)
    if abs(s.best - floor) < unit * 1.0e-7:
        return 2


def find(s, compact=False, short=False):
    """Use pilot lines before spending an order n² allowance on mixed terms."""
    n = s.n
    t = np.cos(np.linspace(-np.pi, 0, 17))
    t[8] = 0.0
    V = rays(n, 0.32)
    offset = s.test(np.full(n, 0.5))
    if not np.isfinite(offset):
        return

    def sample(lines):
        pts = (0.5 + lines[:, None, :] * t[t != 0][None, :, None]).reshape(-1, n)
        values = s.batch(pts).reshape(len(lines), -1)
        if not np.isfinite(values).all():
            raise UnreliableModel
        return np.insert(values, len(t) // 2, offset, axis=1) - offset

    pilot = sample(V[:2])
    # A nearly quadratic pilot can yield spurious radical fits.
    U = np.column_stack([t, t * t])
    part = U @ np.linalg.lstsq(U, pilot.T, rcond=None)[0]
    if abs(part - pilot.T).max() < 1.0e-6 * np.max(np.ptp(pilot, axis=1)):
        return
    mode = 0
    for y in pilot:
        a = root2(t, y)
        if a is not None and a[8] < 2.0e-11:
            mode = 2
            break
        a = root4(t, y)
        if a is not None and a[8] < 1.0e-10:
            mode = 4
            break
    if not mode:
        # A small component can lead to very flat tangents on a line.
        # Use a different initial amplitude without spending another call.
        for y in pilot:
            a = root4(t, y, np.ptp(y) * 0.18)
            if a is not None and a[8] < 1.0e-10:
                mode = 4
                break
        if not mode:
            return
    if mode == 2 and getattr(s, "isotropic", False):
        if s.attempt(s.remaining, round_fit, V, pilot, t, offset):
            return 2
    if compact and mode == 4:
        # Once the scaling of the fractional power is known, each additional
        # line has just two polynomial coefficients and one radial slope.
        unit = np.median(np.ptp(pilot, axis=1))
        if unit <= 0:
            raise UnreliableModel
        V = V[: n + 2]
        fits = [root4(t, row / unit) for row in pilot] + [None] * (len(V) - 2)
        keep = [0, 4, 6, 8, 10, 12, 16]
        t = t[keep]
        Y = np.vstack([pilot[:, keep], sample(V[2:])]) / unit
    else:
        if short and mode == 2:
            keep = np.rint(np.linspace(0, 16, 11)).astype(int)
            V = V[: n + 2]
            pilot = pilot[:, keep]
            t = t[keep]
        cost = np.vstack([pilot, sample(V[2:])])
        unit = np.median(np.ptp(cost, axis=1))
        if unit <= 0:
            return
        Y = cost / unit
        if mode == 2:
            fits = [root2(t, y) for y in Y]
        else:
            fits = [None] * len(Y)
            count = 0
            for i, y in enumerate(Y):
                x = root4(t, y)
                if x is not None and x[8] < 1e-10:
                    count += 1
                    fits[i] = x
                    if count >= 5:
                        break
            if count < 2:
                return
    fits = simplify(t, Y, fits, mode)
    ok = np.asarray([a is not None and a[8] < 1.0e-9 and a[2] > 0 for a in fits])
    fit = np.array([a for a, r in zip(fits, ok) if r])
    if len(fit) < n + 1:
        return
    L = V[ok]
    q0, g, p, h0, h1, h2, lin, scale, _, _ = fit.T
    c0 = np.median(q0)
    a0 = np.median(h0)
    if a0 <= 0 or np.ptp(q0) > max(1.0e-8, 1.0e-5 * abs(c0)):
        return
    vec = np.stack([g, h1, lin], axis=1)
    terms, _, rank, _ = np.linalg.lstsq(L, vec, rcond=None)
    if rank < n or np.max(abs(L @ terms - vec)) > 1.0e-6 * max(1, abs(vec).max()):
        return
    grad, first, cross = terms.T
    k = np.median(scale)
    if k <= 0:
        return
    if mode == 2:
        Z = np.stack([p, lin * lin, lin * h1, h1 * h1], axis=1)
        norm = np.maximum(1.0e-28, np.linalg.norm(Z, axis=0))
        coef = np.linalg.lstsq(Z / norm, h2, rcond=1.0e-10)[0] / norm
        if np.max(abs(Z @ coef - h2)) > 1.0e-6 * max(1, abs(h2).max()):
            return

    def evaluate(U):
        plus = (s.batch(0.5 + U) - offset) / unit - c0 - U @ grad
        if not np.isfinite(plus).all():
            raise UnreliableModel
        odd = U @ first
        if mode == 2:
            b = U @ cross
            c = coef[0] + 2 * plus + b
            r = (
                plus**2
                - a0**2
                - coef[1] * b * b
                - coef[2] * b * odd
                - coef[3] * odd * odd
                - odd
            )
            return 2 * r / (c + np.sqrt(c * c + 4 * (k - 1) * r))
        z = np.full(len(U), a0)
        for _ in range(14):
            z -= (z**4 + k * (z - plus) - (a0**4 + odd)) / (4 * z**3 + k)
        return plus - z

    ii, jj = np.triu_indices(n, 1)
    base = s.eye * 0.27
    query = np.vstack([base, base[ii] + base[jj]])
    qv = evaluate(query)
    M = np.diag(qv[:n])
    M[ii, jj] = M[jj, ii] = 0.5 * (qv[n:] - M[ii, ii] - M[jj, jj])
    dual = s.eye / 0.27
    M = dual @ M @ dual.T
    if np.max(abs(p - np.sum((L @ M) * L, axis=1))) > 1.0e-6:
        return
    np.linalg.cholesky(M)
    x = -0.5 * np.linalg.solve(M, grad)
    if np.max(abs(x)) >= 0.5:
        return

    def predict(U):
        q = np.sum((U @ M) * U, axis=1)
        odd = U @ first
        if mode == 2:
            b = U @ cross
            rad = (
                a0 * a0
                + odd
                + coef[0] * q
                + coef[1] * b * b
                + coef[2] * b * odd
                + coef[3] * odd * odd
                + b * q
                + k * q * q
            )
        else:
            rad = a0**4 + odd + k * q
        return c0 + U @ grad + q + abs(rad) ** (1 / mode)

    U = np.random.default_rng(453).uniform(-0.4, 0.4, (6, n))
    checks = (s.batch(0.5 + U) - offset) / unit
    if not np.isfinite(checks).all() or np.max(abs(predict(U) - checks)) > 2.0e-6:
        return
    floor = offset + unit * (c0 + 0.5 * x @ grad)
    y = s.test(0.5 + x)
    if not np.isfinite(y) or abs(y - floor) > 0.05 * unit:
        return
    if compact and mode == 4:
        normal = first + 2 * k * (M @ x)
        if np.max(abs(normal)) > 0:
            # The fourth power of the residual estimates the signed distance
            # up to reflection. Probe both orientations before refining.
            for i in np.argsort(-abs(normal))[:3]:
                if abs(s.best - floor) < 1.0e-12 * unit:
                    return mode
                if normal[i] == 0:
                    break
                h = ((s.best - floor) / unit) ** 4 / abs(normal[i])
                if not 0 < h < 1.0e-4:
                    break
                s.batch(s.x + np.array([-h, h])[:, None] * s.eye[i])
            for h in [1.0, 2.0, 4.0, 8.0]:
                if abs(s.best - floor) < 1.0e-12 * unit:
                    return mode
                delta = h * np.spacing(s.x) * s.eye
                s.batch(s.x + np.vstack([delta, -delta]))
    focus(s, 0.5 + x, unit, floor)
    if abs(s.best - floor) < 1.0e-6 * unit:
        return mode
