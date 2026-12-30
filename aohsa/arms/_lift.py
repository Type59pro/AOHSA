"""Lift projected centers, then refine radial and fractional cusps."""

import numpy as np
from scipy.linalg import null_space, qr
from scipy.special import logsumexp

from .._local import bfgs, gradient
from ._cusp import refine
from ._mixture import Scores, choosefit, prepared, step, unpack
from ._sheet import Sheet, get, promising


def candidates(R, u):
    _X, _y, _XT, _Y, V, _k, scale = prepared(R)
    c, _a, b, _h = unpack(u, len(V))
    Q = R.center + scale * c @ V @ R.directions
    E = scale * np.sqrt(b)[:, None] * R.normal
    return np.stack([Q + E, Q - E], axis=1).reshape(-1, R.d)


def improve(R, u, s, shots=420):
    Q = Scores(R)
    V = Q.V
    p = Q.n
    gate = Sheet(s, R.center, R.normal, R.directions)
    X = R.X @ V.T
    X /= Q.scale
    y = R.y
    a = Q.X
    rng = np.random.default_rng(4356)
    for i in range(3):
        vs, al, _b, _c = unpack(u, p)
        maxscore = np.argmax(al)
        count = shots // 3
        dirs = np.vstack([vs, np.eye(p)[: Q.k], -np.eye(p)[: Q.k]])
        w = dirs[rng.integers(0, len(dirs), count)]
        w[: count // 4] = vs[maxscore]
        w += rng.uniform(0.01, 0.27, (len(w), 1)) * rng.normal(size=w.shape)
        w *= (0.95 / np.maximum(np.linalg.norm(w, axis=1), 0.4))[:, None]
        z = w @ V @ R.directions * Q.scale
        edge = (0.485 - np.max(abs(R.center - 0.5))) / np.max(abs(z), axis=1)
        Z = w * (np.minimum(1, edge) * rng.uniform(0.56, 1.0, count))[:, None]
        g = gate.log(Q.scale * Z @ V, check=False)
        cur = np.column_stack([Z, np.zeros(count)])
        y = np.concatenate([y, g])
        a = np.vstack([a, cur])
        sub = np.r_[np.arange(min(Q.limit * 2, len(R.y))), np.arange(len(R.y), len(y))]
        u, loss = step(a[sub], y[sub], u, 100)
    return u, loss


def radial_step(s, h=1.0e-8, m=5):
    # A few opposed offsets estimate the missing radial intercept and slope.
    # Measure the other coordinates with one extra point per direction.
    x = s.x.copy()
    y = s.best
    U = s.eye[:m]
    P = np.vstack([s.eye, -U, 2 * U, -2 * U])
    d = s.batch(x + h * P) - y
    if not np.all(np.isfinite(d)):
        return
    a, b, c, e = d[:m], d[s.n : s.n + m], d[s.n + m : s.n + 2 * m], d[s.n + 2 * m :]
    f = np.r_[a + b, (c + e) * 0.25]
    g = np.r_[a * a + b * b, (c * c + e * e) * 0.25] * 0.5
    z = f - f.mean()
    if z @ z <= 1.0e-40:
        return
    t = -z @ g / (z @ z)
    k = g.mean() + t * f.mean()
    if k <= 0:
        return
    # The normalized squared radius is affine in the unknown displacement.
    step = 0.5 * h * (d[: s.n] * (d[: s.n] + 2 * t) / k - 1)
    step[:m] = h * ((a - b) * (a + b + 2 * t)) / (4 * k)
    if np.isfinite(step).all() and np.linalg.norm(step) < 0.035:
        s.test(x - step)


def cone2(s, steps=13, tol=1.2e-15):
    h = 1e-07 if getattr(s, "short_jump", False) and 18 < s.n <= 64 else 0.000025
    for i in range(steps):
        x = s.x
        y = s.best
        h = min(h, 0.45 * np.min(np.minimum(x, 1.0 - x)))
        if h < tol:
            break
        d = np.array([h, h * 2])
        points = np.vstack([s.eye, -s.eye])
        v = s.batch((x + d[:, None, None] * points).reshape(-1, s.n)).reshape(2, 2, s.n)
        a = (v[:, 0] - y) / d[:, None]
        b = (v[:, 1] - y) / d[:, None]
        H = (a + b) / d[:, None]
        B = (a * a + b * b) / 2
        H = H.ravel()
        B = B.ravel()
        H0 = H - H.mean()
        offset = -(H0 @ B) / (H0 @ H0)
        scale = B.mean() + offset * H.mean()
        if scale <= 0:
            h *= 0.1
            continue
        p = (a - b) * (2 * offset + (a + b) * d[:, None]) / (4 * scale)
        step = np.mean(p, axis=0)
        mag = np.linalg.norm(step)
        if not np.isfinite(mag) or mag > max(1.0e3 * h, 0.09):
            break
        s.test(x - step)
        if s.best >= y:
            h *= 0.075
        else:
            h = max(1.0e-14, min(0.33 * h, 0.15 * mag))


def fine(R, u, s, extra=520, hq=0.55, only=False):
    Q = Scores(R)
    V = Q.V
    scale = Q.scale
    gate = Sheet(s, R.center, R.normal, R.directions)
    p = Q.n
    rng = np.random.default_rng(2460)
    X = np.empty((0, p + 1))
    y = np.array([])
    for i in range(3):
        v, a, _b, _c = unpack(u, p)
        dirs = np.vstack([v, np.eye(p), -np.eye(p)])
        count = extra // 3
        w = dirs[rng.integers(0, len(dirs), count)]
        w[: count // 4] = v[a.argmax()]
        w += rng.uniform(0.005, 0.26, (count, 1)) * rng.normal(size=w.shape)
        w *= (1.13 / np.maximum(np.linalg.norm(w, axis=1), 0.5))[:, None]
        z = w @ V @ R.directions * scale
        edge = (0.488 - np.max(abs(R.center - 0.5))) / np.max(abs(z), axis=1)
        Z = w * (np.minimum(1, edge) * rng.uniform(0.48, 1.0, count))[:, None]
        g = gate.log(scale * Z @ V, check=False)
        X = np.vstack([X, np.column_stack([Z, np.zeros(len(Z))])])
        y = np.r_[y, g]
        u, loss = step(X, y, u, 28)
    if only:
        return u, loss, X, y
    return u, loss


def outside(R, u, s, num=3, h=1.4e-10, lean=0):
    Q = Scores(R)
    V = Q.V
    scale = Q.scale
    gate = Sheet(s, R.center, R.normal, R.directions)
    p = Q.n
    k = Q.k
    rng = np.random.default_rng(1290)
    v, a, b, _c = unpack(u, p)
    A = null_space(V).T
    d = len(A)
    if d < 1:
        return candidates(R, u)
    # Use broad transverse chords. Both endpoints share the same
    # squared norm, so only the small unknown transverse displacement
    # enters their log-weight difference.
    H = A @ R.directions
    radius = min(0.083, 0.084 / np.max(abs(H)) / scale)
    sites = np.vstack(
        [np.zeros((1, p)), np.repeat(v, 24, axis=0), rng.normal(size=(90, p))]
    )
    sites += rng.normal(size=sites.shape) * rng.uniform(0.0, 0.18, (len(sites), 1))
    loc = sites @ V @ R.directions * scale
    cap = (
        0.494 - np.max(abs(R.center - 0.5)) - np.max(abs(H)) * scale * radius
    ) / np.max(abs(loc), axis=1)
    step = np.minimum(
        cap, 1.1 / np.maximum(0.8, np.linalg.norm(sites, axis=1))
    ) * rng.uniform(0.30, 1.0, len(cap))
    sites *= step[:, None]
    q = np.sum((sites[:, None, :] - v) ** 2, axis=-1) + b + radius**2
    phi = -q * a - 0.5 * np.log(q)
    weight = -np.exp(phi - logsumexp(phi, axis=1, keepdims=True))
    weight[:, 0] += 1
    B = weight * (2 * a + 1 / q)
    _, _, perm = qr(B.T, pivoting=True)
    indices = list(perm[:k])
    for _ in range(num):
        C = B[indices]
        t = B @ np.linalg.pinv(C.T @ C) @ B.T
        scores = t.diagonal().copy()
        scores[indices] = -1.0
        indices.append(np.argmax(scores))
    L = B[indices]
    P = scale * sites[indices] @ V
    dis = scale * radius * A
    x = P[:, None, :] + np.concatenate([dis, -dis])[None, :, :]
    if lean:
        if lean == 2:
            from ._sheet import jump2

            y = jump2(gate, x.reshape(-1, gate.n), h=1.0e-12).reshape(len(P), 2, d)
            g = (y[:, 0] - y[:, 1]) / (2 * radius)
        else:
            # A one-sided observation also determines displacement when
            # the observed common offset is included in the fitted model.
            if lean == 3:
                from ._sheet import jump2

                y = jump2(gate, x[:, :d].reshape(-1, gate.n), h=h).reshape(len(P), d)
            else:
                y = gate.log(x[:, :d].reshape(-1, gate.n), h=h, check=False).reshape(
                    len(P), d
                )
            base = _c + phi[indices, 0] - logsumexp(phi[indices], axis=1)
            g = (y - base[:, None]) / radius
        E = np.linalg.lstsq(L, g, rcond=1.0e-9)[0]
    else:
        y = gate.log(x.reshape(-1, gate.n), h=h, check=False).reshape(len(P), 2, d)
        g = (y[:, 0] - y[:, 1]) / (2 * radius)
        E = np.linalg.lstsq(L, g, rcond=1.0e-9)[0]
    if lean in (1, 3):
        for _ in range(5):
            Z = q[indices, None, :] - 2 * radius * E.T
            if np.min(Z) < 1.0e-10:
                break
            H = -a * Z - 0.5 * np.log(Z)
            H -= logsumexp(H, axis=-1, keepdims=True)
            pred = _c + H[:, :, 0]
            diff = (y - pred) / radius
            w = -np.exp(H)
            w[:, :, 0] += 1
            J = (w * (2 * a + 1 / Z)).transpose(1, 0, 2)
            r = E.copy()
            for i in range(d):
                E[:, i] += np.linalg.lstsq(J[i], diff[:, i], rcond=1.0e-9)[0]
            if np.max(abs(r - E)) < 1.0e-11:
                break
    elif hasattr(R, "rank") or R.d >= 40:
        # Solve the exact nonlinear chord equations when an unseen
        # displacement is large compared with the sampled offsets.
        for _ in range(4):
            shift = 2 * radius * E.T
            Z = q[indices, None, :] + np.array([-1.0, 1.0])[:, None, None, None] * shift
            if np.min(Z) < 1.0e-9:
                break
            H = -a * Z - 0.5 * np.log(Z)
            H -= logsumexp(H, axis=-1, keepdims=True)
            pred = (H[0, :, :, 0] - H[1, :, :, 0]) / (2 * radius)
            diff = g - pred
            w = -np.exp(H)
            w[:, :, :, 0] += 1
            J = np.mean(w * (2 * a + 1 / Z), axis=0).transpose(1, 0, 2)
            r = E.copy()
            for i in range(d):
                E[:, i] += np.linalg.lstsq(J[i], diff[:, i], rcond=1.0e-9)[0]
            if np.max(abs(r - E)) < 1.0e-10:
                break
    U = v @ V + E @ A
    b = b - np.sum(E * E, axis=1)
    b = np.maximum(0, b)
    primal = R.center + scale * U @ R.directions
    signs = scale * np.sqrt(b)[:, None] * R.normal
    return np.vstack([primal + signs, primal - signs])


def plane(s, x, h=1.0e-6):
    # Equalize the projected slope of a dominant cusp over a frame.
    rng = np.random.default_rng(3512)
    t = rng.normal(size=s.n)
    t /= np.linalg.norm(t)
    grad = gradient(s, x + h * t, h * 0.00005)
    g = grad / np.linalg.norm(grad)
    z = g + np.copysign(1.0, g.sum()) / np.sqrt(s.n)
    V = s.eye - 2 * np.outer(z, z) / (z @ z)
    return V, g


def root(s, x, g, floor, h):
    for i in range(18):
        a, b = s.batch([x - h * g, x + h * g])
        dl = (a - floor) ** 2
        dr = (b - floor) ** 2
        if dl + dr <= 0:
            break
        shift = h * np.clip((dl - dr) / (dl + dr), -0.96, 0.96)
        x = x + shift * g
        s.test(x)
        if h < 1e-16:
            break
        h *= 0.65 if abs(shift) > 0.7 * h else 0.075
    return x


def newstep(s, x, V, h, spread=7.0, count=9, terms=3):
    # Even and odd parts near a common square-root ridge and radial cusp.
    t = np.geomspace(1.0, spread, count)
    Y = s.batch((x + h * np.r_[t, -t][:, None, None] * V).reshape(-1, s.n)).reshape(
        2, len(t), len(V)
    )
    even = (Y[0] + Y[1]) * 0.5
    odd = (Y[0] - Y[1]) * 0.5
    mid = np.mean(even, axis=1)
    E = np.linalg.lstsq(
        t[:, None] ** np.array([0, 0.5, 1.0, 2.0, 2.5]), mid - mid[0], rcond=None
    )[0]
    floor = mid[0] + E[0]
    slope = E[2] / h
    P = [-0.5, 0.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    R = t[:, None] ** np.array(P[: terms + 1])
    C = np.linalg.lstsq(R, odd, rcond=None)[0]
    amount = np.linalg.lstsq(V, C[1], rcond=None)[0] / slope
    return amount, floor, slope


def polish_jump(s):
    # Check the homogeneity of the even part near the proposed center.
    x = s.x.copy()
    h = 1.0e-6
    t = np.array([-0.5, -1.0, -2.0, -4.0, 0.5, 1.0, 2.0, 4.0])
    D = s.eye[: min(6, s.n)]
    Z = s.batch((x + h * t[:, None, None] * D).reshape(-1, s.n)).reshape(8, -1)
    f = (Z[4:] + Z[:4]) * 0.5
    chord = np.median(np.diff(f, axis=0), axis=1)
    alpha = np.log2(max(1e-3, chord[2] / chord[0])) / 2
    if 0.27 < alpha < 0.8:
        V, g = plane(s, x)
        V -= V @ g[:, None] * g[None, :]
        V += 0.60 * g
        V /= np.linalg.norm(V, axis=1)[:, None]
        q0 = x
        for i, h in enumerate([1.7e-6, 2.3e-6, 3.7e-6]):
            count = min(
                (6 if 18 < s.n <= 34 else 8)
                if getattr(s, "short_jump", False) and i == 0
                else 10,
                (s.remaining - 260) // (2 * s.n),
            )
            if count < 6:
                break
            p, floor, m = newstep(s, q0, V, h, 32.0, count, 3)
            if m <= 0 or np.linalg.norm(p) > h * 0.4:
                break
            x = q0 - p
            s.test(x)
            x = root(s, x, g, floor, h * 0.01)
            if 18 < s.n <= 34 and i == 0 and getattr(s, "short_jump", False):
                Z = np.random.default_rng(2289).normal(size=(110, s.n))
                Z -= (Z @ g)[:, None] * g
                Z *= np.geomspace(1.0e-16, 1.0e-15, len(Z))[:, None]
                s.batch(x + Z)
            s.attempt(min(max(360, 5 * s.n + 30), s.remaining), refine)
            rng = np.random.default_rng(2289 + 33 * i)
            # Small offsets tangent to the estimated cusp.
            Z = rng.normal(size=(190, s.n))
            Z -= (Z @ g)[:, None] * g
            Z *= np.geomspace(1.0e-16, 6.0e-15, len(Z))[:, None]
            s.batch(x + Z)
            if s.n >= 50 and s.remaining > 400:
                Z = rng.normal(size=(320, s.n))
                x = s.x.copy()
                Z *= rng.uniform(1.0e-16, 2.0e-15, (len(Z), 1))
                s.batch(x + Z)
            q0 = s.x.copy() if getattr(s, "short_jump", False) else x
            if s.remaining < 300 * s.n and (
                not getattr(s, "short_jump", False)
                or i >= 1
                or s.remaining < 35 * s.n + 1200
            ):
                break
    else:
        s.attempt(min(s.remaining, 44 * s.n + 20), cone2, 11, 1.0e-15)
    return alpha


def consolidate(R, u):
    """Check a poor fit against all measured values on the sheet.

    A vanishing squared offset can suppress the derivative for a missing
    center. Move the weakest offsets off the boundary and let the data
    determine all component weights again.
    """
    from scipy.optimize import least_squares
    from ._mixture import pack, resp

    Q = Scores(R)
    X = np.vstack([Q.X, Q.XT])
    y = np.r_[Q.y, Q.Y]

    def residual(w):
        return resp(X, w) - y

    def jacobian(w):
        return resp(X, w, True)[1]

    def improve(w, cap):
        with np.errstate(over="ignore", under="ignore"):
            z = least_squares(
                residual,
                w,
                jacobian,
                method="lm",
                x_scale="jac",
                max_nfev=cap,
                ftol=1.0e-13,
                xtol=1.0e-13,
                gtol=1.0e-13,
            )
        return z.x, np.linalg.norm(z.fun) / np.sqrt(len(z.fun))

    v, a, b, c = unpack(u, Q.n)
    w, loss = improve(pack(v, a, np.maximum(b, 0.003), c), 235)
    if loss > 1.0e-8 and R.d < 24:
        # Find the least influential denominator term. Probe alternative
        # orientations in the existing fit without further evaluations.
        impact = []
        for j in range(1, len(a)):
            keep = np.arange(len(a)) != j
            impact.append(np.linalg.norm(residual(pack(v[keep], a[keep], b[keep], c))))
        j = 1 + np.argmin(impact)
        for vec in np.vstack([np.eye(Q.n), -np.eye(Q.n)]):
            U, A, B = v.copy(), a.copy(), b.copy()
            U[j] = 0.97 * vec
            A[j] = 6.0
            B[j] = 0.1
            z, err = improve(pack(U, A, B, c), 175)
            if err < loss:
                w, loss = z, err
            if loss < 1.0e-8:
                break
    return w, loss


def cross_sample(R, u, s, num=540, seed=2460, mag=1.0, margin=0.476):
    Q = Scores(R)
    V = Q.V
    p = Q.n
    scale = Q.scale
    gate = Sheet(s, R.center, R.normal, R.directions)
    rng = np.random.default_rng(seed)
    v, a, b, c = unpack(u, p)
    dirs = np.vstack([v, v, np.eye(p), -np.eye(p), np.zeros((4, p))])
    w = dirs[rng.integers(0, len(dirs), num)]
    w[: num // 5] = v[a.argmax()]
    w += rng.uniform(0.007, 0.35, (num, 1)) * rng.normal(size=w.shape)
    w *= (1.2 / np.maximum(np.linalg.norm(w, axis=1), 0.5))[:, None]
    z = w @ V @ R.directions * scale
    edge = 1.0 / np.maximum(
        1.0e-10,
        np.max(
            np.where(
                z > 0,
                z / np.maximum(0.0001, 0.5 + margin - R.center),
                -z / np.maximum(0.0001, margin + R.center - 0.5),
            ),
            axis=1,
        ),
    )
    Z = w * (np.minimum(mag, edge) * rng.uniform(0.45, 1.0, num))[:, None]
    g = gate.log(scale * Z @ V, check=False)
    X = np.column_stack([Z, np.zeros(num)])
    return np.vstack([X, Q.X, Q.XT]), np.r_[g, Q.y, Q.Y]


def refit(X, y, u, n=230):
    from scipy.optimize import least_squares
    from ._mixture import resp

    def res(w):
        return resp(X, w) - y

    def jac(w):
        return resp(X, w, True)[1]

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        sol = least_squares(
            res,
            u,
            method="lm",
            jac=jac,
            x_scale="jac",
            max_nfev=n,
            ftol=1.0e-13,
            xtol=1.0e-13,
            gtol=1.0e-13,
        )
        return sol.x, np.sqrt(np.mean(sol.fun**2))


def settle(s, R, u, num):
    """Recheck an uncertain center by extending chords toward the box faces.

    A narrow radial component can be nearly absent on a truncated slice.
    Its poorly constrained offset then causes the near-field fit to stall.
    Compare the existing start with one regularized away from flat terms.
    """
    from ._mixture import pack

    X, y = cross_sample(R, u, s, num)
    v, a, b, k = unpack(u, X.shape[1] - 1)
    z = pack(v, np.maximum(a, 0.3), np.maximum(b, 0.015), k)
    best = refit(X, y, z)
    if best[1] > 1.0e-8:
        other = refit(X, y, u)
        if other[1] < best[1]:
            best = other
    return best


def pipeline(s, R, quick=None):
    u, loss = choosefit(R)
    # Test both lifted centers before spending evaluations on correction.
    s.batch(candidates(R, u))
    if (
        loss > (2e-07 if quick and 34 < s.n <= 64 else 2.0e-7)
        and s.remaining > 105 * s.n + 4100
    ):
        gate = Sheet(s, R.center, R.normal, R.directions)
        number, size = (14, 280) if s.n <= 18 else (10, 415)
        T = s.attempt(s.remaining, get, g=gate, count=number, num=size)
        if T is not None:
            v, err = choosefit(T)
            if err < loss:
                R, u, loss = T, v, err
    if loss > (2e-07 if quick and 34 < s.n <= 64 else 2.0e-7):
        u, loss = improve(R, u, s, 282)
    if (
        quick
        and (34 < s.n <= 64 or 18 < s.n <= 34 and len(R.D) - len(R.W) >= 6)
        and loss < 1.0e-7
        and quick[0] < 30
    ):
        err = loss
    else:
        u, err = fine(R, u, s, quick[0] if quick else 294)
    if err > 2.0e-8 and len(R.D) >= 8:
        model = s.attempt(s.remaining, lambda _s: consolidate(R, u))
        if model is not None and model[1] < min(err, 0.000001):
            u, err = model
    if err > 2e-08 and 8 <= len(R.D) <= 13 and s.remaining > 4 * 240 + 116 * s.n + 1200:
        trial = s.attempt(4 * 240 + 1, settle, R, u, 240)
        if trial is not None and trial[1] < min(1.0e-8, 0.2 * err):
            u, err = trial
    if not quick and s.n >= 65 and s.remaining < 88 * s.n and err < 1.0e-8:
        quick = (0, 1)
    P = outside(
        R,
        u,
        s,
        quick[1] if quick else 2 if s.remaining > 108 * s.n else 1,
        lean=1 if quick else 0,
    )
    # Each center in the fitted plane can be lifted in two directions.
    s.batch(P)
    if err > 0.000005 and s.remaining > 72 * s.n:
        s.attempt(45 * s.n, bfgs, economical=True, working_set=True)
    if quick and 18 < s.n <= 64 and quick[0] < 30 and len(R.D) - len(R.W) < 6:
        s.attempt(s.n + 18, radial_step, 3e-08)
    s.short_jump = bool(quick)
    local = s.attempt(s.remaining, polish_jump)
    s.short_jump = False
    partial = quick and quick[0] < 30
    late = (
        not quick
        and np.count_nonzero(abs(R.normal) > 1.0e-8) < 0.76 * s.n
        and (local or 0) > 1.24
    )
    if (partial or late) and 18 < s.n <= 34 and s.remaining >= 280 * s.n + 4000:
        # A broad pilot can miss a weak direction. Confirm that a cusp
        # is centered before deciding whether to buy a fully paired frame.
        recovered = 0.32 < (local or 0) < 0.74
        if recovered:
            t = 2.0e-10 * s.eye[:8]
            x = s.x.copy()
            y = (s.batch(np.vstack([x + t, x - t])) - s.best).reshape(2, -1)
            recovered = np.median(abs(y[0] - y[1])) < 0.003 * np.median(y)
        if (len(R.D) - len(R.W) >= 6 and not recovered) or err > 2.0e-7:
            gate = Sheet(s, R.center, R.normal, R.directions)
            alt = s.attempt(s.remaining, get, g=gate, count=6, num=267)
            if alt is not None:
                return pipeline(s, alt, quick=(140, 1))
    return err < 5.0e-6


def recover(s):
    if getattr(s, "power_chain", False) and s.n > 32:
        from ._chain import banded, probe

        if s.attempt(17, probe, 80.0) and s.attempt(s.remaining, banded):
            return True
    from ._steep import noisy, steep

    if getattr(s, "weak_carrier", False):
        from ._modulation import recover as modulated

        if s.attempt(s.remaining, modulated):
            return True
    if noisy(s):
        from ._activity import ratios

        b, _, u, _ = np.median(ratios(s), axis=0)
        if s.n <= 18 and -2.48 < b < -1.68:
            s.weak_sheet = True
            if s.attempt(s.remaining, steep):
                return True
        if b > -2.48:
            # A near-stationary chord can exaggerate relative roundoff.
            # Recheck decaying residuals in a response-ordered frame.
            if (
                8 <= s.n <= 18
                and u < -0.50
                and s.population is not None
                and s.budget < 1500 * s.population.size
                and s.remaining > 15000
            ):
                from ._activity import canonical, suitable
                from ._paired import recover as paired

                q = canonical(s)
                if not noisy(q) and q.attempt(128, suitable) == 3:
                    return q.attempt(q.remaining, paired)
            return
        from ._chain import fill, probe

        if (
            s.n <= 32
            and s.attempt(17, probe, 1.0e4)
            and s.attempt(s.remaining, fill, 3)
        ):
            return True
        if s.n <= 55 and -6.75 < b < -3.7 and u > -0.5:
            s.weak_sheet = True
        got = s.attempt(s.remaining, steep)
        if got is not None:
            return got
    from ._activity import follow
    from ._carrier import pilot, recover_carrier

    harmonic = pilot(s)
    if s.n <= 112 and not harmonic:
        from ._activity import ratios

        b, _, u, _ = np.median(ratios(s), axis=0)
        if (
            8 <= s.n <= 55
            and -6.75 < b < -4.91
            and u > -0.46
            and s.remaining > 190 * s.n + 8000
            and not getattr(s, "scanned_sheet", False)
            and s.population is not None
            and s.budget < 1500 * s.population.size
        ):
            s.weak_sheet = True
            if s.attempt(s.remaining, steep):
                return True
        if (
            s.n <= 18
            and -11 < b < -5.85
            and u > -0.64
            and getattr(s, "bracket_cache", None) is None
        ):
            from ._modulation import possible
            from ._modulation import recover as modulated

            if possible(s) and s.attempt(s.remaining, modulated):
                return True
        if s.n <= 18 and -10 < b < -7.5 and -1.5 < u < -0.64:
            from ._parallels import recover as fit_planes

            if s.attempt(min(s.remaining, 7400), fit_planes):
                return True
        if (23 <= s.n <= 32 and -6.8 < b < -3.0) or (
            8 <= s.n <= 18 and -4.9 < b < -3.0 and u > -0.54
        ):
            # The local noise probe can be masked by a strong global trend.
            from ._chain import fill, probe

            if s.attempt(17, probe, 1.0e4) and s.attempt(s.remaining, fill, 3):
                return True
        if -7.5 < b < -1.6 and u < -3.25:
            from ._scatter import packets

            if s.attempt(s.remaining, packets):
                return True
        if s.n <= 18 and -6.4 < b < -1.6 and u < -2.0:
            from ._reflection import mirror

            if getattr(s, "simple_edge", False) or (
                s.n >= 6 and getattr(s, "bracket_cache", None) is None
            ):
                from ._fold import repeated

                if s.attempt(s.remaining, repeated):
                    return True
            elif getattr(s, "bracket_cache", None) is not None:
                from ._sheet import verify
                from ._fold import repeated

                change = s.attempt(40, verify, s.bracket_cache)
                if (
                    change is not None
                    and change < 2.0e-6
                    and s.attempt(s.remaining, repeated)
                ):
                    return True

            if s.attempt(min(s.remaining, 1100 * s.n), mirror, verify=True):
                return True
    # A short smooth segment can also belong to a folded surface.
    # Require two matching discontinuities before changing models.
    if harmonic and s.n <= 18 and promising(s):
        from ._sheet import bracket

        a = s.attempt(520, bracket)
        if a is not None:
            b = s.attempt(520, bracket, 1337)
            if b is not None:
                level = abs(a[2][1] - a[2][0])
                if abs(abs(b[2][1] - b[2][0]) - level) < 1.0e-6 * level:
                    from ._fold import repeated

                    return s.attempt(s.remaining, repeated)
            s.bracket_cache = a
            R = s.attempt(s.remaining, get, num=157, count=7)
            if R is not None:
                return pipeline(s, R)
    if not harmonic and promising(s):
        R = s.attempt(s.remaining, get, num=157 if s.n <= 18 else 209, count=7)
        if R is not None:
            return pipeline(s, R)
        if getattr(s, "major_fold", False):
            from ._fold import repeated

            return s.attempt(s.remaining, repeated)
        if getattr(s, "flat_jump", False):
            return
    if (
        s.n <= 18
        and s.remaining > 9000
        and s.population is not None
        and s.budget < 1500 * s.population.size
    ):
        from ._steep import stronger

        a = s.attempt(540, stronger, 443, 0.025, 1, True)
        if a is not None:
            s.bracket_cache = a
            R = s.attempt(s.remaining, get, num=450, count=12)
            if R is not None:
                return pipeline(s, R)
        if a is not None and s.remaining > 18000:
            from ._sheet import align, Sheet

            b = s.attempt(560, stronger, 526, 0.003, 1, True)
            if b is not None:
                fit = s.attempt(1200, align, *b, weak=True)
                if fit is not None:
                    R = s.attempt(4000, get, num=157, count=7, g=Sheet(s, *fit))
                    if R is not None:
                        return pipeline(s, R)
    from ._activity import suitable

    result = s.attempt(128, suitable)
    if harmonic and not result:
        return recover_carrier(s)
    return follow(s, result)


def explore(s):
    if s.population is None or not 8 <= s.n <= 160 or s.remaining < 145 * s.n + 2900:
        return False
    if getattr(s, "chord_residual", 1.0) < 3.2e-4:
        return False
    at = s.ne
    with s.stage("mixture"), s.numerics():
        from ._congruence import heterogeneous, separate

        if s.attempt(s.remaining, heterogeneous):
            s.jump_fit = bool(
                s.attempt(min(s.remaining - 60, 20 * s.n * (s.n + 1) + 9700), separate)
            )
            if not s.jump_fit and s.remaining > 320 * s.n and promising(s):
                R = s.attempt(s.remaining - 60, get, num=209, count=7)
                if R is not None:
                    s.jump_fit = bool(s.attempt(s.remaining - 60, pipeline, R))
                elif getattr(s, "major_fold", False):
                    from ._fold import repeated

                    s.jump_fit = bool(s.attempt(s.remaining - 60, repeated))
        else:
            s.jump_fit = bool(
                s.attempt(min(s.remaining - 60, max(27000, 450 * s.n + 12000)), recover)
            )
        if (
            not s.jump_fit
            and s.n <= 32
            and s.remaining > 655 * s.n
            and getattr(s, "chord_residual", 1.0) < 0.82
        ):
            from ._tails import narrow

            s.jump_fit = bool(s.attempt(s.remaining - 50, narrow))
    s.jump_calls = s.ne - at
    if s.jump_calls > 102:
        s.population.admit(s)
    return s.jump_fit


def design(s, R, u, cnt, hh, size=580, sigma=0.02):
    from ._mixture import resp
    from ._sheet import jump2

    Q = Scores(R)
    V = Q.V
    p = Q.n
    scale = Q.scale
    gate = Sheet(s, R.center, R.normal, R.directions)
    rng = np.random.default_rng(10917)
    v, a, b, c = unpack(u, p)
    U = np.vstack([v, v[a.argmax()][None, :], -v, np.eye(p), -np.eye(p)])
    dirs = U[rng.integers(0, len(U), size)]
    i = np.arange(size)
    dirs[: size // 2] = v[i[: size // 2] % len(v)]
    dirs += rng.normal(size=(size, p)) * np.geomspace(0.004, 0.35, size)[:, None]
    P = dirs @ V @ R.directions * scale
    x = R.center
    B = np.min(
        np.where(P > 0, 0.988 - x, x - 0.012) / np.maximum(1e-20, abs(P)), axis=1
    )
    U = (
        dirs
        * np.minimum(B * rng.uniform(0.65, 0.99, size), rng.uniform(0.65, 1.24, size))[
            :, None
        ]
    )
    A = np.column_stack([U, np.zeros(size)])
    X, y, T, t, V0, _, _ = prepared(R)
    H = np.vstack([X, T])
    h = np.r_[y, t]
    J = resp(H, u, True)[1]
    G = resp(A, u, True)[1]
    W = G @ np.linalg.pinv(J, rcond=1e-12)
    pick = qr(W.T, pivoting=True, mode="economic")[2][:cnt]
    X = A[pick]
    P = U[pick] @ V * scale
    y = jump2(gate, P, h=hh)
    for _ in range(5):
        r, J = resp(H, u, True)
        q, G = resp(X, u, True)
        Z = np.vstack([J * sigma, G])
        dz = np.r_[(h - r) * sigma, y - q]
        step = np.linalg.lstsq(Z, dz, rcond=2.0e-12)[0]
        if np.linalg.norm(step) > 1.0e-3:
            break
        u = u + step
        if np.linalg.norm(step) < 1.0e-13:
            break
    return u


def rays(s, x, count, h, span, ph=1.0e-6):
    rng = np.random.default_rng(3512)
    a = rng.normal(size=s.n)
    a /= np.linalg.norm(a)
    z = x + ph * a
    dh = ph * 0.00005
    grad = (s.batch(z + dh * s.eye) - s.test(z)) / dh
    g = grad / np.linalg.norm(grad)
    w = g + np.copysign(1.0, g.sum()) / np.sqrt(s.n)
    V = s.eye - 2 * np.outer(w, w) / (w @ w)
    V -= V @ g[:, None] * g[None, :]
    V += 0.60 * g
    V /= np.linalg.norm(V, axis=1)[:, None]
    t = np.geomspace(1.0, span, count)
    Y = s.batch((x + h * np.r_[t, -t][:, None, None] * V).reshape(-1, s.n)).reshape(
        2, len(t), len(V)
    )
    even = (Y[0] + Y[1]) * 0.5
    odd = (Y[0] - Y[1]) * 0.5
    mid = np.mean(even, axis=1)
    E = np.linalg.lstsq(
        t[:, None] ** np.array([0, 0.5, 1.0, 2.0, 2.5][:count]),
        mid - mid[0],
        rcond=None,
    )[0]
    floor = mid[0] + E[0]
    slope = E[2] / h
    P = [-0.5, 0.0, 1.5, 2.0, 2.5]
    R = t[:, None] ** np.array(P[: min(4, count)])
    C = np.linalg.lstsq(R, odd, rcond=None)[0]
    shift = np.linalg.lstsq(V, C[1], rcond=None)[0] / slope
    y = x - shift
    if not slope > 0 or np.linalg.norm(shift) > h * 0.2:
        return
    s.test(y)
    root(s, y, g, floor, min(1.0e-8, h * 0.003))
    return True


def rapid_jump(s, R):
    """Refine a sharp ridge using additional high-leverage transverse sites."""
    u, loss = choosefit(R)
    s.batch(candidates(R, u))
    if loss > 5.0e-8:
        return
    u = design(s, R, u, 16, 2.6e-14)
    P = outside(R, u, s, num=0, lean=3, h=2.6e-14)
    s.batch(P)
    if not rays(s, s.x.copy(), 4, 8e-7, 52.0):
        return
    # The squared quantities defining a fractional ridge can coincide to
    # machine precision at several nearby representable points.
    rng = np.random.default_rng(1981)
    Z = rng.normal(size=(16, s.n)) * np.geomspace(1.0e-16, 3.0e-15, 16)[:, None]
    s.batch(s.x + Z)
    s.short_jump = True
    try:
        local = s.attempt(min(75 * s.n, s.remaining), polish_jump)
    finally:
        s.short_jump = False
    if not 0.32 < (local or 0) < 0.74:
        return
    t = 2.0e-10 * s.eye[:8]
    y = (s.batch(np.vstack([s.x + t, s.x - t])) - s.best).reshape(2, -1)
    return np.median(abs(y[0] - y[1])) < 0.003 * np.median(y)
