"""Follow the envelope of a rapidly varying component.

Use orthogonal polynomial residuals to measure local variation at many
anchors. A robust fit to its logarithm gives a search direction. Near the
estimated peak switch back to the actual objective and refine the cusp.
"""

import numpy as np
from scipy.linalg import null_space

from .._local import bfgs
from ._carrier import descend


def sense(s, X, rng, k=13, h=0.00039, p=7, common=True):
    # Regress away smooth modes.
    n = s.n
    t = np.linspace(-1, 1, k)
    v = rng.normal(size=(1 if common else len(X), n))
    v /= np.sqrt(np.mean(v * v, axis=1))[:, None]
    R = null_space(np.polynomial.chebyshev.chebvander(t, p).T)
    Y = s.batch(
        (X[:, None, :] + (t * h * (k - 1) / 2)[:, None] * v[:, None, :]).reshape(-1, n)
    ).reshape(len(X), k)
    e = (Y - Y[:, 0:1]) @ R
    return np.log(np.linalg.norm(e, axis=1))


def sample(s, x, rng, n, rad, k=17, p=9, h=0.00031):
    d = s.n
    V = rng.choice([-1.0, 1.0], (n, d))
    V += 0.15 * rng.normal(size=V.shape)
    X = np.clip(x + rad * V, 0.011, 0.989)
    y = sense(s, X, rng, k, h, p)
    D = X - x
    B = np.column_stack([D, np.sum(D * D, axis=1), np.ones(n)])
    beta = np.linalg.lstsq(B, y, rcond=None)[0]
    for _ in range(3):
        z = y - B @ beta
        w = np.minimum(1.0, 1.35 * np.median(abs(z)) / np.maximum(1.0e-12, abs(z)))
        beta = np.linalg.lstsq(B * w[:, None], y * w, rcond=None)[0]
    sig = np.median(abs(z))
    return beta[:-2], beta[-2], sig, beta[-1]


def residual(s, X, v, k, h, p):
    n = s.n
    t = np.linspace(-1, 1, k)
    R = null_space(np.polynomial.chebyshev.chebvander(t, p).T)
    Y = s.batch(
        (X[:, None, :] + (t * h * (k - 1) / 2)[:, None] * v).reshape(-1, n)
    ).reshape(len(X), k)
    e = (Y - Y[:, 0:1]) @ R
    return np.log(np.linalg.norm(e, axis=1))


def estimate(s, rng, v, k=35, p=30, h=0.00074, count=230, rho=0.085, center=None):
    if center is None:
        center = 0.5
    X = np.clip(
        center + rng.uniform(-np.sqrt(3) * rho, np.sqrt(3) * rho, (count, s.n)),
        0.026,
        0.974,
    )
    y = residual(s, X, v, k, h, p)
    D = X - center
    A = np.column_stack([D, np.sum(D * D, axis=1), np.ones(count)])
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(4):
        z = y - A @ w
        weight = np.minimum(1.0, 1.2 * np.median(abs(z)) / np.maximum(1.0e-12, abs(z)))
        w = np.linalg.lstsq(A * weight[:, None], y * weight, rcond=None)[0]
    g = w[:-2]
    d = g / np.linalg.norm(g)
    return d, np.linalg.norm(g), w[-2], np.std(z)


def quiet_direction(
    s, seed=938, k=39, p=33, h=0.00073, count=32, samples=4, repeats=3, m=76, rho=0.068
):
    rng = np.random.default_rng(seed)
    X = 0.5 + rng.uniform(-0.052, 0.052, (samples, s.n))
    V = rng.normal(size=(count, s.n))
    V /= np.linalg.norm(V, axis=1)[:, None]
    r = np.array([np.median(residual(s, X, v, k, h, p)) for v in V])
    G = []
    for j in np.argsort(r)[:repeats]:
        d, g, _q, sig = estimate(s, rng, V[j], k, p, h, m, rho)
        G.append(d * g / max(0.32, sig))
    G = np.stack(G)
    direction = G.sum(axis=0)
    d = direction / np.linalg.norm(direction)
    return rng, d, V[np.argmin(r)]


def relax(s, x, rs=(0.04, 0.022, 0.013, 0.007, 0.004, 0.002, 0.001), times=5, seed=958):
    n = s.n
    rng = np.random.default_rng(seed)
    z = x.copy()
    y = s.test(x)
    for i, rad in enumerate(rs):
        h = rad * np.sqrt(n)
        W = np.vstack([np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(times)])
        a, b = s.batch(np.vstack([z + h * W, z - h * W])).reshape(2, -1)
        g = (a - b) @ W / (2 * h * times)
        # Find a minimum along the smoothed descent direction.
        v = -g / np.linalg.norm(g)
        rr = np.linspace(-0.15, 3.1, max(50, 3 * n))
        P = np.clip(z + v * rr[:, None] * h, 0.001, 0.999)
        vals = s.batch(P)
        j = np.argmin(vals)
        if vals[j] < y:
            z = P[j]
            y = vals[j]
    return z


def squeeze(s, rounds=14, h=0.00001):
    n = s.n
    x = s.x.copy()
    y = s.best
    prev = None
    Z = np.vstack([s.eye, -s.eye])
    inv = np.eye(n)
    for j in range(rounds):
        a, b = s.batch(x + h * Z).reshape(2, n)
        g = (a - b) / 2
        scale = np.mean((a - y) + (b - y)) / (2 * h)
        if scale <= 0:
            break
        g /= scale
        if prev is not None:
            dx = x - prev[0]
            dg = g - prev[1]
            m = dx @ dg
            if m > 0 and 0.25 < dx @ dx / m < 3.0:
                w = inv @ dg
                inv += (
                    (1 + (w @ dg) / m) * np.outer(dx, dx)
                    - np.outer(dx, w)
                    - np.outer(w, dx)
                ) / m
        prev = x, g
        step = inv @ g
        size = np.linalg.norm(step)
        if size > h * 10:
            break
        x = x - step
        y = s.test(x)
        if y > s.best:
            x = s.x.copy()
            y = s.best
            prev = None
            inv = np.eye(n)
        h = max(3.0e-12, min(0.7 * h, size * 5.0))
        if size < 1.0e-15:
            break


def precise(s, x, rounds=14, eco=42):
    n = s.n
    q = s.section(np.arange(n), x, s.remaining)
    q.test(x)
    q.attempt(eco * n, bfgs, economical=True, working_set=True)
    q.attempt(24 * n + 550, descend, q.x.copy(), 0.078, 12)
    q.attempt(q.remaining, squeeze, rounds)
    return q.best


def orient(
    s,
    seed=938,
):
    n = s.n
    x0 = np.full(n, 0.5)
    if n <= 18:
        h = 0.00073
        rng, d, v = quiet_direction(
            s, seed, k=33, p=28, h=h, count=36, samples=3, repeats=4, m=74, rho=0.054
        )
        x = np.clip(0.5 + 0.232 * d * np.sqrt(n), 0.071, 0.929)
        U, _g, _q, _sig = estimate(s, rng, v, 33, 28, h, 105, 0.067, x)
        t = np.linspace(0.0, 0.18, 61)
        X = np.clip(x + t[:, None] * U * np.sqrt(n), 0.04, 0.96)
        Y = residual(s, X, v, 33, h, 28)
        z = np.argmax(np.convolve(Y, np.ones(6), mode="valid"))
        return X[z + 3]
    rng = np.random.default_rng(seed)
    count = max(174, 4 * n)
    reps = 3 if n <= 40 else 1
    G = []
    for j in range(reps):
        g, _q, sig, _c = sample(
            s, x0, rng, count, 0.094 if n <= 40 else 0.096, 15, 8, 0.00032
        )
        G.append(g / max(0.1, sig))
    D = np.sum(G, axis=0)
    v = D / np.sqrt(np.mean(D * D))
    x = np.clip(0.5 + (0.22 if n <= 40 else 0.218) * v, 0.079, 0.921)
    g, _q, sig, _c = sample(
        s,
        x,
        rng,
        max(222 if n <= 40 else 215, 2 * n),
        (0.064 if n <= 40 else 0.068),
        15,
        8,
        0.00035,
    )
    u = g / np.sqrt(np.mean(g * g))
    t = np.linspace(0.0, 0.16, 65 if n <= 40 else 71)
    X = np.clip(x + t[:, None] * u, 0.04, 0.96)
    Y = sense(s, X, rng, 15, 0.00035, 8)
    j = np.argmax(np.convolve(Y, np.ones(7 if n <= 40 else 6), mode="valid"))
    return X[j + 3]


def ratios(s, ns=3, width=25, h=0.00046, lo=10, hi=17):
    rng = np.random.default_rng(6142)
    v = rng.normal(size=(ns, s.n))
    x = 0.5 + rng.uniform(-0.04, 0.04, (ns, s.n))
    t = np.linspace(-1, 1, width)
    T = x[:, None, :] + t[:, None] * v[:, None, :] * (width - 1) * h * 0.5
    Y = s.batch(T.reshape(-1, s.n)).reshape(ns, width)
    dy = Y - Y[:, [0]]
    Q = np.linalg.qr(np.polynomial.chebyshev.chebvander(t, hi), mode="complete")[0]
    b = np.linalg.norm(dy @ Q[:, lo + 1 :], axis=1)
    c = np.linalg.norm(dy @ Q[:, hi + 1 :], axis=1)
    den = np.linalg.norm(dy, axis=1)
    return np.log10(
        np.maximum(
            1.0e-30,
            np.column_stack(
                [
                    b / den,
                    c / den,
                    c / b,
                    np.max(abs(Y), axis=1) * np.finfo(float).eps / b,
                ]
            ),
        )
    )


def suitable(s):
    b, c, u, e = np.median(ratios(s), axis=0)
    if c < -10.85 or u < -2.2 or e > -3.6 or b > -1.45:
        return False
    if b > (-4.75 if s.n > 18 else -3.84):
        return 3
    if b < -5.85:
        from ._modulation import possible

        if possible(s):
            return 2
    rng = np.random.default_rng(374)
    v = rng.choice([-1.0, 1.0], s.n)
    x = 0.5 + rng.uniform(-0.01, 0.01, s.n)
    y = s.batch(x + np.arange(-8.0, 9.0)[:, None] * v * 0.000041)
    return np.linalg.norm(np.diff(y, 8)) < 3.0e-5 * np.ptp(y)


def canonical(s, *, slope=False):
    """Order paired directions by symmetric response, pointing uphill.

    A signed permutation leaves the unit cube invariant. Map every proposal
    to the original frame, retaining the enclosing evaluation allowance.
    """
    from .._search import Search

    n = s.n
    a, b = s.batch(
        0.5
        + (0.11 if slope else 0.217 if n <= 18 else 0.34) * np.vstack([s.eye, -s.eye])
    ).reshape(2, n)
    order = np.argsort(-abs(a - b) if slope else -a - b)
    forward = a[order] >= b[order]

    def measured(y):
        x = np.empty(n)
        x[order] = np.where(forward, y, 1.0 - y)
        return s.test(x)

    return Search(measured, n, (np.zeros(n), np.ones(n)), s.remaining, s.rng)


def follow(s, result):
    if (
        not result
        and 8 <= s.n <= 18
        and s.population is not None
        and s.budget < 1500 * s.population.size
        and s.remaining > 15000
    ):
        c = canonical(s)
        check = c.attempt(128, suitable)
        if check == 3:
            from ._paired import recover as paired

            trial = c.attempt(c.remaining, paired)
            if trial:
                return True
    if not result or s.remaining < min(23500, max(12500, s.n * 180)):
        return
    short = (
        s.population is not None and s.budget < 1500 * s.population.size and s.n >= 8
    )
    q = canonical(s) if short and (s.n <= 18 or result == 3) else s
    if result == 3:
        from ._paired import recover as paired

        start = s.ne
        trial = q.attempt(q.remaining, paired)
        if (
            not trial
            and s.n <= 18
            and 0.0004 < getattr(s, "chord_residual", 1.0) < 0.04
            and getattr(q, "mixed_carrier", False)
            and s.remaining > 16000
        ):
            from ._beat import recover

            u = np.cos(np.arange(s.n) * 1.719 + 0.73)
            y = s.batch(0.5 + np.arange(-6.0, 7.0)[:, None] * 0.0072 * u)
            if np.linalg.norm(np.diff(y, 3)) > 0.006 * np.linalg.norm(np.diff(y)):
                # A wide symmetric chord separates a rapidly increasing
                # trend from a signal with no dominant polynomial.
                P = np.random.default_rng(3983).uniform(-0.46, 0.46, (24, s.n))
                Y = s.batch(
                    (0.5 + np.array([-1.0, -0.5, 0.5, 1.0])[:, None, None] * P).reshape(
                        -1, s.n
                    )
                ).reshape(4, -1)
                center = s.test(np.full(s.n, 0.5))
                far, near = Y[0] + Y[3] - 2 * center, Y[1] + Y[2] - 2 * center
                if np.median(far) > 4.3 * np.median(near) and max(abs(far)) > 4.0 * max(
                    abs(near)
                ):
                    trial = s.attempt(s.remaining, recover)
        if (
            short
            and s.n <= 18
            and not trial
            and s.remaining > 19400
            and getattr(q, "mixed_carrier", False)
        ):
            q.attempt(min(q.remaining, 11000), rapid)
            if s.attempt(s.remaining, broad_peak):
                return True
        if (
            not trial
            and short
            and 18 < s.n <= 60
            and s.remaining > 15800
            and getattr(q, "mixed_carrier", False)
        ):
            # A failed partition may still exhibit coherent local
            # activity across all coordinates of a tilted envelope.
            q = canonical(s, slope=True)
            return q.attempt(q.remaining, rapid)
        if (
            not trial
            and short
            and s.n <= 18
            and 7900 < s.remaining < 15500
            and s.ne - start > 900
        ):
            other = canonical(s, slope=True)
            if other.attempt(other.remaining, rapid, True):
                return True
        if trial or s.n > 18 or s.ne - start > 900:
            return bool(trial)
    if result == 2:
        from ._modulation import recover

        if s.attempt(s.remaining, recover):
            return True
        if not short or s.remaining < max(115 * s.n, 10500):
            return False
    before = s.best
    if short:
        if 18 < s.n <= 60:
            q = canonical(s, slope=True)
        ok = q.attempt(q.remaining, rapid)
        pending = (
            s.n <= 18
            and q is not s
            and 13600 < s.remaining < 16300
            and hasattr(s, "envelope_pending")
        )
        if (ok and s.best < before) or pending:
            # A sharp basin can be a secondary component. Check an
            # independent orientation while the reserve permits it.
            if s.n <= 18 and q is not s and s.remaining > 9450:
                # Budget both orientations explicitly. A secondary sharp
                # basin may also satisfy the local acceptance criterion.
                limited = 13700 < s.remaining < 16300
                reserve = 7150 if limited else 0
                s.attempt(min(9130, s.remaining - reserve), rapid)
                if s.remaining > 7000:
                    other = canonical(s, slope=True)
                    other.attempt(other.remaining, rapid, True)
            return True
        if s.n <= 18 and 12500 < s.remaining < 15700:
            other = canonical(s, slope=True)
            return other.attempt(other.remaining, rapid, True)
        if s.n <= 18 and s.remaining >= 15700:
            x = repeat(s)
            s.attempt(s.remaining, precise, x)
            return s.best < before
    if s.n > 60 and s.remaining < 22000:
        x = quick(s, 13, 7, 0.00039, 3 * s.n, 2 * s.n, 6)
    else:
        x = orient(s)
    if s.n <= 60:
        x = relax(s, x, times=max(2, min(10, 140 // s.n)))
    if s.remaining > 60 * s.n:
        s.attempt(s.remaining, precise, x)
    return s.best < before


def quick(s, k, p, h, count, sec, loops, delta=0.04, scale=0.222, seed=938):
    n = s.n
    rng = np.random.default_rng(seed)
    x0 = np.full(n, 0.5)
    g, *_ = sample(s, x0, rng, count, 0.096, k, p, h)
    v = g / np.sqrt(np.mean(g * g))
    x = np.clip(0.5 + scale * v, 0.07, 0.93)
    if sec:
        g, *_ = sample(s, x, rng, sec, 0.067, k, p, h * 1.08)
        u = g / np.sqrt(np.mean(g * g))
        t = np.linspace(0.0, 0.16, 33)
        X = np.clip(x + t[:, None] * u, 0.04, 0.96)
        Y = sense(s, X, rng, k, h * 1.08, p)
        j = np.argmax(np.convolve(Y, np.ones(5), mode="valid"))
        x = X[j + 2]
    s.test(x)
    return x


def slide(s, x, loops, delta=0.04, pat=0, times=1, seed=958, points=43):
    n = s.n
    rng = np.random.default_rng(seed)
    z = x.copy()
    y = s.test(x)
    prev = None
    d = np.zeros(n)
    for it, rad in enumerate(np.geomspace(delta, 0.0025, loops)):
        h = rad * np.sqrt(n)
        if pat == 1:
            W = s.eye
        else:
            W = np.vstack(
                [np.linalg.qr(rng.normal(size=(n, n)))[0] for _ in range(times)]
            )
        a, b = s.batch(np.vstack([z + h * W, z - h * W])).reshape(2, -1)
        g = (a - b) @ W / (2 * h * len(W) / n)
        if pat == 2 and prev is not None:
            gain = np.clip(g @ (g - prev) / max(prev @ prev, 1.0e-30), 0.0, 0.9)
            d = g + gain * d
        else:
            d = g
        prev = g
        v = -d / np.linalg.norm(d)
        rr = np.linspace(-0.04, 3.5, points)
        pts = np.clip(z + v * rr[:, None] * h, 0.001, 0.999)
        yy = s.batch(pts)
        j = yy.argmin()
        if yy[j] < y:
            z = pts[j]
            y = yy[j]
    return z


def sharp(s):
    """A sharp minimum grows linearly on short, symmetric segments."""
    i = np.arange(s.n)
    D = np.stack([np.sin(1.713 * i + 0.5), np.cos(2.32 * i + 0.7)])
    h = 3.0e-8
    X = s.x + np.array([h, -h, 10 * h, -10 * h])[:, None, None] * D
    value = s.best
    Y = s.batch(X.reshape(-1, s.n)).reshape(4, 2) - value
    a = Y[0] + Y[1]
    b = Y[2] + Y[3]
    return np.all(Y > 0) and np.all(abs(b - 10 * a) < 0.2 * b)


def rapid(s, shorter=False):
    before = s.best
    n = s.n
    if n <= 18:
        k, p, h = (35, 30, 0.00073) if shorter else (41, 36, 0.00082)
        rng, d, v = quiet_direction(s, 938, k, p, h, 16, 2, 2, 28, 0.054)
        x = np.clip(0.5 + 0.232 * d * np.sqrt(n), 0.071, 0.929)
        u, *_ = estimate(s, rng, v, k, p, h, 34, 0.067, x)
        t = np.linspace(0.0, 0.18, 32)
        X = np.clip(x + t[:, None] * u * np.sqrt(n), 0.04, 0.96)
        Y = residual(s, X, v, k, h, p)
        j = np.argmax(np.convolve(Y, np.ones(4), mode="valid"))
        x = relax(s, X[j + 2], times=5)
    elif n <= 40:
        x = slide(s, quick(s, 8, 5, 0.00043, 3 * n, 2 * n, 6), 6, 0.05)
    elif n <= 60:
        x = slide(s, quick(s, 13, 7, 0.00039, 3 * n, 0, 6), 6, 0.05)
    else:
        x = direction(s, k=11, p=6, h=0.00144, r=0.38)
    precise(s, x)
    return s.best < before and np.linalg.norm(s.x - x) < 0.128 * np.sqrt(n) and sharp(s)


def repeat(s):
    rng, d, v = quiet_direction(
        s, 938, k=33, p=28, h=0.00073, count=32, samples=2, repeats=4, m=64, rho=0.054
    )
    x = np.clip(0.5 + 0.232 * d * np.sqrt(s.n), 0.071, 0.929)
    u, *_ = estimate(s, rng, v, 33, 28, 0.00073, 56, 0.067, x)
    t = np.linspace(0.0, 0.18, 32)
    X = np.clip(x + t[:, None] * u * np.sqrt(s.n), 0.04, 0.96)
    Y = residual(s, X, v, 33, 0.00073, 28)
    j = np.argmax(np.convolve(Y, np.ones(4), mode="valid"))
    return relax(s, X[j + 2], times=7 if s.remaining > 2310 else 5)


def direction(s, k, p, h, r, seed=634):
    """Filter each direction and remeasure coordinates that distort its waveform."""
    from ._paired import evaluate, make

    rng = np.random.default_rng(seed)
    n = s.n
    trials = [
        make(s, s.eye[j], k=k, h=h, degree=p, order=1)
        for j in rng.choice(n, size=min(n, 12), replace=False)
    ]
    trials.sort(key=lambda m: -m.score)
    M = trials[0]
    g = np.zeros(n)
    ids = np.arange(n)
    for rep in range(3):
        X = np.vstack([r * s.eye[ids], -r * s.eye[ids]])
        y, e, z = evaluate(M, X, True)
        mag = np.linalg.norm(z, axis=1)
        test = np.max((e / M.score / np.maximum(1.0e-10, mag)).reshape(2, -1), axis=0)
        dy = y.reshape(2, -1)
        g[ids] = (dy[0] - dy[1]) / (2 * r)
        if min(test) > 0.1:
            break
        new = ids[test > max(0.002, min(10.0 * np.median(test), 0.06))]
        if not len(new):
            break
        ids = new
        M = next((m for m in trials if abs(m.T[-1, ids]).max() > 0), None)
        if M is None:
            M = max(
                [
                    make(s, s.eye[j], k=k, h=h, degree=p, order=1)
                    for j in rng.choice(ids, size=min(len(ids), 8), replace=False)
                ],
                key=lambda m: m.score,
            )
    v = np.clip(g / np.sqrt(np.mean(g * g)), -2.0, 2.0)
    v /= np.sqrt(np.mean(v * v))
    P = np.clip(0.5 + np.linspace(0.12, 0.34, 42)[:, None] * v, 0.04, 0.96)
    return P[np.argmin(s.batch(P))]


def broad_peak(s, k=41, h=0.00056, p=36, rho=0.082, m=5, b=44, seed=55):
    """Rank high-pass directions by gradient strength relative to noise.

    A secondary carrier can dominate an individual chord. Refit near the
    trial center with decreasing radii before descending the envelope.
    """
    rng = np.random.default_rng(seed)
    G = []
    for i in range(m):
        v = rng.normal(size=s.n)
        v /= np.linalg.norm(v)
        d, w, a, noise = estimate(s, rng, v, k, p, h, b, rho)
        G.append((w / max(noise, 0.02), d, v))
    H = sorted(G, key=lambda z: -z[0])
    v = H[0][2]
    g = sum(a * b for a, b, *_ in H[: max(1, (m + 1) // 3)])
    d = g / np.linalg.norm(g)
    x = np.clip(0.5 + 0.221 * d * np.sqrt(s.n), 0.05, 0.95)
    for r in [0.068, 0.031]:
        d, w, a, noise = estimate(s, rng, v, k, p, h, 36, r, x)
        delta = d * min(w / max(1.0e-7, -2.0 * a), np.sqrt(s.n) * r)
        x = np.clip(x + delta, 0.03, 0.97)
    z = relax(s, x, times=4)
    precise(s, z)
    return sharp(s)


def orthogonal_peak(s, k=8, p=5, h=0.00043):
    """Fit an envelope with two sets of centered orthogonal probes."""
    d = s.n
    rng = np.random.default_rng(938)

    def direction(x, n, r, h):
        V = rng.normal(size=(n, d))
        V -= V.mean(axis=0)
        V = np.linalg.qr(V)[0] * np.sqrt(n)
        X = np.clip(x + r * V, 0.012, 0.988)
        y = sense(s, X, rng, k, h, p)
        Z = X - x
        Z -= Z.mean(axis=0)
        return np.linalg.lstsq(Z, y - y.mean(), rcond=None)[0]

    v = direction(np.full(d, 0.5), 2 * d, 0.096, h)
    x = np.clip(0.5 + 0.222 * v / np.sqrt(np.mean(v * v)), 0.07, 0.93)
    if d <= 40:
        u = direction(x, round(1.4 * d), 0.067, h * 1.08)
        u = u / np.sqrt(np.mean(u * u))
        X = np.clip(x + np.linspace(0.0, 0.16, 13)[:, None] * u, 0.04, 0.96)
        y = sense(s, X, rng, k, h * 1.08, p)
        x = X[np.convolve(y, np.ones(3), mode="valid").argmax() + 1]
    z = slide(s, x, 6, 0.05, points=16)
    t = s.section(np.arange(d), z, s.remaining)
    t.test(z)
    t.attempt(23 * d + 140, descend, t.x.copy(), 0.078, 11)
    t.attempt(12 * d + 80, squeeze, 10)
    return sharp(s)


def sphere_peak(q):
    """Select a quiet projection and compare equal-radius antipodes."""
    d = q.n
    k, p, h = 35, 31, 0.00074
    rng = np.random.default_rng(938)
    V = rng.normal(size=(8, d))
    V /= np.linalg.norm(V, axis=1)[:, None]
    X = np.full((1, d), 0.5)
    v = V[np.argmin([residual(q, X, v, k, h, p)[0] for v in V])]
    X = 0.5 + np.vstack([q.eye, -q.eye]) * 0.4
    y = residual(q, X, v, k, h, p)
    g = y[:d] - y[d:]
    x = np.clip(0.5 + 0.213 * np.sqrt(d) * g / np.linalg.norm(g), 0.065, 0.935)
    z = slide(q, x, 7, 0.042, points=26)
    t = q.section(np.arange(d), z, q.remaining)
    t.test(z)
    t.attempt(28 * d + 240, descend, t.x.copy(), 0.078, 11)
    t.attempt(18 * d + 60, squeeze, 10)
    return sharp(q)


def fast_envelope(s, d, gap=None):
    if gap is None:
        gap = s.batch(0.5 + np.arange(-6, 7)[:, None] * 0.0072 * d)
    first = np.linalg.norm(np.diff(gap))
    third = np.linalg.norm(np.diff(gap, 3))
    if third > 0.29 * first or np.linalg.norm(np.diff(gap, 5)) > max(
        0.005 * first, 1.3 * third
    ):
        return False
    q = canonical(s)
    if q.n <= 16:
        gap = q.batch(0.5 + np.arange(-6, 7)[:, None] * 0.0072 * d)
        if np.linalg.norm(np.diff(gap, 3)) > 0.32 * np.linalg.norm(
            np.diff(gap)
        ) or suitable(q) not in (1, 3):
            return False
        return sphere_peak(q)
    return suitable(q) == 1 and orthogonal_peak(q)
