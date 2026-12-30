"""Fit radial weights from a locally isolated oscillation.

Extract a dominant direction with repeated directional differences of
the gradient. Remove weaker modes and estimate the local amplitude using
a linear filter that rejects the slowly varying part of the objective.
A small number of transverse amplitude gradients determines a subspace
for the weighted components.
"""

import math
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .._local import bfgs, gradient
from .._search import UnreliableModel
from ._lift import cone2
from ._mixture import choosefit, unpack


def direction(s, seed=2360, order=6):
    n = s.n
    rng = np.random.default_rng(seed)
    x = 0.5 + rng.uniform(-0.025, 0.025, n)
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    t = np.arange(order + 1) - order / 2.0
    w = np.array([math.comb(order, i) * (-1) ** i for i in range(order + 1)], float)
    for i, h in enumerate([0.0048 * np.sqrt(n), 0.016, 0.014, 0.016]):
        a = min(0.436 / np.max(abs(v)) / np.max(abs(t)), h)
        P = x + a * np.outer(t, v)
        dh = 0.000008
        cache = getattr(s, "carrier_pilot", None)
        if (
            not i
            and cache is not None
            and np.array_equal(cache[0], P)
            and cache[1] == dh
        ):
            grad = cache[2]
        else:
            y = s.batch(P)
            b = s.batch((P[:, None, :] + dh * s.eye).reshape(-1, n)).reshape(len(t), n)
            grad = w @ (b - y[:, None]) / dh
        norm = np.linalg.norm(grad)
        g = grad / norm
        v = g
        x += rng.uniform(-0.0015, 0.0015, n)
    return v


def analyze(s, v, x=None, count=225):
    if x is None:
        x = 0.5 + np.zeros(s.n)
    radius = 0.97 * min(np.minimum(x, 1.0 - x) / np.maximum(1.0e-12, abs(v)))
    # Keep a dense enough sampling grid across long chords. Otherwise
    # an aliased high frequency may dominate the estimated envelope.
    if s.n >= 60:
        radius = min(radius, 0.0108 * (count - 1))
    t = np.linspace(-radius, radius, count)
    y = s.batch(x + np.outer(t, v))
    r = t / radius
    Z = np.polynomial.chebyshev.chebvander(r, 9)
    z = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    win = np.hanning(count)
    P = abs(np.fft.rfft(win * z, count * 8)) / win.sum() * 2
    w = np.fft.rfftfreq(count * 8, t[1] - t[0]) * 2 * np.pi
    ids = np.flatnonzero((P[1:-1] > P[:-2]) & (P[1:-1] > P[2:])) + 1
    ids = ids[w[ids] > max(25, 16 / radius)]
    if not len(ids) or not max(P[ids]) > 0:
        raise UnreliableModel
    k = ids[P[ids] > 0.22 * P[ids].max()][-1]
    omega = minimize_scalar(
        lambda v: -abs((win * z) @ np.exp(-1j * v * t)),
        bounds=(w[k - 1], w[k + 1]),
        method="bounded",
    ).x
    return omega, P[k]


@lru_cache(None)
def filters(width, bkg, signal, fraction=0.68):
    t = np.arange(-width, width + 1)
    ts = t / (width + 0.0)
    B = np.vstack([ts**k for k in range(bkg + 1)])
    A = np.vstack([ts**k for k in range(signal + 1)])
    M = np.vstack(
        [B, A * np.cos(t * np.pi * fraction), A * np.sin(t * np.pi * fraction)]
    )
    W = np.linalg.pinv(M)[:, [len(B), len(B) + len(A)]]
    return t, W


def demod(s, v, omega, X, config=(15, 14, 5, 0.68), raw=False):
    t, W = filters(*config)
    sites = X[:, None, :] + t[:, None] * (np.pi * config[3] / omega) * v
    Y = s.batch(sites.reshape(-1, s.n)).reshape(len(X), len(t))
    P = (Y - Y.mean(axis=1, keepdims=True)) @ W
    if raw:
        return P
    return np.log(np.linalg.norm(P, axis=1))


def isolate(s, v, omega, count=34, base=12, width=6, cycles=1, frac=0.72, mu=0.005):
    n = s.n
    rng = np.random.default_rng(8821)
    for i in range(cycles):
        x = 0.5 + rng.uniform(-0.065, 0.065, n)
        bound = np.min((0.49 - abs(x - 0.5)) / np.maximum(1.0e-9, abs(v)))
        t = np.linspace(-1.0, 1.0, count)
        span = min(bound, 0.5 * frac * np.pi * (count - 1) / omega)
        A = np.polynomial.chebyshev.chebvander(t, base)
        B = A[:, :width]
        y = s.batch(x + span * np.outer(t, v))
        step = 0.000025
        Z = s.batch(
            (x + span * t[:, None, None] * v + step * s.eye).reshape(-1, n)
        ).reshape(count, n)
        G = (Z - y[:, None]) / step
        phase = omega * t[:, None] * span
        mat = np.column_stack([A, B * np.cos(phase), B * np.sin(phase)])
        Q = null_space(mat.T)
        R = Q.T @ G
        _u, a, U = np.linalg.svd(R, full_matrices=False)
        # Remove the most visible sidelobes. Scale changes can leak
        # into the residual at very small singular values.
        damping = mu * a[0] + 0.015
        if getattr(s, "relative_noise", False):
            damping = 0.015 * a[0]
        w = a * a / (a * a + damping**2)
        dif = ((U @ v) * w) @ U
        if np.linalg.norm(dif) > 0.8:
            break
        v -= dif
        v /= np.linalg.norm(v)
        omega, _amp = analyze(s, v, count=125)
    return v, omega


def cloud(s, v, o, W, T, G, a, Z, cfg=(16, 20, 5, 0.65), k=3, num=187, seed=682):
    rng = np.random.default_rng(seed)
    n = s.n
    D = np.vstack([Z[:k], W])
    margin = 0.492 - (cfg[0] * cfg[-1] * np.pi / o) * abs(v)
    if min(margin) < 0.03:
        raise UnreliableModel
    R = rng.normal(size=(num, len(D))) @ D
    tail = num // 3
    R[:tail] = (
        0.11 * R[:tail]
        + Z[rng.integers(0, k, tail)] * rng.choice([-1.0, 1.0], tail)[:, None]
    )
    scale = np.minimum(
        np.min(margin / np.maximum(abs(R), 1.0e-15), axis=1),
        0.28 * np.sqrt(n) / np.linalg.norm(R, axis=1),
    )
    X = R * (scale * rng.uniform(0.1, 1.0, num))[:, None]
    X = np.vstack([T, X])
    y = demod(s, v, o, 0.5 + X, cfg)
    h = max(16, num // 6)
    return SimpleNamespace(
        W=W,
        T=T,
        G=G,
        a=a,
        v=Z,
        rank=k,
        D=D,
        X=X[:-h],
        y=y[:-h],
        XT=X[-h:],
        test=y[-h:],
        d=n,
    )


def sparse(
    s,
    v,
    o,
    count=5,
    m=3,
    h=0.001,
    rho=0.125,
    cfg=(12, 14, 4, 0.65),
    seed=477,
    both=False,
    anchor=0,
):
    rng = np.random.default_rng(seed)
    n = s.n
    Q = np.linalg.qr(np.vstack([v, rng.normal(size=(n - 1, n))]).T)[0].T
    W = Q[:m]
    B = Q[m:]
    W0 = W[1:]
    T = np.zeros((count, n))
    for i in range(1, count):
        x = rng.normal(size=len(W0)) @ W0
        bound = 0.484 - (cfg[0] * cfg[-1] * np.pi / o) * abs(v)
        step = min(
            rho * np.sqrt(n) / np.linalg.norm(x),
            np.min(bound / np.maximum(abs(x), 1.0e-12)),
        )
        T[i] = x * step * rng.uniform(0.48, 1.0)
    if not both:
        A = null_space(np.ones((1, len(B) + 1))) @ B
    else:
        A = np.vstack([B, -B])
    X = T[:, None, :] + h * A
    y = demod(s, v, o, 0.5 + X.reshape(-1, n), cfg)
    Y = y.reshape(len(T), -1)
    G = (Y - Y.mean(axis=1, keepdims=True)) @ A / (h * (1 + int(both)))
    _, a, Z = np.linalg.svd(G, full_matrices=False)
    return W, T, G, a, Z


def adjust(s, R, u, v, o, cfg=(12, 14, 4, 0.65), shrink=0.92, both=False, radius=0.03):
    # Estimate the residual shift in the narrowest center.
    n = s.n
    V = R.D
    p, a, b, _c = unpack(u, len(V))
    j = a.argmax()
    scale = 0.21 * np.sqrt(n)
    A = null_space(V).T
    if not both:
        B = null_space(np.ones((1, len(A) + 1))) @ A
    else:
        B = np.vstack([A, -A])
    margin = (
        0.485
        - (cfg[0] * cfg[-1] * np.pi / o) * abs(v)
        - radius * scale * np.max(abs(B), axis=0)
    )
    z = p[j]
    t = min(shrink, np.min(margin / np.maximum(1.0e-12, abs(scale * z @ V))))
    center = z * t
    q = np.sum((p - center) ** 2, axis=1) + b + radius**2
    phi = -q * a - 0.5 * np.log(q)
    w = -np.exp(phi - logsumexp(phi))
    w[0] += 1
    coef = w * (2 * a + 1 / q)
    X = 0.5 + scale * (center @ V + radius * B)
    y = demod(s, v, o, X, cfg)
    add = (y - y.mean()) @ B / (radius * coef[j] * (1 + int(both)))
    return 0.5 + scale * (p[j] @ V + add)


def broad(s, R, u, v, o, config=(12, 14, 4, 0.65)):
    """Resolve a narrow center lying far outside the measured directions.

    Use the transverse gradient only for orientation. The radial fit
    estimates the missing length. Refit from a local cloud in the
    original coordinates so that transverse errors no longer dominate.
    """
    from scipy.optimize import least_squares
    from scipy.special import softmax

    scale = 0.21 * np.sqrt(s.n)
    D = R.D
    p, a, b, c = unpack(u, len(D))
    i = a.argmax()
    delta = (adjust(s, R, u, v, o, config, 0.9, True, 0.14) - 0.5) / scale - p[i] @ D
    center = p @ D
    base = center[i]
    if np.linalg.norm(delta) < 1.0e-9:
        raise UnreliableModel
    v0 = base + delta / np.linalg.norm(delta) * np.sqrt(b[i])
    margin = 0.49 - (config[0] * config[-1] * np.pi / o) * abs(v)
    if np.min(margin) < 0.025:
        raise UnreliableModel
    rng = np.random.default_rng(3231)
    x = base + 0.68 * (v0 - base)
    count = 3 * s.n
    spread = 0.1
    H = rng.normal(size=(count, s.n))
    H = (
        H
        / np.linalg.norm(H, axis=1)[:, None]
        * rng.uniform(0.6, 1.4, (count, 1))
        * spread
    )
    X = x + H
    X /= np.maximum(1.0, np.max(abs(X * scale / margin), axis=1, keepdims=True))
    y = demod(s, v, o, 0.5 + scale * X, config)
    Z = X[:, None] - center
    Q = (Z * Z).sum(2) + b
    coeff = -Q * a - 0.5 * np.log(Q)

    def residual(z):
        q = ((X - z) ** 2).sum(1)
        q = np.maximum(q, 1.0e-19)
        coeff[:, i] = -a[i] * q - 0.5 * np.log(q)
        return coeff[:, 0] - logsumexp(coeff, axis=1) + c - y

    def jacobian(z):
        d = X - z
        q = (d * d).sum(1)
        q = np.maximum(q, 1.0e-19)
        coeff[:, i] = -a[i] * q - 0.5 * np.log(q)
        w = -softmax(coeff, axis=1)[:, i] + (i == 0)
        return d * (w * (2 * a[i] + 1 / q))[:, None]

    sol = least_squares(residual, v0, jac=jacobian, max_nfev=80, method="lm")
    return 0.5 + scale * sol.x


def descend(s, x, limit=0.028, steps=14, ceiling=0.1, cheap=0):
    y = s.test(x)
    h = 2.0e-8
    for i in range(steps):
        if (i > 4 or limit < 1.0e-4) and (not cheap or limit < 1.0e-7):
            g = gradient(s, x, h)
        else:
            g = (s.batch(x + h * s.eye) - y) / h
        norm = np.linalg.norm(g)
        v = -g / norm
        if not np.isfinite(v).all():
            break
        upper = min(
            limit, np.min(np.where(v > 0, 1 - x, x) / np.maximum(1.0e-25, abs(v)))
        )

        def fun(t, x=x, v=v):
            return s.test(x + t * v)

        r = minimize_scalar(
            fun,
            method="bounded",
            bounds=(0, upper),
            options={"xatol": max(2.0e-16, upper * 1.0e-9), "maxiter": 32},
        )
        if r.fun >= y:
            break
        x += v * r.x
        y = r.fun
        if r.x < 5.0e-14:
            break
        limit = min(ceiling, 1.2 * r.x)
        h = min(2.0e-8, max(3.0e-14, r.x * 1.0e-5))
    return y


def pilot(s):
    rng = np.random.default_rng(374)
    v = rng.choice([-1.0, 1.0], s.n)
    x = 0.5 + rng.uniform(-0.01, 0.01, s.n)
    y = s.batch(x + 0.0018 * np.arange(-12.0, 13.0)[:, None] * v)
    z = np.array([np.linalg.norm(np.diff(y, k)) for k in [1, 3, 4, 6, 8, 10]])
    if not z[0] > 0:
        return False
    if s.n <= 18 and z[2] > 0.11 * z[0] and z[4] > 0.3 * z[3]:
        return False
    return (
        6.0e-5 < z[2] / z[0] < 0.35
        and 0.003 * z[3] < z[4] < 0.54 * z[3]
        and 0.002 * z[4] < z[5] < 0.52 * z[4]
    )


def options(d):
    cfg = (13, 16, 4, 0.65) if d >= 18 else (11, 13, 4, 0.62)
    c2 = (15, 18, 5, 0.65) if d >= 18 else (12, 13, 5, 0.61)
    return {
        "cfg": cfg,
        "c2": c2,
        "count": 4 if d >= 65 else 6,
        "h": 3.0e-5,
        "num": 122 if d >= 65 else 175,
    }


def cuts(s, seed=3779, order=6, frac=0.023, rounds=3):
    n = s.n
    rng = np.random.default_rng(seed)
    x = 0.5 + rng.uniform(-0.025, 0.025, n)
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    t = np.arange(order + 1) - order / 2.0
    w = np.array([math.comb(order, i) * (-1) ** i for i in range(order + 1)], float)
    ix = np.arange(n)
    for i, h in enumerate([0.0048 * np.sqrt(n), 0.016, 0.014, 0.016][:rounds]):
        a = min(0.436 / np.max(abs(v)) / np.max(abs(t)), h)
        P = x + a * np.outer(t, v)
        dh = 0.000008
        y = s.batch(P)
        b = s.batch((P[:, None, :] + dh * s.eye[ix]).reshape(-1, n)).reshape(len(t), -1)
        grad = np.zeros(n)
        grad[ix] = w @ (b - y[:, None]) / dh
        if not i:
            s.carrier_pilot = P, dh, grad
        g = grad / np.linalg.norm(grad)
        v = g
        if i < rounds - 1:
            ix = np.flatnonzero(abs(v) > max(abs(v)) * frac)
            if len(ix) > 0.78 * n and n >= 65:
                raise UnreliableModel
        x += rng.uniform(-0.0015, 0.0015, n)
    return v, ix


def preliminary(s):
    """Restrict repeated differences to large entries of the first gradient."""
    v, ix = cuts(s)
    if len(ix) > 0.65 * s.n:
        # A projected pilot would still cost almost as much as a full
        # isolation step. Spend those evaluations on the refinement.
        raise UnreliableModel
    o, _amp = analyze(s, v, count=104)
    q = s.section(ix, np.full(s.n, 0.5), s.remaining)
    v[ix], o = isolate(q, v[ix], o, count=29, base=11, width=5, mu=0.015)
    return v, o


def foothold(s, v, o):
    """Resolve the two strongest radial components before fitting weaker terms."""
    from ._mixture import direct

    cfg = (5, 6, 1, 0.74)
    A = sparse(s, v, o, count=2, cfg=cfg, h=0.00005)
    R = cloud(s, v, o, *A, cfg=(7, 8, 2, 0.65), k=2, num=69)
    _loss, u = direct(R, 2)
    V, a, _b, _c = unpack(u, len(R.D))
    P = 0.5 + V @ R.D * 0.21 * np.sqrt(s.n)
    s.batch(P)
    x = P[a.argmax()]
    if np.max(abs(x - 0.5)) < 0.5:
        q = s.section(np.arange(s.n), x, s.remaining)
        q.test(x)
        q.attempt(9 * s.n + 80, descend, x.copy(), 0.16, 9)


def focus(s, R, u, v, o, cfg, num, seed=806, rho=0.075):
    from . import _mixture as mix

    # Shift a small part of the cloud toward the narrowest visible basin.
    V, alpha, b, c = mix.unpack(u, len(R.D))
    j = alpha.argmax()
    rng = np.random.default_rng(seed)
    shift = V[j] @ R.D * 0.21 * np.sqrt(s.n)
    h = (
        shift * rng.uniform(0.56, 1.14, (num, 1))
        + rho * rng.normal(size=(num, len(R.D))) @ R.D
    )
    margin = 0.492 - (cfg[0] * cfg[-1] * np.pi / o) * abs(v)
    if min(margin) < 0.025:
        return u
    X = (
        h
        * np.minimum(1.0, np.min(margin / np.maximum(1.0e-12, abs(h)), axis=1))[:, None]
    )
    y = demod(s, v, o, 0.5 + X, cfg)
    A, Y, XT, YT, D, k, scale = mix.prepared(R)
    B = np.column_stack([X @ D.T / scale, np.zeros(len(X))])
    Z = np.vstack([A, XT, B])
    t = np.r_[Y, YT, y]
    w, dev = mix.step(Z, t, u, 92)
    return w


def reconstruct(s, seed, cfg, c2, count, h, num, rounds=1, compact=None):
    early = None
    if compact is None:
        compact = s.population is not None and s.budget < 1500 * s.population.size
    if s.n >= 23 and compact and seed == 3779:
        early = s.attempt(30 * s.n + 580, preliminary)
        if early is not None and 30 < early[1] < 260:
            s.attempt(36 * s.n + 1240, foothold, *early)
    if early is not None and (s.n >= 70 or s.n < 40) and 30 < early[1] < 260:
        v, o = early
        cfg = (11, 14, 3, 0.68)
        c2 = (13, 16, 4, 0.65)
        count = 4
        num = 132
        if s.n < 40:
            cfg = c2
            num = 102
    else:
        v = direction(s, seed=seed)
        o, _amp = analyze(s, v, count=142)
        if 30 < o < 260:
            margin = 0.485 - cfg[0] * np.pi * cfg[3] / o * abs(v)
            if min(margin) > 0.025:
                rng = np.random.default_rng(8545)
                sample = 0.5 + rng.uniform(-1.0, 1.0, (9, s.n)) * np.minimum(
                    0.25, margin
                )
                spread = np.std(demod(s, v, o, sample, cfg))
                flat = spread < 0.004
                if (
                    not flat
                    and s.n >= 65
                    and early is None
                    and spread < 0.23
                    and s.remaining < 500 * s.n
                ):
                    # Nearby points have almost the same amplitude envelope.
                    # A fast beat from a second tone changes even on this scale.
                    close = demod(s, v, o, 0.5 + 0.064 * (sample - 0.5), cfg)
                    flat = np.std(close) > 0.28 * spread
                if flat:
                    s.stationary_signal = True
                    return
        if rounds:
            v, o = isolate(s, v, o, cycles=rounds, count=34, base=12, width=6, mu=0.015)
    if o < 30 or o > 260:
        raise UnreliableModel
    rng = np.random.default_rng(8545)
    margin = 0.485 - cfg[0] * np.pi * cfg[3] / o * abs(v)
    if min(margin) > 0.025:
        sample = 0.5 + rng.uniform(-1.0, 1.0, (9, s.n)) * np.minimum(0.25, margin)
        if np.std(demod(s, v, o, sample, cfg)) < 0.006:
            s.stationary_signal = True
            return
    crowded = (
        early is None
        and s.n >= 65
        and s.population is not None
        and s.budget < 1500 * s.population.size
    )
    if crowded:
        num = max(num, 150)
    A = sparse(s, v, o, count=count, cfg=cfg, both=False, h=h)
    R = cloud(s, v, o, *A, cfg=c2, num=num)
    u, loss = choosefit(R)
    V, a, _b, _c = unpack(u, len(R.D))
    candidates = 0.5 + V @ R.D * 0.21 * np.sqrt(s.n)
    if (
        s.n <= 18
        and count == 6
        and max(abs(candidates[a.argmax()] - 0.5)) >= 0.48
        and h >= 0.0001
    ):
        trial = s.attempt(s.remaining, focus, R, u, v, o, c2, 25)
        if trial is not None:
            u = trial
            V, a, _b, _c = unpack(u, len(R.D))
            candidates = 0.5 + V @ R.D * 0.21 * np.sqrt(s.n)
    vals = s.batch(candidates)
    j = a.argmax()
    x = candidates[j]
    y = vals[j]
    if s.remaining > (51 if crowded else 41) * s.n:
        p = adjust(s, R, u, v, o)
        fnew = s.test(p)
        if fnew < y:
            x = p
            y = fnew
    # Reserve enough calls to finish an independent orientation when
    # a transverse fit would only leave room for a partial retry.
    retry = 420 * s.n + 2400
    reserve = retry < s.remaining < retry + 170 * s.n + 800
    if not reserve and _b[j] > 0.14 and loss > 1.0e-7 and s.remaining > 202 * s.n + 700:
        point = s.attempt(126 * s.n, broad, R, u, v, o)
        if point is not None and max(abs(point - 0.5)) < 0.498 and s.test(point) < y:
            x = point
    if max(abs(x - 0.5)) > 0.5:
        return
    if s.remaining < 5:
        return
    q = s.section(np.arange(s.n), x, s.remaining)
    q.test(x)
    q.attempt(q.remaining, descend, x.copy(), 0.096, 16)
    if q.remaining > 12 * s.n:
        q.attempt(
            min(38 * s.n, q.remaining - 12 * s.n),
            bfgs,
            economical=True,
            working_set=True,
        )
    q.attempt(q.remaining, cone2, steps=6)
    return loss


def recover_carrier(s):
    best = np.inf
    order = (2360, 3779, 588) if s.n <= 18 else (3779, 588, 2360)
    for seed in order:
        if s.remaining < max(5900, 170 * s.n):
            break
        from ._activity import canonical

        compact = s.population is not None and s.budget < 1500 * s.population.size
        q = s
        knobs = options(s.n)
        actual = seed
        if s.n <= 18 and seed == 2360:
            q = canonical(s, slope=True)
            actual = 3779
            knobs.update(
                cfg=(13, 16, 4, 0.65), c2=(13, 16, 4, 0.65), num=145, h=0.00015
            )
        if 23 <= s.n < 40 and compact and seed == 588:
            q = canonical(s)
            q.relative_noise = True
            knobs.update(c2=(14, 16, 5, 0.66), num=135, h=0.00003)
        if s.n >= 70 and compact and seed == 3779:
            s.attempt(7 * (s.n + 1), cuts)
            cache = getattr(s, "carrier_pilot", None)
            if cache is not None:
                g = abs(cache[2])
                if np.sum(g > 0.023 * max(g)) <= 0.78 * s.n:
                    q = canonical(s, slope=True)
                else:
                    compact = False
        val = q.attempt(q.remaining, reconstruct, actual, compact=compact, **knobs)
        if getattr(q, "stationary_signal", False):
            s.stationary_signal = True
        if getattr(s, "stationary_signal", False):
            from ._scatter import stationary

            return s.attempt(s.remaining, stationary)
        if val is not None:
            best = min(best, val)
        if best < 2.0e-7:
            break
    return best < 0.01
