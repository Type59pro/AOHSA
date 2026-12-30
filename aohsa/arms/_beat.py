"""Recover a multiplicative carrier in a tilted subspace.

Project the gradient on a sampled chord away from the low-frequency
trend and smooth multiples of the observed values. A closed orbit
in two of the resulting directions reveals weaker linked directions.
Measure transverse phase shifts to correct the frame before taking
paired readings. Both planes share the original unit-box constraints.
"""

import math
from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space

from .._search import UnreliableModel
from ._activity import precise
from ._paired import (
    Profile,
    along,
    base,
    double,
    estimate,
    evaluate,
    make,
    obtainB,
    unpack,
)


def dense(s):
    rng = np.random.default_rng(184)
    U = rng.permutation(s.eye)[: min(7, s.n)]
    M = max(
        [make(s, z, k=12, h=0.00249, order=2, degree=7) for z in U],
        key=lambda v: v.score,
    )
    _, z, _ = evaluate(M, 0.078 * U, True)
    return min(z) > 0.00012 * M.score or (
        min(z) > 0.000032 * M.score and np.median(z) > 0.012 * M.score
    )


def peak(s, v, x, h, m=6, dh=2.0e-6):
    n = s.n
    t = np.arange(m + 1) - m / 2
    P = x + t[:, None] * h * v
    y = s.batch(P)
    Y = s.batch((P[:, None, :] + dh * s.eye).reshape(-1, n)).reshape(len(P), n)
    G = (Y - y[:, None]) / dh
    w = np.array([(-1) ** i * math.comb(m, i) for i in range(m + 1)])
    a = w @ G
    return a / np.linalg.norm(a)


def pilot(s, seed=73, first=0.00043, hs=(0.00117, 0.00117, 0.00117), m=6, dh=1.0e-6):
    n = s.n
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    v /= np.linalg.norm(v)
    x = 0.5 + rng.uniform(-0.03, 0.03, n)
    for h in (first * np.sqrt(n), *hs):
        v = peak(s, v, x, h, m, dh)
        x += 0.002 * rng.normal(size=n)
        yield v


def project(s, v, num=24, h=0.00097, dh=4.0e-7, p=7, q=5, form=1, rho=0, seed=4841):
    n = s.n
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, num)
    x = 0.5 + rng.uniform(-rho, rho, n)
    P = x + 0.5 * h * (num - 1) * np.outer(t, v)
    y = s.batch(P)
    E = s.eye if form == 1 else np.vstack([s.eye, -s.eye])
    Y = s.batch((P[:, None, :] + dh * E).reshape(-1, n)).reshape(len(P), -1)
    G = (Y[:, :n] - y[:, None]) / dh if form == 1 else (Y[:, :n] - Y[:, n:]) / (2 * dh)
    A = np.polynomial.chebyshev.chebvander(t, max(p, q))
    z = y - A[:, :4] @ np.linalg.lstsq(A[:, :4], y, rcond=None)[0]
    Q = np.linalg.qr(
        np.column_stack([A[:, : p + 1], z[:, None] * A[:, : q + 1]]), mode="complete"
    )[0][:, p + q + 2 :]
    C = Q.T @ G
    u, a, V = np.linalg.svd(C, full_matrices=False)
    return V, a


def stage(s, seed=1):
    v = list(pilot(s, seed, hs=(0.00117, 0.00117)))[-1]
    V, a = project(s, v, num=20, p=6, q=5)
    return V, a


def arrange(s, seed, steps=1, mask=2.0e-3):
    v, a = stage(s, seed)
    if s.n > 18 and (a[1] < 1.0e-5 * a[0] or a[1] > 0.35 * a[0]):
        v, a = stage(s, seed + 1)
    if steps == 0:
        return v[:2]
    n = s.n
    V, b = project(
        s,
        v[0],
        num=25,
        h=0.00172,
        p=8,
        q=6,
        form=1 if steps == 1 else 2,
        dh=3.0e-7 if steps == 1 else 2.0e-6,
    )
    k = min(5, max(2, sum(b > b[0] * mask)))
    return V[:k]


def curve(
    s, V, num=65, p=13, q=7, h=0.12, rho=0.0, dh=2.0e-6, seed=111, form=2, pattern=0
):
    rng = np.random.default_rng(seed)
    n = s.n
    A = rng.normal(size=(2, len(V)))
    R = np.linalg.qr(A.T)[0].T[:2] @ V
    if len(R) < 2:
        R = np.vstack([R, np.zeros_like(R)])
    t = np.arange(num) * 2 * np.pi / num
    x = 0.5 + rng.uniform(-rho, rho, n)
    if not pattern:
        P = x + h * np.stack([np.cos(t), np.sin(t)], axis=1) @ R
        m = t[:, None] * np.arange(1, p + 1)
        S = np.column_stack(
            [np.ones(num), np.stack([np.cos(m), np.sin(m)], axis=2).reshape(num, -1)]
        )
        Z = S[:, : 2 * q + 1]
    else:
        t = np.cos((np.arange(num) + 0.5) * np.pi / num)
        m = np.polynomial.chebyshev.chebvander(t, p)
        P = x + h * np.column_stack([t, 0.61 * m[:, 2]]) @ R
        S = m
        Z = S[:, : q + 1]
    E = s.eye if form == 1 else np.vstack([s.eye, -s.eye])
    y = s.batch(P)
    Y = s.batch((P[:, None, :] + dh * E).reshape(-1, n)).reshape(len(P), -1)
    G = (Y[:, :n] - y[:, None]) / dh if form == 1 else (Y[:, :n] - Y[:, n:]) / (2 * dh)
    z = y - S[:, :7] @ np.linalg.lstsq(S[:, :7], y, rcond=None)[0]
    Q = np.linalg.qr(np.column_stack([S, z[:, None] * Z]), mode="complete")[0][
        :, S.shape[1] + Z.shape[1] :
    ]
    C = Q.T @ G
    u, a, V = np.linalg.svd(C, full_matrices=False)
    return V, a


def refine(
    s,
    A,
    seed=79,
    p=12,
    q=7,
    num=0,
    delta=0.082,
    amp=0.078,
    dh=1.6e-6,
    both=True,
    form=2,
    verbose=False,
):
    n = s.n
    m = len(A)
    if num == 0:
        num = 2 * (p + q) + m + 12
    C = null_space(A).T
    rng = np.random.default_rng(seed)
    R = np.linalg.qr(rng.normal(size=(m, 2)))[0].T @ A
    if len(R) < 2:
        R = np.vstack([R, np.zeros_like(R)])
    t = 2 * np.pi * np.arange(num) / num
    X = 0.5 + amp * np.column_stack([np.cos(t), np.sin(t)]) @ R
    angles = t[:, None] * np.arange(1, p + 1)
    U = np.column_stack(
        [
            np.ones(num),
            np.stack([np.cos(angles), np.sin(angles)], axis=2).reshape(num, -1),
        ]
    )
    y = s.batch(X)

    def read(H):
        V = (X[:, None, :] + H).reshape(-1, n)
        return s.batch(V).reshape(num, -1)

    G = (
        (read(dh * A) - read(-dh * A)) / (2 * dh)
        if form == 2
        else (read(dh * A) - y[:, None]) / dh
    )
    z = y - U[:, :7] @ np.linalg.lstsq(U[:, :7], y, rcond=None)[0]
    D = U[:, : 2 * q + 1]
    H = np.column_stack([U, z[:, None] * D])
    Q = np.linalg.qr(H, mode="complete")[0][:, H.shape[1] :]
    J = Q.T @ G
    a = np.linalg.svd(J, compute_uv=False)
    if s.n >= 65 and min(a) < 0.0009 * max(a) and seed == 74:
        return refine(s, A, 149, p, q, num, delta, amp, dh, both, 1, verbose)
    if s.n < 65 and min(a) < 0.016 * max(a) and seed < 600:
        return refine(s, A, seed + 241, p, q, num, delta, amp, dh, both, form, verbose)
    Y = read(delta * (np.vstack([C, -C]) if both else C))
    u = Q.T @ (Y - y[:, None])
    w = np.linalg.lstsq(J, u, rcond=None)[0]
    L = np.linalg.pinv(H)[U.shape[1] :]
    for _ in range(3):
        b = D @ (L @ (Y - G @ w))
        Ji = Q.T @ (G * b.T[:, :, None])
        w = (np.linalg.pinv(Ji) @ u.T[:, :, None])[:, :, 0].T
    dd = (w[:, : len(C)] - w[:, len(C) :]) * 0.5 / delta if both else w / delta
    if np.linalg.norm(dd) > 0.002:
        return A

    return np.linalg.qr((A + dd @ C).T)[0].T


def frame(s, seed=1, rule=1, mode=0):
    U = arrange(s, seed, rule)
    n = s.n
    num, h, p, q = (55, 0.055, 13, 7) if n <= 16 else (62, 0.098, 13, 6)
    d, c = curve(
        s,
        U,
        num=num,
        h=h,
        p=p,
        q=q,
        dh=2.5e-6 if mode == 0 else 5.0e-8,
        seed=seed + 93,
        form=2 if mode == 0 else 1,
    )
    r = c[:-1] / np.maximum(c[1:], c[0] * 1.0e-9)
    k = 1 + np.argmax(r)
    return d[:k], c


def build(
    s,
    A,
    C,
    count=11,
    sites=70,
    rho=0.29,
    h=0.012,
    ma=2,
    k=12,
    order=2,
    degree=7,
    seed=584,
    seed2=481,
):
    I = A[0]
    M = make(s, I, k=k, h=0.0011, degree=degree, order=order)
    d = s.n
    n = len(C)
    if n < 3 or len(A) < 1:
        raise UnreliableModel
    rng = np.random.default_rng(seed2)
    # Build an orthogonal plane in the fast component.
    V = rng.choice([-1.0, 1.0], (len(A), len(A))) + 0.13 * rng.normal(
        size=(len(A), len(A))
    )
    W = np.linalg.qr(V)[0].T[:ma] @ A
    U = rng.normal(size=(count, len(W)))
    U /= np.linalg.norm(U, axis=1)[:, None]
    T = U @ W
    T *= np.minimum(0.355 / np.max(abs(T), axis=1), rho * np.sqrt(d))[:, None]
    T *= np.linspace(0.08, 1.0, count)[:, None] ** 0.53
    T[0] = 0
    I = M.T[-1] / np.linalg.norm(M.T[-1])
    P = []
    T2 = []
    for t in T:
        best = None
        for _ in range(4):
            r = t + (rng.normal(size=len(W)) @ W) * 0.0016
            L = make(s, I, r, k, 0.00112, degree, order)
            if best is None or L.score > best.score:
                best = L
            if L.score > M.score * 0.84:
                break
        P.append(best)
        T2.append(best.r)
    T = np.array(T2)
    if n > 6:
        D = np.linalg.qr(rng.normal(size=(n, n)))[0] @ C
        h = min(h, 0.133 / np.max(abs(D)))
        F = np.array([evaluate(L, h * D) for L in P])
        G = double(F) @ D / h
        _, a, Q = np.linalg.svd(G @ C.T, full_matrices=False)
        Z = Q[:5] @ C
    else:
        D = C
        F = None
        Z = D
        a = np.ones(n)
        G = np.zeros((count, d))
    X = rng.normal(size=(sites, len(Z))) @ Z
    m = sites // 3
    X[:m] = (
        Z[rng.integers(0, len(Z), m)] * rng.choice([-1, 1], m)[:, None] + 0.09 * X[:m]
    )
    X *= np.minimum(
        0.472 / np.max(abs(X), axis=1), 0.29 * np.sqrt(n) / np.linalg.norm(X, axis=1)
    )[:, None] * rng.uniform(0.075, 1.0, (sites, 1))
    l = 0.491 + np.min(T, axis=0)
    r = 0.491 - np.max(T, axis=0)
    X /= np.maximum(1, np.max(np.where(X < 0, -X / l, X / r), axis=1))[:, None]
    X[0] = 0.0
    Y = np.array([evaluate(L, X) for L in P])
    if np.std(double(Y)) < 0.00002:
        raise UnreliableModel
    return SimpleNamespace(
        M=M, A=A, B=C, T=T, W=W, D=D, F=F, G=G, Z=Z, X=X, Y=Y, P=P, h=h, a=a, d=s.n
    )


def trans(s, F, u, I, k=12, h=0.00118, degree=7, order=2, t=0.134, m=1):
    R = F.R
    V, a, b, _c = unpack(u, F.p)
    j = a.argmax()
    scale = F.scale
    B = null_space(R.W @ R.A.T).T @ R.A
    Z = F.Z
    P = V[:, : len(Z)]
    C = np.vstack([np.zeros(len(Z)), P * 0.74, -P * 0.69, P[j], 0.36 * P[j]])
    Y = C @ Z * scale
    Y *= np.minimum(1.0, 0.454 / np.maximum(1.0e-14, np.max(abs(Y), axis=1)))[:, None]
    Zn = Y @ F.Q.T / scale
    RR, y0 = base(V, a, b, Zn)
    limits = np.minimum(t, 0.429 / np.maximum(1.0e-10, np.max(abs(B), axis=1) * scale))
    margin = 0.487 - np.max(abs(Y), axis=0)
    limits = np.minimum(
        limits, np.min(margin / np.maximum(1.0e-12, abs(B) * scale), axis=1)
    )

    def model(T):
        L = make(s, I, T, k, h, degree, order)
        return evaluate(L, Y)

    a0 = model(np.zeros(s.n))
    obs = np.array([model(di * amp * scale) for di, amp in zip(B, limits)]) - a0 + y0
    z, _loss = along(RR, a, obs, limits)
    # An unusually large translation can be a false amplitude root.
    # Only resample the directions responsible for the excess energy.
    if s.n >= 19 and np.sum(z[:, j] ** 2) > 0.72 * b[j]:
        idx = np.flatnonzero(
            abs(z[:, j]) > np.clip(1.6 * np.sqrt(b[j] / len(z)), 0.32, 0.51)
        )
        if len(idx):
            step = np.minimum(limits[idx] * 0.45, 0.03)
            obs2 = (
                np.array([model(B[i] * u * scale) for i, u in zip(idx, step)]) - a0 + y0
            )
            z[idx] = along(RR, a, obs2, step)[0]
    return V @ F.Q + z.T @ B


def improve(s, F, u, anchor=0.58, h=0.079, num=None):
    R = F.R
    V, a, b, _ = unpack(u, F.p)
    j = a.argmax()
    iz = len(R.Z)
    base0 = (V[j, :iz] @ R.Z) * F.scale * anchor
    r = 0.466 - np.max(abs(R.T), axis=0) - h * np.max(abs(R.D), axis=0)
    base0 = base0 * min(1.0, np.min(r / np.maximum(abs(base0), 1.0e-15)))
    X = (R.T + base0) @ F.Q.T / F.scale
    if num is None:
        num = len(R.P)
    X = X[:num]
    y = np.array(
        [evaluate(L, base0 + np.vstack([np.zeros(s.n), h * R.D])) for L in R.P[:num]]
    )
    RR, y0 = base(V, a, b, X)
    z, cost = along(RR, a, y[:, 1:].T - y[:, 0] + y0, h / F.scale, maxnorm=0.7)
    p = z.T @ R.D
    correction = p - p @ R.Z.T @ R.Z
    return correction


def guess(s, A, tries=50, count=11, sites=65, k=12, degree=7, order=2, **kw):
    C = null_space(A).T
    R = build(s, A, C, count=count, sites=sites, k=k, degree=degree, order=order, **kw)
    F = Profile(R)
    u, loss, _, _ = estimate(F, tries=tries, short=min(38, sites))
    V, a, b, _c = unpack(u, F.p)
    if loss > 1.5e-6 or max(a) < 3.85:
        t, score, _, _ = estimate(F, tries=218, short=0, accept=1.2e-7, seed=336)
        if score < loss:
            u, loss = t, score
            V, a, b, _c = unpack(u, F.p)
    if 18 <= s.n < 40 and loss < 1.0e-7:
        u, loss = F.step(u, steps=110, eps=2.0e-11)
        V, a, b, _c = unpack(u, F.p)
    if len(A) > len(R.W):
        P = trans(s, F, u, A[0], k=k, h=0.00112, degree=degree, order=order)
    else:
        P = V @ F.Q
    j = a.argmax()
    if (
        19 <= s.n <= 55
        and len(A) > len(R.W)
        and np.linalg.norm(P[j] - V[j] @ F.Q) ** 2 > 1.03 * b[j]
    ):
        P = trans(s, F, u, A[0], k=k, h=0.00112, degree=degree, order=order, t=0.026)
    ref = obtainB(F, u, P)
    if (
        18 <= s.n < 40
        and len(A) > len(R.W)
        and np.linalg.norm(ref[j] - V[j] @ F.Q) ** 2 > 1.0 * b[j]
        and s.remaining > 4200
    ):
        Z = trans(s, F, u, A[0], k=k, h=0.00112, degree=degree, order=order, t=0.010)
        w = obtainB(F, u, Z)
        if s.test(0.5 + w[j] * F.scale) < s.test(0.5 + ref[j] * F.scale):
            ref = w
            P = Z
    if (
        19 <= s.n <= 55
        and (s.n < 38 or loss > 4.0e-7)
        and s.remaining > (len(R.D) + 1) * len(R.P) * k + 1830
        and R.F is not None
    ):
        # Re-measure the transverse amplitudes near the sharpest
        # component, where its share of the response increases.
        P1 = P + improve(s, F, u, anchor=0.94, h=0.041)
        if s.test(0.5 + F.scale * P1[j]) < s.test(0.5 + F.scale * ref[j]):
            ref = P1
    P = ref
    x = 0.5 + P[a.argmax()] * F.scale
    if max(abs(x - 0.5)) > 1.3 or loss > 0.004:
        return
    if s.n >= 38 and s.remaining < 4300:
        from ._carrier import descend
        from ._activity import squeeze

        x = np.clip(x, 0.0, 1.0)
        sub = s.section(np.arange(s.n), x, s.remaining)
        sub.test(x)
        sub.attempt(sub.remaining, descend, x.copy(), 0.22, 18)
        sub.attempt(sub.remaining, squeeze, 8)
    else:
        precise(s, np.clip(x, 0.0, 1.0))
    return True


def planes(s, seed=1):
    v = list(pilot(s, seed, hs=(0.00117,)))[-1]
    V, _ = project(s, v, num=15, h=0.0011, dh=4.0e-7, p=5, q=3, form=1)
    U, b = project(s, V[0], num=19, h=0.0032, dh=3.0e-7, p=7, q=4, form=1)
    k = min(6, max(2, sum(b > b[0] * 0.003)))
    if b[-1] > 0.00046 * b[0]:
        k = 2
    return U[:k], b


def initial(s, V, seed, num=56, p=11, q=5, h=0.11, dh=1.6e-7):
    d, c = curve(s, V, num=num, h=h, p=p, q=q, dh=dh, seed=seed + 93, form=1)
    r = c[:-1] / np.maximum(c[1:], c[0] * 5.0e-6)
    k = 1 + np.argmax(r)
    return d[:k], c


def wide(s, seed=1):
    from ._carrier import descend
    from ._activity import squeeze

    U, val = planes(s, seed)
    # A flat tail indicates a contaminated angular pilot. Obtain a fresh plane, with a shorter stencil to keep room for local capture.
    retry = val[-1] > 0.00080 * val[0]
    if retry:
        v = list(pilot(s, seed + 2, hs=(0.00117,)))[-1]
        V, _ = project(s, v, num=14, h=0.0011, dh=4.0e-7, p=5, q=3, form=1)
        U = V[:2]
    rich = len(U) >= 4 and val[-1] < 0.0001 * val[0] and val[-2] < 0.31 * val[-3]
    A, a = initial(
        s, U, seed + 2 if rich else seed, 56 if retry else 60, 13, 5, 0.2, 1.3e-7
    )
    if not 2 <= len(A) <= 19:
        return
    f = refine(
        s,
        A,
        p=12,
        q=6,
        num=2 * (12 + 6) + len(A) + 10,
        amp=0.087,
        seed=74 if len(A) >= 13 else 149,
        dh=8e-08 if retry or rich or len(A) >= 13 else 1.6e-6,
        form=1 if retry or rich or len(A) >= 13 else 2,
        delta=0.009,
        both=False,
    )
    C = null_space(f).T
    k = 9
    R = build(
        s,
        f,
        C,
        count=7 if retry else 8,
        sites=28 if retry else (28 if rich else 30),
        k=k,
        degree=6,
        order=1,
        h=0.058,
        seed2=481,
    )
    F = Profile(R)
    u, loss, _, _ = estimate(F, tries=80, short=32, accept=6.0e-7)
    V, a, _, _ = unpack(u, F.p)
    if loss > 8.0e-7 or max(a) < 3.8:
        t, score, _, _ = estimate(F, tries=115, short=0, accept=5.0e-7, seed=336)
        if score < loss:
            u, loss = t, score
            V, a, _, _ = unpack(u, F.p)
    if rich or retry or loss > 1.0e-6:
        u, loss = F.step(u, steps=120, eps=1.0e-10)
        V, a, _, _ = unpack(u, F.p)
    if loss > 0.005:
        return
    P = (
        trans(s, F, u, f[0], k=k, h=0.00112, degree=6, order=1, t=0.134)
        if len(f) > len(R.W)
        else V @ F.Q
    )
    P = obtainB(F, u, P)
    x = 0.5 + P[a.argmax()] * F.scale
    x = np.clip(x, 0.0, 1.0)
    sub = s.section(np.arange(s.n), x, s.remaining)
    sub.test(x)
    sub.attempt(
        sub.remaining,
        descend,
        x.copy(),
        0.22,
        19,
        0.1 if retry else (0.25 if rich else 0.1),
        0,
    )
    sub.attempt(sub.remaining, squeeze, 8)
    return True


def recover(s, seed=1):
    if s.n >= 65:
        return wide(s, seed=1)
    d = s.n
    A, c = frame(s, seed)
    gap = max(c[:-1] / c[1:])
    if 18 <= s.n < 40 and (gap < 1800 or c[len(A) - 1] < c[0] * 0.0025):
        A, c = frame(s, seed + 4)
        gap = max(c[:-1] / c[1:])
    if s.n < 15 and (len(A) > s.n - 4 or len(A) < 2 or gap < 100):
        A, c = frame(s, seed + 4)
        gap = max(c[:-1] / c[1:])
    opts = dict(
        amp=0.046 if d < 15 else 0.1, p=15 if d < 15 else 13, q=9 if d < 15 else 7
    )
    if d >= 19 and gap < 18000:
        delta = 0.0032
    else:
        delta = 0.05 if d < 15 else 0.083
    if 19 < d < 40 and len(A) <= 6:
        opts["seed"] = 320
    A1 = refine(s, A, delta=delta, both=d <= 30, **opts)
    par = dict(k=10, degree=6, order=2, count=9, sites=51, tries=70, h=0.016)
    if d < 15:
        par.update(k=13, degree=8, sites=65, count=11, seed2=934)
    return guess(s, A1, **par)
