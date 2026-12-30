"""Search multiplicatively separated blocks of periodic angular ridges."""

import numpy as np
from scipy.linalg import qr, null_space
from numpy.linalg import norm
from .._search import UnreliableModel


def frame123(s, h, b, count, seed=786, block=12, mode=0):
    rng = np.random.default_rng(seed)
    n = s.n
    p = rng.uniform(0.26, 0.74, n)
    d = rng.normal(size=(count // block + 1, n))
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    d = np.repeat(d, block, axis=0)[:count]
    T = np.vstack([np.zeros(n), np.cumsum(d * b, axis=0)])
    R = np.vstack([np.zeros(n), s.eye])
    if mode == 1:
        R[0] = np.ones(n) * (1.0 - np.sqrt(n + 1)) / n
        R -= R.mean(axis=0)
    elif mode == 2:
        R = np.vstack([s.eye, -s.eye])
    elif mode == 3:
        R[0] = np.ones(n) * (1.0 - np.sqrt(n + 1)) / n
        R -= R.mean(axis=0)
        R = R @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    X = p + T[:, None, :] + h * R[None, :, :]
    y = s.batch(X.reshape(-1, n)).reshape(len(T), len(R))
    U = R - R.mean(axis=0)
    G = (y - y[:, [0]]) @ np.linalg.pinv(U).T / h
    return np.diff(G, axis=0)


def inferred(A, level=0.04, tau=0.019, mode=0):
    n = A.shape[1]
    L = np.linalg.norm(A, axis=1)
    scale = np.median(L)
    w = L > scale * level
    X = A[w] / np.maximum(0.25 * scale, L[w, None])
    if len(X) < n:
        raise UnreliableModel
    # Use supporting directions for sparse linear combinations of all samples.
    if mode == 0:
        C = X.copy()
    elif mode == 1:
        C = X[::2].copy()
    else:
        C = X[np.linalg.norm(X, axis=1) > 0.85]
    Z = C.copy()
    for cut in [0.26, 0.13, 0.07, 0.04, 0.02, tau, tau, tau, tau, tau]:
        c = X @ Z.T
        weights = 1.0 / (c * c + cut * cut) ** 0.68
        # Solve all low-dimensional normal equations.
        H = X.T @ np.transpose(X[None, :, :] * weights.T[:, :, None], (0, 1, 2))
        Z = np.linalg.solve(H, C[:, :, None])[:, :, 0]
        Z /= np.linalg.norm(Z, axis=1)[:, None]
    # Select representatives of the best sparse directions.
    T = Z @ X.T
    cost = np.sum(np.log(1 + (T / 0.04) ** 2), axis=1)
    mask = (abs(Z @ Z.T) > 0.96).sum(axis=1)
    rating = 1 / (cost + np.median(cost) * 0.18) * (1 - 0.32 / (mask + 0.1))
    F = Z * rating[:, None]
    _, _, piv = qr(F.T, pivoting=True, mode="economic")
    D = Z[piv[:n]]
    for cut in [0.12, 0.04, 0.022, 0.012, 0.012, 0.009]:
        M = np.linalg.inv(D).T
        v = X @ D.T
        W = 1.0 / (v * v + cut**2) ** 0.68
        H = X.T @ (X[None, :, :] * W.T[:, :, None])
        D = np.linalg.solve(H, M[:, :, None])[:, :, 0]
        D /= np.linalg.norm(D, axis=1)[:, None]
    return D


def quantized(A, D, rate=0.18, mode=0):
    G = np.vstack([np.zeros(A.shape[1]), np.cumsum(A, axis=0)])
    G -= G.mean(axis=0)
    U = G @ D.T
    S = U.std(axis=0)
    w = np.linspace(0.35, 5.4, 175)
    codes = U / S
    co = np.abs(np.exp((2.0j * np.pi) * codes[:, :, None] * w).mean(axis=0))
    m = np.argmax(co, axis=1)
    freq = w[m] / S
    W = D * freq[:, None]
    for j, h in enumerate(
        [
            0.17,
            0.12,
            0.09,
            0.077,
            0.06,
            0.05,
            0.042,
            0.032,
            0.026,
            0.02,
            0.016,
            0.012,
            0.009,
        ]
    ):
        P = G @ W.T
        Z = np.exp((2.0j * np.pi) * P)
        mean = Z.mean(axis=0)
        phase = np.angle(mean) / (2.0 * np.pi)
        K = np.rint(P - phase)
        offset = P - K - phase
        R = np.minimum(1.0, h / np.maximum(abs(offset), 1.0e-7)) ** 2.35
        G0 = G[None, :, :] - ((R.T @ G) / R.sum(axis=0)[:, None])[:, None, :]
        J = G0 * R.T[:, :, None]
        L = G0.transpose(0, 2, 1) @ J
        v = (J.transpose(0, 2, 1) @ offset.T[:, :, None])[:, :, 0]
        step = np.linalg.solve(L, v[:, :, None])[:, :, 0]
        W -= step
    E = W / np.linalg.norm(W, axis=1)[:, None]
    mask = (np.max(co, axis=1) < 0.32) | (np.linalg.norm(E - D, axis=1) > 0.35)
    E[mask] = D[mask]
    return E


def line_initial(s, D, r=0.038, grid=19):
    n = s.n
    x = np.full(n, 0.5)
    y = s.test(x)
    shift = np.linspace(-r, r, grid)
    for d in D:
        v = s.batch(x + shift[:, None] * d)
        i = v.argmin()
        if v[i] < y:
            x = x + shift[i] * d
            y = v[i]
        h = shift[1] - shift[0]
        for hh in [h * 0.4, h * 0.14]:
            a = np.array([-2.0, -1.0, 1.0, 2.0]) * hh
            v = s.batch(x + a[:, None] * d)
            i = v.argmin()
            if v[i] < y:
                x = x + a[i] * d
                y = v[i]
    return x, y


def refine(s, D, x, y, h=0.0023, ratio=0.32, pred=0, count=20, detail=None):
    for it in range(count):
        if detail is not None:
            detail.append((s.ne, x, y))
        for d in D:
            a = np.array([-1.0, 1.0, -2.0, 2.0]) * h
            values = s.batch(x + a[:, None] * d)
            i = values.argmin()
            F = values - y
            A, B, C, E = F
            q = C + E - A - B
            if q <= 0:
                if values[i] < y:
                    x = x + a[i] * d
                    y = values[i]
                continue
            slope = (C + E) * 0.25 / h
            if slope <= 0 or A + B < 0:
                if values[i] < y:
                    x = x + a[i] * d
                    y = values[i]
                continue
            odd = (B - A) * 0.5
            odd2 = (E - C) * 0.5
            estimate = (odd + pred * (odd - odd2)) / slope
            t = -np.clip(estimate, -1.55 * h, 1.55 * h)
            u = x + t * d
            cost = s.test(u)
            if cost < min(y, values[i]):
                x = u
                y = cost
            elif values[i] < y:
                x = x + a[i] * d
                y = values[i]
        h *= ratio
    return x, y


def detect_ridges(s, d):
    h = 2.7e-6
    y = s.batch(0.5 + (np.arange(-4, 5) * h)[:, None] * d)
    z = np.linalg.norm(np.diff(y))
    if z <= 0.0 or np.linalg.norm(np.diff(y, 3)) < 0.023 * z:
        return False
    return True


def factors(s):
    rng = np.random.default_rng(7245)
    p = rng.uniform(0.14, 0.86, s.n)
    v = rng.uniform(0.11, 0.89, s.n) - p
    moves = s.eye * v
    y = s.test(p)
    a = s.batch(p + moves) - y
    idx = np.argsort(-abs(a))
    j = idx[0]
    J = idx[1:]
    c = s.batch(p + moves[J] + moves[j]) - y - a[j] - a[J]
    div = np.maximum(1.0e-18, np.max(abs(a)))
    ok = abs(c) > 1.0e-9 * div
    if ok.sum() < s.n // 2:
        raise UnreliableModel
    u = (a[j] * a[J][ok]) / c[ok]
    off = np.median(u)
    valid = abs(u - off) < 1.0e-7 * abs(off)
    if off <= 0 or valid.sum() < max(4, int(0.48 * s.n)):
        raise UnreliableModel
    off = np.median(u[valid])

    def active(i, I, b):
        err = abs(a[i] * a[I] - b * off)
        return err > 1.0e-10 * div * (div + off)

    mask = active(j, J, c)
    groups = [np.sort(np.r_[j, J[mask]])]
    remaining = J[~mask]
    while len(remaining):
        i = remaining[0]
        I = remaining[1:]
        b = s.batch(p + moves[i] + moves[I]) - y - a[I] - a[i]
        mask = active(i, I, b)
        groups.append(np.sort(np.r_[i, I[mask]]))
        remaining = I[~mask]
    return sorted(groups, key=len, reverse=True), abs(y) / off


def block(s, seed=725, points=14, h=0.29, b=6.0, order=1, parallel=False):
    A = frame123(
        s, h * 1.0e-12, b * 1.0e-12, max(points * s.n, 98), seed=seed, mode=order
    )
    D = inferred(A)
    D = quantized(A, D)
    D = D[np.argsort(-np.linalg.norm(np.linalg.inv(D).T, axis=1))]
    x, y = profile130(s, D, 1) if parallel else line_initial(s, D)
    x, y = refine(s, D, x, y, h=0.0016, ratio=0.26, pred=0, count=18)
    return x, y


def pinpoint(s, p, v, r=0.047, N=70, repeat=44):
    T = np.linspace(-r, r, N)
    h = T[1] - T[0]
    Y = s.batch(p + T[:, None] * v)
    score = np.zeros(N)
    for gap in [1, 2, 3]:
        score[gap:-gap] += (
            0.5 * (Y[2 * gap :] + Y[: -2 * gap]) - Y[gap:-gap]
        ) / np.sqrt(gap)
    t = T[np.argmax(score)]
    c = (np.sqrt(5) - 1) * 0.5
    a = t - h
    b = t + h
    t1 = b - (b - a) * c
    t2 = a + (b - a) * c
    y1, y2 = s.batch(p + np.array([t1, t2])[:, None] * v)
    for _ in range(repeat):
        if y1 < y2:
            b, t2, y2 = t2, t1, y1
            t1 = b - (b - a) * c
            y1 = s.test(p + t1 * v)
        else:
            a, t1, y1 = t1, t2, y2
            t2 = a + (b - a) * c
            y2 = s.test(p + t2 * v)
    return 0.5 * (a + b)


def row(s, p, v, t, a=6.0e-12, h=2.7e-12):
    n = s.n
    R = np.vstack([s.eye, np.ones(n) * (1 - np.sqrt(n + 1)) / n])
    R -= R.mean(axis=0)
    P = p + t * v
    Y = s.batch(np.vstack([P + a * v + h * R, P - a * v + h * R])).reshape(2, -1)
    G = (Y[0] - Y[1]) @ R / h
    return G / norm(G), norm(G)


def correct(q, P, u, h, a):
    n = q.n
    R = null_space(np.ones((1, n))) @ null_space(u[None, :]).T
    Y = q.batch(np.vstack([P + a * u + h * R, P - a * u + h * R, P]))
    G = (Y[:n] - Y[n : 2 * n]) @ R / h
    c = np.mean(Y[:n] + Y[n : 2 * n] - 2 * Y[-1]) / a
    w = u * c + G
    return w / norm(w), norm(w)


def planes(q, ratio, N=65, r=0.054, seed=827, repeat=51):
    n = q.n
    rng = np.random.default_rng(seed)
    Q = np.eye(n)
    S = []
    ys = []
    h = max(0.34, min(6.0, 0.35 * (ratio / 100.0) ** 0.71)) * 1e-12
    loop = 0
    while len(S) < n and loop < n + 5:
        k = len(S)
        loop += 1
        p = 0.5 + rng.uniform(-0.023, 0.023, n)
        v = rng.normal(size=len(Q)) @ Q
        v *= np.sqrt(len(Q)) / norm(v)
        t = pinpoint(q, p, v, r=min(r, 0.416 / max(abs(v))), N=N, repeat=repeat)
        u, g = row(q, p, v, t, a=6.0e-12, h=3.0e-12)
        P = p + t * v
        hq, aq = 0.72 * h, 0.28 * h
        w, g2 = correct(q, P, u, hq, aq)
        if norm(w - u) > 0.32 or g2 < 0.45 * g:
            continue
        u = w
        if norm(Q @ u) < 0.55:
            continue
        S.append(u)
        ys.append(u @ (P - 0.5))
        Q = null_space(np.array(S)).T
    if len(S) != n:
        raise UnreliableModel
    x = 0.5 + np.linalg.solve(S, ys)
    if np.max(abs(x - 0.5)) > 0.45:
        raise UnreliableModel
    D = np.linalg.inv(S).T
    D /= norm(D, axis=1)[:, None]
    y = q.test(x)
    if getattr(q, "brief_chain", False):
        return refine(q, D, x, y, h=0.0008, ratio=0.245, count=17)
    return refine(q, D, x, y, h=0.0016, ratio=0.26, count=18)


def discover(s, d=None):
    if d is not None and not detect_ridges(s, d):
        return
    groups, ratio = factors(s)
    if len(groups) < 2 or max(map(len, groups)) > 20 or min(map(len, groups)) < 2:
        return
    forecast = sum(
        (max(14 * len(g), 98) + 1) * (len(g) + 1) + 117 * len(g) + 1 for g in groups
    )
    plane_cost = sum((215 + 4 * len(g)) * len(g) + 3 for g in groups)
    use_planes = plane_cost + 100 < s.remaining
    if not use_planes and forecast + 4 > s.remaining:
        return
    x = np.full(s.n, 0.5)
    unreliable = []
    hh = 0.29 if ratio < 320.0 else min(0.86, 0.33 * np.sqrt(ratio / 300.0))
    for ids in groups:
        q = s.section(ids, np.full(s.n, 0.5), s.remaining)
        out = (
            q.attempt(q.remaining, planes, ratio)
            if use_planes
            else q.attempt(q.remaining, block, h=hh, b=6 if hh < 0.4 else 10.0)
        )
        if out is not None:
            x[ids] = out[0]
            v = out[0]
            y = out[1]
            a, b = q.batch(
                v
                + np.array([1.0e-5, -1.0e-5])[:, None] * np.cos(1.394 * np.arange(q.n))
            )
            err = abs(a - b) / max(1.0e-18, abs(a - y) + abs(b - y))
            if err > 1.0e-5 or (use_planes and s.n <= 22):
                unreliable.append((err, ids))
        else:
            unreliable.append((1.0, ids))
    s.test(x)
    for err, ids in sorted(unreliable, key=lambda z: -z[0]):
        if use_planes and s.remaining > (196 + 4 * len(ids)) * len(ids) + 8:
            q = s.section(ids, np.full(s.n, 0.5), s.remaining)
            prev = q.test(x[ids])
            out = q.attempt(q.remaining, planes, ratio, N=45, seed=1883)
            if out is not None and out[1] < prev:
                x[ids] = out[0]
                s.test(x)
                continue
        for seed, h, data in [(1883, hh * 1.18, True), (833, hh * 0.78, False)]:
            if (
                s.remaining
                < (max(14 * len(ids), 98) + 1) * (len(ids) + 1) + 118 * len(ids) + 6
            ):
                break
            q = s.section(ids, np.full(s.n, 0.5), s.remaining)
            prev = q.test(x[ids])
            out = q.attempt(q.remaining, block, h=h, b=7.4, seed=seed, parallel=data)
            if out is not None and out[1] < prev:
                x[ids] = out[0]
                v = out[0]
                y = out[1]
                s.test(x)
                a, b = q.batch(
                    v
                    + np.array([1.0e-5, -1.0e-5])[:, None]
                    * np.cos(1.394 * np.arange(q.n))
                )
                if abs(a - b) < 1.0e-5 * (abs(a - y) + abs(b - y)):
                    break
    return s.test(x)


def profile130(q, D, order=0):
    n = q.n
    x = np.full(n, 0.5)
    T = np.linspace(-0.032, 0.032, 15)
    scores = q.batch((x + T[None, :, None] * D[:, None, :]).reshape(-1, n)).reshape(
        n, -1
    )
    t = T[scores.argmin(axis=1)]
    if order == 1:
        Z = 0.0023 * np.array([-2.0, -1.0, 1.0, 2.0])
        v = q.batch(
            (x + (t[:, None] + Z[None, :])[:, :, None] * D[:, None, :]).reshape(-1, n)
        ).reshape(n, -1)
        idx = v.argmin(axis=1)
        t += np.where(v.min(axis=1) < scores.min(axis=1), Z[idx], 0.0)
    elif order == 2:
        t1 = T[np.argsort(scores, axis=1)[:, 1]]
        Z = 0.0023 * np.array([-1.0, 1.0])
        a = np.column_stack([t, t1])[:, :, None] + Z
        v = q.batch((x + a.reshape(n, -1, 1) * D[:, None, :]).reshape(-1, n)).reshape(
            n, -1
        )
        idx = v.argmin(axis=1)
        t = np.where(
            v.min(axis=1) < scores.min(axis=1), a.reshape(n, -1)[np.arange(n), idx], t
        )
    x += t @ D
    y = q.test(x)
    for h in [0.0038, 0.0014] if order == 0 else [0.0023]:
        Z = h * np.array([-2.0, -1.0, 1.0, 2.0])
        for u in D:
            v = q.batch(x + Z[:, None] * u)
            j = v.argmin()
            if v[j] < y:
                x += Z[j] * u
                y = v[j]
    return x, y
