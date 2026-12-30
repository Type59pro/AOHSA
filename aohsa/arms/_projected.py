"""Study nearly quadratic blocks by separating high and low curvature.

Hessian differences remove the stiff quadratic background. The periodic
directions are fitted on the resulting subspace. A second subspace can
support an axially symmetric square-root term with a quadratic trend.
"""

import numpy as np
from scipy.optimize import least_squares

from .._search import UnreliableModel
from .._local import curvature
from ._polynomial import quadratic


def space(s):
    n = s.n
    y = s.test(np.full(n, 0.5))
    H, g, x, c = curvature(s, np.full(n, 0.5), 0.038)
    a, U = np.linalg.eigh(H)
    I = a > max(a) * 0.002
    if not 0 < I.sum() < n - 2 or np.max(abs(a[~I])) > max(a) * 2.0e-4:
        raise UnreliableModel
    Q = U[:, I].T
    R = U[:, ~I].T
    x = x - ((Q @ g) / a[I]) @ Q
    for step in range(20):
        if np.max(abs(x - 0.5)) < 0.38:
            break
        x = x + (R @ (np.clip(x, 0.15, 0.85) - x)) @ R
    if np.max(abs(x - 0.5)) > 0.484:
        raise UnreliableModel
    # Improve the strong subspace at a point where the quadratic term is small.
    h = 0.000042
    H, g, x, c = curvature(s, x, h, dense=True)
    a, U = np.linalg.eigh(H)
    Q = U[:, I].T
    R = U[:, ~I].T
    x = x - ((Q @ g) / a[I]) @ Q
    return x, Q, R, a[I]


def second(s, x, R, h):
    n = len(R)
    base = s.test(x)
    t = np.vstack([R, -R])
    a = s.batch(x + h * t).reshape(2, n)
    A = np.diag(np.sum(a - base, axis=0))
    i, j = np.triu_indices(n, 1)
    V = np.vstack([R[i] + R[j], R[i] - R[j]])
    f = s.batch(x + h * np.vstack([V, -V])).reshape(2, 2, -1)
    A[i, j] = A[j, i] = ((f[:, 0] - f[:, 1]).sum(axis=0)) / 4
    return A / h**2


def harmonics(s, x, R, seed=372):
    n = len(R)
    rng = np.random.default_rng(seed)
    X = rng.uniform(-0.195, 0.195, (4, n)) @ R
    X = x + X / np.maximum(
        1.0, np.max(np.abs(X) / np.minimum(x, 1.0 - x), axis=1)[:, None] * 1.06
    )
    H = []
    for y in X:
        cur = [second(s, y, R, h) for h in [0.0006, 0.0012, 0.0024]]
        H.append((64 * cur[0] - 20 * cur[1] + cur[2]) / 45.0)
    H = np.array(H)
    D = H - H.mean(axis=0)
    T = np.linalg.eigh(np.sum(D @ D, axis=0))
    a, U = T
    high = a > 0.003 * max(a)
    if high.sum() >= n - 1 or not high.any():
        raise UnreliableModel
    V = U[:, high].T @ R
    B = U[:, ~high].T @ R
    return V, B, a


def contract(s, d, initial=4.0e-6):
    """Extrapolate a local floor and balance opposite sides of a square-root cusp."""
    d = d / np.linalg.norm(d)
    h = initial
    for k in range(13):
        x = s.x.copy()
        v = s.batch(x + h * np.array([-1.0, 1.0, -4.0, 4.0])[:, None] * d)
        minus, plus = v[:2] - (v[0] + v[1] - 0.5 * (v[2] + v[3]))
        if min(minus, plus) <= 0:
            return
        step = h * (minus * minus - plus * plus) / (minus * minus + plus * plus)
        s.test(x + step * d)
        h *= 0.15 if abs(step) < 0.7 * h else 0.82
    from ._cusp import refine

    refine(s)


def locatewaves(s, x, V):
    n = len(V)
    # Recover a harmonic frequency after cancelling the quadratic envelope.
    cap = np.min((np.minimum(x, 1.0 - x) - 0.002) / np.maximum(abs(V), 1.0e-18), axis=1)
    h = np.minimum(cap / 13, 0.015)
    u = np.arange(-12, 13)
    T = u[None, :] * h[:, None]
    Y = s.batch((x + T[:, :, None] * V[:, None, :]).reshape(-1, s.n)).reshape(n, -1)
    R = np.diff(Y, 3)
    A = R[:, 1:-1]
    B = (R[:, :-2] + R[:, 2:]) * 0.5
    co = np.sum(A * B, axis=1) / np.sum(A * A, axis=1)
    if (
        np.any(abs(co) >= 0.99999)
        or np.max(
            np.linalg.norm(B - co[:, None] * A, axis=1) / np.linalg.norm(A, axis=1)
        )
        > 1.0e-4
    ):
        raise UnreliableModel
    w = np.arccos(co) / h
    M = np.stack(
        [T * 0 + 1, T, T * T, np.cos(w[:, None] * T), np.sin(w[:, None] * T)], axis=-1
    )
    c, g, a, U, W = (np.linalg.pinv(M) @ (Y - Y[:, [12]])[:, :, None])[:, :, 0].T
    phi = np.arctan2(-W, -U)
    center = -0.5 * g / a
    t = (phi + 2 * np.pi * np.rint((center * w - phi) / (2 * np.pi))) / w
    if max(abs(t - center)) > 0.012:
        raise UnreliableModel
    return t


def observations(s, y, U, count, seed=1833):
    rng = np.random.default_rng(seed)
    V = rng.uniform(-0.495, 0.495, (count, s.n)) @ U.T
    A = V @ U
    x = V / np.maximum(
        1.0, np.max(np.where(A > 0, A / (0.998 - y), -A / (y - 0.002)), axis=1)[:, None]
    )
    return x, s.batch(y + x @ U)


def spherefit(X, Y, tries=4):
    n = X.shape[1]
    i, j = np.triu_indices(n)
    P = np.column_stack([np.ones(len(X)), X, X[:, i] * X[:, j]])
    shift = Y.mean()
    scale = Y.std()
    y = (Y - shift) / scale
    a = np.linalg.lstsq(P, y, rcond=None)[0]
    H = np.zeros((n, n))
    H[i, j] = a[n + 1 :]
    H += H.T
    strength, W = np.linalg.eigh(H)
    direction = W[:, 0]
    if min(strength) <= 0.0:
        raise UnreliableModel
    v = -np.linalg.solve(H, a[1 : n + 1])
    base = 0.5 * np.median(strength)

    def model(R, der=False):
        c = R[:n]
        u = R[n : 2 * n]
        a, b, k = R[-3:]
        A = X - c
        B = A - u
        r1 = (A * A).sum(axis=1)
        r2 = (B * B).sum(axis=1)
        z = B @ u
        f = r2 * r2 - z * z
        root = np.sqrt(abs(f) + 1.0e-25)
        if der:
            w = b * np.sign(f) / root
            G = -2 * a * A + w[:, None] * (-2 * r2[:, None] * B + z[:, None] * u)
            J = w[:, None] * (-2 * r2[:, None] * B - z[:, None] * (B - u))
            return np.column_stack([G, J, r1, root, np.ones(len(X))])
        return k + a * r1 + b * root - y

    record = (1.0e15, None)
    for i in range(tries):
        r = [0.16, 0.32, 0.062, 0.56][i // 2]
        if i % 2:
            r = -r
        u = direction * r
        c = v - 0.92 * u
        r0 = np.r_[c, u, 0.08 * base, 0.92 * base, 0.0]
        r0[-1] = -np.mean(model(r0))
        fit = least_squares(
            model,
            r0,
            jac=lambda r: model(r, True),
            method="lm",
            max_nfev=125,
            gtol=1.0e-14,
            ftol=1.0e-14,
            xtol=1.0e-14,
        )
        loss = abs(model(fit.x)).max()
        if loss < record[0] and min(fit.x[-3:-1]) > 0:
            record = (loss, fit.x)
        if loss < 1.0e-7:
            break
    if record[1] is None:
        raise UnreliableModel
    loss, a = record
    return a[:n], a[n : 2 * n], a[-1] * scale + shift, loss


def arrange(s):
    x, Q, R, a = space(s)
    V, U, e = harmonics(s, x, R)
    t = locatewaves(s, x, V)
    for seed in (1833, 6229, 2751):
        X, Y = observations(s, x, U, 450, seed)
        try:
            center, u, floor, loss = spherefit(X, Y, 8)
        except UnreliableModel:
            continue
        if loss < 1.0e-5:
            break
    else:
        raise UnreliableModel
    candidate = x + t @ V + center @ U
    s.test(candidate)
    for step in [1.0e-6, 1.0e-8]:
        near = s.batch(candidate + step * np.vstack([Q, -Q])).reshape(2, -1)
        g = (near[0] - near[1]) / (2 * step)
        candidate = candidate - (g / a) @ Q
        s.test(candidate)
    if loss > 1.0e-5:
        raise UnreliableModel
    contract(s, u @ U)
    return True


def study(s, I, J):
    seed = np.full(s.n, 0.5)
    q = s.section(J, seed, s.remaining)
    quadratic(q)
    if q.x is None:
        raise UnreliableModel
    seed[J] = q.x
    q = s.section(I, seed, s.remaining)
    return arrange(q)


def explore(s, tasks):
    if len(tasks) != 2 or not 1.0e-13 < getattr(s, "chord_residual", 1.0) < 1.0e-5:
        return
    I, J = sorted((t.indices for t in tasks), key=len, reverse=True)
    if not 5 <= len(I) <= 22 or len(J) < 2 or s.remaining < 200 * s.n:
        return
    if min(t.contrast for t in tasks) < 1.0e-3 * max(t.contrast for t in tasks):
        return
    with s.stage("components"), s.numerics():
        ok = s.attempt(min(0.68 * s.remaining, 40 * len(I) ** 2 + 1500), study, I, J)
    if ok:
        s.population.admit(s)
    return bool(ok)
