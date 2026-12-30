"""Search a tilted quadratic valley with an overlapping square-root cusp.

At a fixed offset each smooth chord is a quadratic plus the square root
of a quartic. Removing the same polynomial part on many chords recovers
the center of the remaining ellipsoid without a full fourth-order tensor.
"""

import numpy as np

from .._local import curvature
from .._search import Search, UnreliableModel
from ._congruence import Slice, commute, identify
from ._projected import contract, observations, spherefit
from ._ridges import common, diffmat, orthogonal, shiftwave, tune, valley


def isol(s, x, U):
    t = np.linspace(-0.107, 0.107, 11)
    Y = s.batch((x + t[:, None, None] * U).reshape(-1, s.n)).reshape(len(t), -1)
    z = np.max(abs(np.diff(Y, n=4, axis=0)), axis=0)
    v = np.max(abs(np.diff(Y, n=2, axis=0)), axis=0)
    w = np.max(abs(np.diff(Y, n=5, axis=0)), axis=0)
    I = (w > 1.0e-10 * np.max(v)) & (v < 0.009 * np.max(v)) & (z < 0.0015 * np.max(z))
    if I.sum() < 2:
        # A locally isotropic slice can suppress the odd differences.
        # Check for a narrow cluster of recurring positive curvatures.
        mask = (v < 0.009 * np.max(v)) & (z < 1.0e-6 * np.max(z))
        if mask.sum() >= 3:
            common = np.median(v[mask])
            I |= mask & (abs(v - common) < 0.009 * common)
    return U[~I], U[I]


def couple(s, x, V, W, h):
    A = np.vstack([V, W])
    _g, k = diffmat(s, x, A, h, True)
    G = h * (V[:, None, :] + W).reshape(-1, s.n)
    v, w = s.batch(x + np.vstack([G, -G])).reshape(2, -1)
    H = ((v + w - 2 * s.test(x)) / h**2).reshape(len(V), len(W))
    return (H - k[: len(V), None] - k[len(V) :]) * 0.5, k


def align_local(s, y, R, W, Z, h=0.00015):
    from scipy.linalg import expm, solve_sylvester

    V = np.vstack([R, Z])
    L, k = couple(s, y, V, W, h)
    J = curvature(Slice(s, R.T, y), np.full(len(R), 0.5), h)[0]
    A = np.diag(k[: len(V)])
    A[: len(R), : len(R)] = J
    B = curvature(Slice(s, W.T, y), np.full(len(W), 0.5), h)[0]
    E = solve_sylvester(A, -B, -L)
    X = np.zeros((len(V) + len(W),) * 2)
    X[len(V) :, : len(V)] = E.T
    U = expm(X - X.T) @ np.vstack([V, W])
    return U[: len(R)], U[len(V) :], U[len(R) : len(V)], J


def snaps(s, x, U, h=0.00017, count=5, seed=187):
    rng = np.random.default_rng(seed)
    n = len(U)
    X = rng.uniform(-0.29, 0.29, (count - 1, n)) @ U
    X *= np.minimum(
        1.0,
        0.84 / np.maximum(0.01, np.max(np.where(X > 0, X / (1.0 - x), -X / x), axis=1)),
    )[:, None]
    z = np.full(n, 0.5)
    B = []
    for y in np.vstack([x, x + X]):
        f = Slice(s, U.T, y)
        K = curvature(f, z, h)[0]
        L = curvature(f, z, 2 * h)[0]
        B.append((4 * K - L) / 3)
    return np.array(B)


def infer(s, x, U, L):
    p = len(U)
    sig, _, _ = commute(L, p, 0.9)
    j = 1 + np.argmax(sig[2:] / np.maximum(sig[1:-1], 1.0e-13)) + 1
    groups = identify(L, k=j, p=0.9)
    if len(groups) < 4:
        raise UnreliableModel
    T = np.vstack([A.T for A in groups]) @ U
    a = 0.00215 * np.arange(-6.0, 7.0)
    Y = s.batch((x + a[:, None, None] * T).reshape(-1, s.n)).reshape(len(a), -1)
    z = np.stack([np.max(abs(np.diff(Y, n=i, axis=0)), axis=0) for i in [2, 3, 5, 8]])
    loc = np.cumsum([0] + [V.shape[1] for V in groups])
    I = []
    J = []
    K = []
    for i in range(len(groups)):
        ids = np.arange(loc[i], loc[i + 1])
        score = np.median(z[:, ids], axis=1)
        if len(ids) == 1 and score[2] > 1.0e-5:
            I.extend(ids)
        elif len(ids) > 1 and score[1] > 1.0e-5 and (s.n > 18 or score[2] < 1e-08):
            J.extend(ids)
        elif len(ids) == 1 and score[0] > 0.067:
            K.extend(ids)
    if len(J) < 2 or len(I) < 1 or len(K) > 1:
        raise UnreliableModel
    D = T[I + J + K] @ U.T
    _, _e, A = np.linalg.svd((D @ L).reshape(-1, p), full_matrices=False)
    if len(D) > p - 2:
        raise UnreliableModel
    P = A[len(D) :] @ U
    R = np.linalg.qr(T[J + K].T)[0].T
    return R, P, T[I], Y[:, I], a


def pencil(s, x, W, count=145, num=15, seed=688):
    n = len(W)
    rng = np.random.default_rng(seed)
    D = rng.normal(size=(count, n))
    A = D @ W
    D *= np.minimum(
        0.28 / np.max(abs(D), axis=1),
        0.97 * np.min(np.minimum(x, 1.0 - x) / np.maximum(abs(A), 1.0e-18), axis=1),
    )[:, None]
    t = np.cos((np.arange(num) + 0.5) * np.pi / num)
    Y = s.batch((x + t[None, :, None] * (D @ W)[:, None, :]).reshape(-1, s.n)).reshape(
        count, num
    )
    return D, t, Y


def axisfit(D, t, Y):
    n = D.shape[1]
    i, j = np.triu_indices(n)
    P = D[:, i] * D[:, j]
    np.eye(n)

    def mat(a):
        B = np.zeros((n, n))
        B[i, j] = a
        return 0.5 * (B + B.T)

    def fit(P, Y):
        return np.linalg.lstsq(P, Y, rcond=1.0e-11)[0]

    y = Y - Y.mean()
    T = np.polynomial.polynomial.polyvander(t, 4)
    L = np.linalg.qr(T, mode="complete")[0][:, 5:]
    H = np.stack([(y * t**k) @ L for k in range(3)])
    R = np.column_stack(
        [
            H[0].ravel(),
            (H[1][:, :, None] * D[:, None, :]).reshape(y.size - 5 * len(y), n),
            (H[2][:, :, None] * P[:, None, :]).reshape(y.size - 5 * len(y), -1),
        ]
    )
    c = fit(2.0 * R, ((y * y) @ L).ravel())
    M = mat(c[n + 1 :])
    b = -0.5 * np.linalg.solve(M, c[1 : n + 1])
    q = c[0] + (D @ c[1 : n + 1])[:, None] * t + (P @ c[1 + n :])[:, None] * t**2
    A = fit(T, ((y - q) ** 2).T)
    positive = np.maximum(A[4], 1.0e-35) ** 0.5
    Q = mat(fit(P, positive))
    h = fit(D, A[3] / (2 * positive))
    p = -0.5 * np.linalg.solve(Q, h)
    B = mat(fit(P, (D @ h) ** 2 + 2 * (p @ Q @ p) * positive - A[2]))
    a, U = np.linalg.eigh(B)
    v = U[:, -1] * np.sqrt(abs(a[-1]))
    u = np.linalg.solve(Q, v)
    u *= np.sign(u @ (p - b))
    return b, p - u, u, Q, c + np.r_[Y.mean(), np.zeros(len(c) - 1)]


def feasible(y, W, clip=0.205):
    p = y.copy()
    best = p
    for i in range(120):
        p = p + ((np.clip(p, clip, 1.0 - clip) - p) @ W.T) @ W
        if max(abs(p - 0.5)) < max(abs(best - 0.5)):
            best = p
        if max(abs(best - 0.5)) < 0.35:
            break
    return best


def choose_lines(D, t, Y):
    T = np.polynomial.polynomial.polyvander(t, 4)
    L = np.linalg.qr(T, mode="complete")[0][:, 5:]
    y = Y - Y.mean(axis=1, keepdims=True)
    b = (y * y) @ L
    H = np.stack([(y * t**k) @ L for k in range(3)], axis=-1)
    K = np.linalg.pinv(H) @ b[:, :, None]
    score = np.linalg.norm(b - (H @ K)[:, :, 0], axis=1) / np.maximum(
        np.ptp(Y, axis=1) ** 2, 1.0e-30
    )
    keep = score < max(1.0e-9, 12 * np.median(score))
    return D[keep], t, Y[keep]


def correct(s, y, k, Q, R, W, Z, b, u):
    p = y + b @ W
    s.test(p)
    x = p - (diffmat(s, p, Q, 0.00062) / k) @ Q
    s.test(x)
    contract(s, u @ W, initial=1.8e-4)
    J = curvature(Slice(s, R.T, y), np.full(len(R), 0.5), 0.000032)[0]
    _, D = diffmat(s, y, Z, 0.000016, True)
    for h in [0.00024, 0.00045, 0.00014]:
        p = s.x.copy()
        V = np.vstack([R, Z, Q])
        g = (4 * diffmat(s, p, V, h) - diffmat(s, p, V, 2 * h)) / 3
        step = (
            np.linalg.solve(J, g[: len(R)]) @ R
            + (g[len(R) : -len(Q)] / D) @ Z
            + (g[-len(Q) :] / k) @ Q
        )
        q = Search(s.test, s.n, (np.zeros(s.n), np.ones(s.n)), s.remaining, 123)
        q.test(p - step)
        contract(q, u @ W, initial=1.0e-6)
    return s.x


def fitting(s, x, k, Q, U):
    ortho = np.ptp(k) < 0.0001 * max(abs(k)) and len(Q) > 1
    if ortho:
        R0, Z, Y, t = orthogonal(s, x, U)
        R, W = isol(s, x, R0)
    else:
        if len(U) > 43 or len(U) < 5 or s.remaining < 11 * len(U) ** 2 + 68 * s.n:
            return
        L = snaps(s, x, U)
        R, W, Z, Y, t = infer(s, x, U, L)
        Z, Y, t = common(s, x, Z, Y, t)
    if len(W) < 2 or len(W) > 26 or len(R) < 2 or len(Z) < 1:
        return
    r, _, _ = shiftwave(Y, t)
    b = valley(s, R, x)
    y = x + r @ Z + b @ R
    if not ortho or max(abs(y - 0.5)) > 0.45:
        y = feasible(y, W)
    if max(abs(y - 0.5)) > 0.485:
        return
    y = tune(s, y, k, Q, R, Z, 3)
    if ortho:
        R, W, Z, _ = align_local(s, y, R, W, Z, 0.00031)
        z = tune(s, y, k, Q, R, Z, 3)
        X, Y = observations(s, z, W, 1200)
        c, u, _, loss = spherefit(X, Y, 8)
        if loss > 1.0e-5:
            return
        s.test(z + c @ W)
        contract(s, u @ W, initial=1.0e-4)
        if s.remaining > 70:
            # Balance the two flanks again after the broad radius has
            # contracted. A shallow descent may leave a small offset.
            s.attempt(65, contract, u @ W, initial=1.0e-10)
    else:
        if len(W) > 12:
            return
        D, t, Y = pencil(s, y, W)
        alt, b, u, _, _ = axisfit(*choose_lines(D, t, Y))
        if np.linalg.norm(alt - b) > 0.002 and s.remaining > 4800:
            rng = np.random.default_rng(1809)
            for _ in range(3):
                v = rng.normal(size=len(W)) @ W
                v *= min(0.24, 0.78 / max(np.where(v > 0, v / (1 - y), -v / y)))
                B, t, Y = pencil(s, y + v, W, count=78)
                a, c, w, _, _ = axisfit(*choose_lines(B, t, Y))
                if np.linalg.norm(c - a) < np.linalg.norm(alt - b):
                    alt, b, u, y = a, c, w, y + v
                if np.linalg.norm(alt - b) < 0.001:
                    break
        if max(abs(y - 0.5 + b @ W)) > 0.5:
            return
        correct(s, y, k, Q, R, W, Z, b, u)
    return True
