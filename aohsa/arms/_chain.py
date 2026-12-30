"""Model a dominant chain of coupled quartic valleys.

A sum of squared quartic responses has a degree-eight leading form with
one power per latent row. The next degree also identifies neighboring
directions. Lower-order terms and bounded oscillations need not be fitted.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .._local import bfgs, polish
from .._search import UnreliableModel


def probe(q, factor=4):
    r = np.cos(np.pi / 16 * np.arange(17))
    v = np.random.default_rng(911).choice([-1.0, 1.0], q.n)
    y = q.batch(0.5 + 0.48 * r[:, None] * v)
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        return
    C = np.polynomial.chebyshev.chebfit(r, y, 16)
    noise = max(np.max(abs(C[9:])), 1.0e-15 * np.ptp(y))
    return C[8] > max(factor * noise, 1.0e-6 * np.ptp(y))


def gradient(s, v, t, h=3.0e-4):
    X = 0.5 + v * t[:, None]
    Y = s.batch(X)
    U = X[:, None, :] + h * s.eye
    G = (s.batch(U.reshape(-1, s.n)).reshape(len(t), -1) - Y[:, None]) / h
    if not np.isfinite(G).all():
        raise UnreliableModel
    return G


def initial(s, rounds=3, seed=5586):
    """Use deflated gradient differences to choose informative probe rays."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(s.n):
        B = np.array(rows).reshape(-1, s.n)
        v = rng.normal(size=s.n)
        v -= B.T @ (B @ v)
        v /= np.linalg.norm(v)
        if i < s.n - 1:
            for j in range(rounds):
                before = v
                radius = 0.475 / np.max(abs(v))
                g = gradient(s, v, radius * np.array([-1.0, 1.0]))
                v = g[1] - g[0]
                v -= B.T @ (B @ v)
                v /= np.linalg.norm(v)
                if abs(before @ v) > 0.9992 and rounds <= 4 and s.n <= 24:
                    break
        rows.append(v)
    return np.array(rows)


def complement(s, rounds, seed=5586, tol=0.997, h=0.001):
    """Measure only the part of a large directional gradient still needed.

    Compare both ends of a ray. Use the stronger endpoint, project its
    finite differences on the unexplored subspace and deflate the frame.
    """
    rng = np.random.default_rng(seed)
    n = s.n
    rows = []
    for i in range(n):
        B = np.array(rows).reshape(-1, n)
        U = np.linalg.qr(B.T, mode="complete")[0][:, i:].T if i else s.eye
        if i == n - 1:
            rows.append(U[0])
            break
        v = rng.normal(size=n)
        v -= B.T @ (B @ v)
        v /= np.linalg.norm(v)
        for _ in range(rounds):
            before = v
            X = 0.5 + np.outer([-0.474, 0.474], v / np.max(abs(v)))
            y = s.batch(X)
            j = y.argmax()
            v = (s.batch(X[j] + h * U) - y[j]) @ U
            v /= np.linalg.norm(v)
            if abs(before @ v) > tol:
                break
        rows.append(v)
    return np.array(rows)


def leading(s, V, h=0.0003):
    t = np.cos(np.arange(8) * np.pi / 7)
    B = np.linalg.inv(np.polynomial.polynomial.polyvander(t, 7))
    L = []
    R = []
    for v in V:
        r = 0.49 / np.max(abs(v))
        G = gradient(s, v, r * t, h)
        C = B @ G
        L.append(C[7] / r**7)
        R.append(C[6] / r**6)

    L = np.array(L)
    R = np.array(R)
    return L, R


def design(V, L):
    # Pivot on the largest remaining eighth power, then deflate.
    M = L @ V.T / 8
    if not np.max(np.diag(M)) > 0:
        raise UnreliableModel
    base = max(np.diag(M)) ** 0.125
    Y = M / base**8
    B = []
    for _ in range(len(V)):
        k = np.argmax(Y.diagonal())
        if Y[k, k] < 1e-10:
            break
        u = Y[k] / Y[k, k] ** 0.875
        Y -= np.outer(u**7, u)
        B.append(u)
    B = np.array(B)

    return B @ V * base


def factors(V, L, Y, h):
    n = len(V)
    eye = np.eye(n)
    W = design(V, L)
    if len(W) < n or np.linalg.cond(W) > 15:
        raise UnreliableModel
    b = np.median(np.linalg.norm(W, axis=1))
    W /= b
    # Refine the power factorization on measured directional gradients.
    # With rows W and A=V W^T the seventh-degree response is 8 A^7 W.
    G = L / (8 * b**8)
    for k in range(8):
        A = V @ W.T
        F = (A**7) @ W - G
        if np.linalg.norm(F) < 1.0e-9:
            break
        J = np.einsum("pa,ib->piab", A**7, eye) + 7 * np.einsum(
            "pa,pb,ai->piab", A**6, V, W
        )
        corr = np.linalg.solve(J.reshape(n * n, -1), F.ravel()).reshape(n, n)
        W -= corr
        if np.linalg.norm(corr) > 2:
            raise UnreliableModel
    W *= b
    A = V @ W.T
    # Remove the one-sided gradient bias in degree six, then solve
    # a linear system for translation and directional interactions.
    Y = (Y - 28 * h * ((A**6) @ (W * W))) @ np.linalg.inv(W)
    M = np.einsum("pa,ib->piab", A**6, eye) + 6 * np.einsum(
        "pi,ia,pb->piab", A**5, eye, A
    )
    B = np.linalg.solve(M.reshape(n * n, n * n), Y.ravel()).reshape(n, n)
    t = np.diag(B) / 8
    np.fill_diagonal(B, 0.0)
    return W, t, B


def invert(V, L, Y, h=0.0003):
    W, t, B = factors(V, L, Y, h)
    n = len(V)
    idx = np.arange(n)
    if not np.isfinite(B).all():
        raise UnreliableModel
    _, j = linear_sum_assignment(-abs(B))
    u = np.zeros(n)
    u[j] = -B[idx, j] / 4
    k = np.median(abs(u))
    sign = np.where(u >= 0, 1.0, -1.0)
    v = W * sign[:, None]
    t = t * sign
    return v, t, k, j


def fill(s, rounds=5):
    n = s.n
    if n > 32:
        return
    if n >= 23:
        for seed in (2794, 5586, 147):
            if s.remaining <= 8 * n * n:
                break
            if s.attempt(7 * n * n, sparse, seed):
                s.attempt(38 * n, bfgs, economical=True, working_set=True)
                s.attempt(16 * n, polish, high=2.0e-6, low=1.0e-10, cycles=2)
                return True
    for i in range(3):
        if n >= 8 and i == 0:
            if s.remaining < 10 * n * (n + 1) + 12 * n:
                break
            V = complement(s, 5 if n >= 25 else 3, tol=0.997)
        else:
            k = rounds + max(0, i - int(n >= 8))
            if s.remaining < (2 * k + 8) * n * (n + 1) + 12 * n:
                break
            V = initial(s, k, 5586 + 388 * (k - rounds))
        L, R = leading(s, V, 0.0095)
        if n >= 18:
            separate(s, V, L, R, 0.0095)
            orient(s, V, L, R, 0.0095)
        try:
            W, t, k, j = invert(V, L, R, 0.0095)
        except (UnreliableModel, np.linalg.LinAlgError, FloatingPointError):
            continue
        A = V @ W.T
        Y = (R - 28 * 0.0095 * ((A**6) @ (W * W))) @ np.linalg.inv(W)
        ref = 8 * np.diag(t) - 4 * k * s.eye[j]
        err = np.linalg.norm(
            Y - ((A**6) @ ref + 6 * A**5 * (A @ ref.T))
        ) / np.linalg.norm(Y)
        loc = 0.5 + np.linalg.solve(W, k - t)
        if err > 0.003 or max(abs(loc - 0.5)) > 0.5:
            continue
        s.test(loc)
        s.attempt(38 * n, bfgs, economical=True, working_set=True)
        if not getattr(s, "brief_chain", False):
            s.attempt(16 * n, polish, high=2.0e-6, low=1.0e-10, cycles=2)
        return True


def groups(s):
    """Detect separated leading powers even if lower powers are coupled."""
    n = s.n
    R = np.maximum(s.batch(0.5 + 0.48 * s.eye), s.batch(0.5 - 0.48 * s.eye))
    t = 0.48 * np.cos(np.arange(8) * np.pi / 7)
    weight = np.linalg.inv(np.polynomial.polynomial.polyvander(t, 7))[-1]
    live = np.ones(n, dtype=bool)
    while live.any():
        ids = np.flatnonzero(live)
        j = ids[R[ids].argmax()]
        # The coefficient of the highest power is independent of
        # transverse step size. Large steps reduce bounded residuals.
        h = np.where(ids == j, 0.0195, 0.24)
        X = 0.5 + t[:, None] * s.eye[j]
        Y = s.batch(X)
        Z = X[:, None, :] + h[:, None] * s.eye[ids]
        G = (s.batch(Z.reshape(-1, n)).reshape(8, -1) - Y[:, None]) / h
        L = abs(weight @ G)
        ix = ids[(L > 0.002 * np.max(L)) | (ids == j)]
        if len(ix) > min(n * 0.65, 15):
            raise UnreliableModel
        live[ix] = False
        yield ix


def regional(s, ids, P, seed=2794, rounds=4, h=0.019):
    """Fit one group's directions and measure outgoing couplings by projection."""
    n = len(ids)
    q = s.section(ids, np.full(s.n, 0.5), s.remaining)
    V = complement(q, rounds, seed, tol=0.997)
    t = np.cos(np.arange(8) * np.pi / 7)
    basis = np.linalg.inv(np.polynomial.polynomial.polyvander(t, 7))
    D = np.zeros((n, s.n))
    D[:, ids] = V
    U = P.copy()
    U[:, ids] = 0.0
    r = 0.477 / np.max(abs(V), axis=1)
    X = 0.5 + (D * r[:, None])[:, None, :] * t[None, :, None]
    y = s.batch(X.reshape(-1, s.n)).reshape(n, 8)
    a = X[:, :, None, :] + h * s.eye[ids]
    G = (s.batch(a.reshape(-1, s.n)).reshape(n, 8, n) - y[:, :, None]) / h
    # Outside gradients have no seventh-order term.
    eta = 0.21
    b = X[:, :, None, :] + eta * U
    O = (s.batch(b.reshape(-1, s.n)).reshape(n, 8, len(P)) - y[:, :, None]) / eta
    L = (basis[7] @ G) / r[:, None] ** 7
    R = (basis[6] @ G) / r[:, None] ** 6
    Y = (basis[6] @ O) / r[:, None] ** 6
    W, t, B = factors(V, L, R, h)
    A = V @ W.T
    E = np.linalg.solve(A**6, Y)
    return W, t, B, E


def match(W, t, B, E, P, ix):
    """Match each row to one neighbor and check the residual in probe space."""
    n = len(W)
    R = W @ P.T
    same = ix[:, None] == ix
    coef = np.where(same, B, E @ R.T / np.sum(R * R, 1))
    norms = (B * B).sum(1) + (E * E).sum(1)
    w = np.where(same, 1.0, np.sum(R * R, 1))
    cost = np.maximum(0.0, norms[:, None] - w * coef * coef)
    if not np.isfinite(cost).all():
        raise UnreliableModel
    np.fill_diagonal(cost, np.inf)
    rows, j = linear_sum_assignment(cost)
    k = np.median(abs(coef[rows, j])) / 4
    refined = cost + w * (abs(coef) - 4 * k) ** 2
    if not np.isfinite(refined[~np.eye(n, dtype=bool)]).all():
        raise UnreliableModel
    _, j = linear_sum_assignment(refined)
    loss = np.sqrt(np.sum(refined[rows, j]) / np.sum(norms))
    c = coef[rows, j]
    k = np.median(abs(c)) / 4
    signs = np.zeros(n)
    signs[j] = -np.sign(c)
    return 0.5 + np.linalg.solve(W, signs * k - t), loss


def sparse(s, seed):
    n = s.n
    W = np.zeros((n, n))
    B = W.copy()
    t = np.zeros(n)
    idx = np.zeros(n, int)
    P = np.random.default_rng(1471).uniform(-1.0, 1.0, (4, n))
    E = np.zeros((n, len(P)))
    for k, ids in enumerate(groups(s)):
        C, g, F, R = regional(s, ids, P, seed)
        ix = np.ix_(ids, ids)
        W[ix] = C
        t[ids] = g
        B[ix] = F
        E[ids] = R
        idx[ids] = k
    if not np.isfinite(B).all() or not np.isfinite(E).all():
        return
    x, loss = match(W, t, B, E, P, idx)
    if loss < 0.0025 and np.max(abs(x - 0.5)) <= 0.5:
        s.test(x)
        return True


def banded(s):
    """Use sparse triple interactions to select independent leading powers."""
    from ._edges import partition
    from .._search import UnreliableModel

    n = s.n
    G = partition(s, threshold=6.0e-13, lo=0.043, hi=0.167)
    if len(G) < 2 or max(map(len, G)) > 22 or min(map(len, G)) < 2:
        raise UnreliableModel
    W = np.zeros((n, n))
    B = W.copy()
    t = np.zeros(n)
    idx = np.zeros(n, int)
    P = np.random.default_rng(1471).uniform(-1.0, 1.0, (5, n))
    E = np.zeros((n, len(P)))
    order = list(range(len(G)))
    for seed in [2794, 5586, 147, 896, 974]:
        if not order:
            break
        for k in order:
            ids = G[k]
            C, g, F, R = regional(s, ids, P, seed=seed, h=0.022, rounds=4)
            ix = np.ix_(ids, ids)
            W[ix] = C
            t[ids] = g
            B[ix] = F
            E[ids] = R
            idx[ids] = k
        R = W @ P.T
        same = idx[:, None] == idx
        coef = np.where(same, B, E @ R.T / np.sum(R * R, 1))
        norms = (B * B).sum(1) + (E * E).sum(1)
        w = np.where(same, 1.0, np.sum(R * R, 1))
        cost = np.maximum(0.0, norms[:, None] - w * coef * coef)
        np.fill_diagonal(cost, np.inf)
        rows, j = linear_sum_assignment(cost)
        amp = np.median(abs(coef[rows, j]))
        residual = (
            np.linalg.norm(np.where(abs(B) < 0.6 * amp, B, np.abs(B) - amp), axis=1)
            / amp
        )
        order = [k for k in range(len(G)) if max(residual[G[k]]) > 0.027]
    x, loss = match(W, t, B, E, P, idx)
    if loss > 0.008 or max(abs(x - 0.5)) > 0.50:
        return
    s.test(x)
    # Recover a low-curvature quartic valley by a coordinate change using
    # the measured relative scales and the signs of the couplings.
    c = coef[rows, j]
    signs = np.zeros(n)
    signs[j] = -np.sign(c)
    D = W * signs[:, None]
    V = 2 * D - D[j]
    U = np.linalg.inv(V).T
    U = U / np.linalg.norm(U, axis=1)[:, None]
    for ratio in [0.00024, 0.000059, 0.000014, 0.000003, 0.0000007]:
        y = s.best
        x = s.x
        a, b = s.batch(x + ratio * np.vstack([U, -U])).reshape(2, -1) - y
        curvature = a + b
        ids = curvature > max(np.max(abs(curvature)) * 1.0e-6, 1.0e-20)
        if ids.any():
            u = 0.5 * (b[ids] - a[ids]) / curvature[ids]
            s.test(x + ratio * np.clip(u, -2.0, 2.0) @ U[ids])
    s.attempt(
        35 * n, bfgs, economical=True, working_set=True, delta=2.0e-9, diagonal=1.0e-6
    )
    s.attempt(20 * n, polish, high=2.0e-6, low=1.0e-10, cycles=2)
    return True


def separate(s, V, L, Y, h):
    # Nearly equal mixtures of two directions are poor pivots for an
    # eighth power. Rotate only the ambiguous pairs and sample the new rays.
    M = L @ V.T
    strength = M.diagonal()
    base = np.median(strength)
    if base <= 0 or np.mean(abs(strength - base) < 0.06 * base) < 0.62:
        return
    weak = list(np.flatnonzero(strength < 0.40 * base))
    ids = []
    while len(weak) > 1:
        i = weak.pop(0)
        j = weak[np.argmax(abs(M[i, weak]))]
        weak.remove(j)
        if abs(strength[i] - strength[j]) > 0.06 * base:
            continue
        V[[i, j]] = np.array([[1.0, -1.0], [1.0, 1.0]]) @ V[[i, j]] / np.sqrt(2.0)
        ids.extend([i, j])
    if ids:
        L[ids], Y[ids] = leading(s, V[ids], h)


def orient(s, V, L, Y, h):
    """Compare the high-order response of complementary rays on a circle."""
    n = len(V)
    M = L @ V.T
    a = M.diagonal()
    if min(a) >= 0.22 * np.median(a):
        return
    used = set()
    t = np.cos(np.arange(9) * np.pi / 8)
    weights = np.array([0.5, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.5])
    for i in np.argsort(a):
        if i in used or a[i] > 0.22 * np.median(a):
            continue
        Z = abs(M[i]) / max(a[i], 1.0e-30) + abs(M[:, i]) / np.maximum(a, 1.0e-30)
        Z[i] = -1.0
        if used:
            Z[list(used)] = -1.0
        j = int(Z.argmax())
        if i == j or Z[j] < 0 or s.remaining < 20 * n + 160:
            break
        used.update([i, j])
        angles = np.arange(10) * np.pi / 10
        W = np.column_stack([np.cos(angles), np.sin(angles)]) @ V[[i, j]]
        r = 0.48 / np.max(abs(W), axis=1)
        y = s.batch(
            (0.5 + t[None, :, None] * (r[:, None] * W)[:, None, :]).reshape(-1, n)
        ).reshape(len(W), -1)
        z = (y @ weights) / r**8
        b = z[:5] + z[5:]
        if np.min(b) <= 0 or max(b) < 1.18 * b[0]:
            continue
        phi = angles[np.argmax(b)]
        c = np.cos(phi)
        d = np.sin(phi)
        V[[i, j]] = np.array([[c, d], [-d, c]]) @ V[[i, j]]
        L[[i, j]], Y[[i, j]] = leading(s, V[[i, j]], h)
