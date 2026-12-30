"""Re-estimate a coupled dominant chain in a low-rank frame.

Leading powers determine relative scales. Linked chords identify offsets
and a common shift. Iterate this regression with projected slope matches
in the leading and complementary spaces. Subtract the finite chord bias
predicted by the same fit before solving again.
"""

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment
from .._search import UnreliableModel
from . import _rippling as rp
from ._oblique import feasible


def partial(s, d=80, r=24, h=5.0e-6, seed=798):
    rng = np.random.default_rng(seed)
    X = rng.choice([-0.472, 0.472], (r, s.n))
    Y = s.batch(0.5 + X)
    D = (
        s.batch((0.5 + X[:, None, :] + h * s.eye[:d]).reshape(-1, s.n)).reshape(r, -1)
        - Y[:, None]
    ) / h
    Z, b, V = la.svd(D, full_matrices=False)
    m = int(np.argmax(b[:-1] / b[1:])) + 1
    return V[:m] @ s.eye[:d], D @ s.eye[:d]


def sample(s, P, T, h=1.9e-5, g=0.014, small=7):
    U = rp.angles(T @ P, top=0.432)
    X = np.vstack([U, -U])
    n = len(P)
    Y = s.batch(0.5 + X)
    J = (
        s.batch((0.5 + X[:, None] + h * P).reshape(-1, s.n)).reshape(len(X), -1)
        - Y[:, None]
    ) / h
    A, B = np.split(J / la.norm(J, axis=1)[:, None], 2)
    B = -B
    L = (B - A) @ la.pinv(0.5 * (A + B))
    np.fill_diagonal(L, 0)
    i, j = linear_sum_assignment(-abs(L))
    sg = np.zeros(n)
    sg[j] = np.sign(L[i, j])
    V = 0.5 * (A + B) * sg[:, None]
    V /= la.norm(V, axis=1)[:, None]
    U = sg[:, None] * U
    Y = Y.reshape(2, n)
    cut = np.argsort(-np.minimum(Y.max(0), Y.max(0)[j]))[:small]
    L0 = np.vstack([U, 0.83 * U[cut] + 0.169 * U[j[cut]]])
    grid = np.cos(np.arange(9) * np.pi / 8)
    grid[4] = 0
    Z = grid[None, :, None] * L0[:, None]
    mask = np.ones((len(Z), 9), bool)
    mask[:n, 0] = False
    mask[:n, 8] = False
    mask[:, 4] = False
    vals = np.zeros_like(mask, float)
    vals[:n, 0] = np.where(sg > 0, Y[0], Y[1])
    vals[:n, 8] = np.where(sg > 0, Y[1], Y[0])
    vals[:, 4] = s.test(np.full(s.n, 0.5))
    vals[mask] = s.batch(0.5 + Z[mask])
    w = la.inv(np.polynomial.polynomial.polyvander(grid, 8))
    top, lower, middle = (vals @ w[k] for k in [8, 7, 6])
    if np.any(top <= 0):
        raise UnreliableModel
    c8 = top[:n]
    nu = np.einsum("ij,ij->i", U, V @ P)
    M = (c8**0.125 / nu)[:, None] * (V @ P)
    N = la.null_space(P).T
    R = rp.angles(V @ P, top=0.45) * np.where(lower[:n] >= 0, 1.0, -1.0)[:, None]
    r = s.batch(0.5 + R)
    d = (
        s.batch((0.5 + R[:, None] + g * N).reshape(-1, s.n)).reshape(n, -1) - r[:, None]
    ) / g
    return M, j, P, N, X, J, h, R, d, g, L0, top, lower, middle


def fitc(M, j, X, top, lower, mid, mode=0):
    q = X @ M.T
    w = np.maximum(1.0e-6, top) ** (-0.875)
    G = q**8
    b = la.lstsq(G * w[:, None], top * w)[0]
    if min(b) <= 0:
        raise UnreliableModel
    M = b[:, None] ** 0.125 * M
    v = X @ M.T
    V = np.column_stack([8 * v**7, -4 * ((v**6) * v[:, j]).sum(1)])
    r = la.lstsq(V * w[:, None], lower * w)[0]
    c = r[-1]
    t = r[:-1]
    A = v * v
    B = 2 * v * t - c * v[:, j]
    C = t * t - c * t[j]
    err = mid - (6 * A**2 * B**2 + 4 * A**3 * C).sum(1)
    beta = np.median(err / (2 * (A**3).sum(1))) if mode else 0.0
    return M, c, t, beta


def proj(S, h, Y, j, c, t, beta, M, D, bias=True, weighted=0.5):
    L = S @ M.T + t
    z = L**2 - c * L[:, j]
    R = z * z + beta * (L - c) ** 2
    g = 8 * R * z * L + 4 * beta * R * (L - c)
    g[:, j] -= 4 * c * R * z
    w = la.norm(g, axis=1) ** (-weighted)
    if bias:
        B = D @ M.T
        a = L[:, None] + h * B
        b = (a * a - c * a[:, :, j]) ** 2 + beta * (a - c) ** 2
        change = (b**2 - R[:, None] ** 2).sum(2) / h
        F = Y - change + g @ B.T
    else:
        F = Y
    return la.lstsq(g * w[:, None], F * w[:, None])[0]


def adjust(data, steps=5, mode=1, bias=True, weighted=0.5):
    M, j, P, N, X, J, h, R, d, g, L0, top, lower, middle = data
    for it in range(steps):
        M, c, t, b = fitc(M, j, L0, top, lower, middle, mode)
        p = proj(X, h, J, j, c, t, b, M, P, bias, weighted)
        r = proj(R, g, d, j, c, t, b, M, N, bias, weighted)
        M = p @ P + r @ N
    M, c, t, b = fitc(M, j, L0, top, lower, middle, mode)
    return M, c, t, b


def chain(s):
    from ._alternating import cuts

    P, D = partial(s, d=int(np.ceil(s.n * 0.9)), r=22)
    if len(P) < 5 or len(P) >= 22:
        raise UnreliableModel
    T = cuts(s, P, D)
    V = sample(s, P, T, small=6)
    M, c, t, b = adjust(V, 10, 1, True, 0.95)
    if c <= 0 or b < 0 or not np.isfinite(M).all():
        raise UnreliableModel
    z = 0.5 + la.lstsq(M, c - t)[0]
    U = la.null_space(M).T
    if len(U) + len(M) != s.n:
        raise UnreliableModel
    return feasible(z, U, 0.203), U
