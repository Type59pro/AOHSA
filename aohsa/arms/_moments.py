"""Find radial centers from directional derivatives of a measured cusp.

On either side of the origin, divide the height over the central trial by
the radius. If the reference branch is flat, the quotients extend locally
as A(t)/(1 +- t B(t)). Adding and subtracting their Taylor series eliminates
the common unknown numerator. The Hessian of B is a scalar shift plus a
small sum of rank-one terms. Whiten that sum and diagonalize a contraction
of the third derivative to recover separate center directions.
"""

from functools import lru_cache
import numpy as np
from scipy.linalg import null_space
from .._search import UnreliableModel
from ._lift import bfgs, cone2


@lru_cache(maxsize=None)
def weights(n, h, mode):
    if mode == 0:
        t = (np.cos((np.arange(n) + 0.5) * np.pi / n) + 1) * 0.5
    elif mode == 1:
        t = (np.arange(n) + 1) / n
    else:
        t = np.linspace(1.0 / n, 1.0, n) ** 1.65
    T = np.zeros((6, n), dtype=np.longdouble)
    z = t.astype(np.longdouble)
    for i in range(n):
        q = np.zeros(6, dtype=np.longdouble)
        q[0] = 1
        for j in range(n):
            if j != i:
                q[1:] -= q[:-1] / z[j]
                q /= 1.0 - z[i] / z[j]
        T[:, i] = q
    T /= h ** np.arange(6, dtype=np.longdouble)[:, None]
    return h * t, T


def moments(s, D, origin, h=0.079, num=11, mode=0, scale=None):
    scale = 0.21 * np.sqrt(s.n) if scale is None else scale
    t, H = weights(num, h, mode)
    T = np.r_[t, -t]
    X = 0.5 + scale * D[:, None, :] * T[None, :, None]
    y = (s.batch(X.reshape(-1, s.n)).reshape(len(D), 2, num) - origin) / t
    Y = (y - y[:, :, 0, None]) @ H.T
    Y[:, :, 0] += y[:, :, 0]
    plus = Y[:, 0, :]
    minus = Y[:, 1, :] * (-1.0) ** np.arange(Y.shape[-1])
    F = minus + plus
    G = minus[:, 1:] - plus[:, 1:]
    B = np.empty_like(G)
    for j in range(G.shape[1]):
        B[:, j] = (
            G[:, j] - (F[:, 1 : 1 + j] * B[:, j - 1 :: -1][:, :j]).sum(axis=1)
        ) / F[:, 0]
    return B


def active(s, origin, m=6, k=4, num=12, h=0.18, seed=716):
    rng = np.random.default_rng(seed)
    D = np.linalg.qr(rng.normal(size=(s.n, m)))[0].T
    U = (D[:, None, :] + s.eye[None, :, :]).reshape(-1, s.n)
    norms = np.linalg.norm(U, axis=1)
    U /= norms[:, None]
    L = np.vstack([s.eye, D, U])
    a = moments(s, L, origin, h, num)[:, 2].astype(float)
    x = a[: s.n]
    t = a[s.n : s.n + m]
    HV = (a[m + s.n :] * norms**2).reshape(m, s.n) - x[None, :] - t[:, None]
    M = HV @ D.T
    M = (M + M.T) / 2
    b = np.linalg.eigvalsh(M)
    b0 = np.median(b[: m - k])
    H = HV - b0 * D
    _, sv, V = np.linalg.svd(H, full_matrices=False)
    if sv[k - 1] < 10.0 * sv[k]:
        raise UnreliableModel
    return V[:k], b0, sv


def third(s, origin, V, count=122, num=18, h=0.235, seed=881):
    rng = np.random.default_rng(seed)
    k = len(V)
    A = rng.normal(size=(count, k))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    r = np.ones(count)
    r[count // 2 :] = rng.uniform(0.17, 0.8, count - count // 2)
    W = null_space(V).T
    B = rng.normal(size=(count, len(W)))
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    A *= r[:, None]
    D = A @ V + (B * np.sqrt(1.0 - r * r)[:, None]) @ W
    # Keep the same interval for gradient and second and third moments.
    cap = 0.48 / np.max(abs(D)) / (0.21 * np.sqrt(s.n))
    y = moments(s, D, origin, min(h, cap), num).astype(float)
    g = np.linalg.lstsq(A, y[:, 1], rcond=None)[0]
    K = (A[:, :, None] * A[:, None, :]).reshape(count, -1)
    X = np.column_stack([K, np.ones(count)])
    z = np.linalg.lstsq(X, 2 * y[:, 2], rcond=1.0e-10)[0]
    H = z[:-1].reshape(k, k)
    T = (K[:, :, None] * A[:, None, :]).reshape(count, -1)
    L = np.column_stack([T, A])
    u = np.linalg.lstsq(L, 6 * y[:, 3], rcond=1.0e-10)[0]
    C = u[:-k].reshape(k, k, k)
    return g, H, C, z[-1], u[-k:] / 3


def spears(g, H, C):
    from scipy.optimize import brentq

    a, b = np.linalg.eigh(H)
    if np.min(a) <= 0.0:
        raise UnreliableModel
    W = b / np.sqrt(a)
    T = W.T @ C @ W
    M = sum(z @ z for z in T)
    U = np.linalg.eigh(M)[1]
    Y = U.T @ (b * np.sqrt(a)).T
    co = U.T @ (W.T @ g)
    Y *= np.sign(co)[:, None]
    co = abs(co)
    B = np.sum(Y**2, axis=1)
    A = co * np.sqrt(B)
    q = B**2 / A**3

    def ratio(w):
        t = 2 * w + 1
        return (t * t + 2) ** 2 / t**3 * np.exp(w)

    roots = []
    for val in q:
        if val <= ratio(0.45):
            roots.append(0.45)
        else:
            roots.append(brentq(lambda x: ratio(x) - val, 0.45, 40.0))
    x = np.array(roots)
    scale = np.sqrt((2 * x + 1) * np.exp(-x) / A)
    return Y / np.sqrt(B[:, None]) * scale[:, None], x, scale, A, B


def tensor(s, p=6, n=12, subset=122):
    origin = s.test(np.full(s.n, 0.5))
    V, b, sv = active(s, origin, m=p, num=n, h=min(0.18, 0.45 / (0.21 * np.sqrt(s.n))))
    g, H, C, iso, co = third(s, origin, V, count=subset, h=0.31, num=16)
    Y, x, scale, A, B = spears(g, H, C)
    P = 0.5 + 0.21 * np.sqrt(s.n) * Y @ V
    s.batch(P)
    t = P[x.argmax()]
    q = s.section(np.arange(s.n), t, s.remaining)
    q.test(t)
    q.attempt(23 * s.n, bfgs, economical=True, working_set=True)
    q.attempt(48 * s.n, cone2, 11)
    return s.best < origin
