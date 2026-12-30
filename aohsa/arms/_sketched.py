"""Estimate dominant orthogonal subspaces with a shared gradient sketch.

The spectrum of a matrix of gradient differences exposes a stiff subspace
and a high degree chain. Projecting out a quadratic model separates them.
Use two linked rays to resolve each orientation, then correct directions
against the rest of the space. A small-step frame separates the remaining
periodic texture, oscillating coordinates, and radial pairs.
"""

import numpy as np
import scipy.linalg as la
from scipy.optimize import linear_sum_assignment, least_squares
from .._local import curvature, segment
from .._search import UnreliableModel
from .._structure import joint
from ._oblique import feasible
from ._congruence import Slice
from . import (
    _tangent_frame as tf,
    _tangents as tg,
    _rippling as rp,
    _ridges as ri,
    _symmetry as sy,
)


def landscape(s, r=54, h=0.000003, seed=798, scale=0.472):
    rng = np.random.default_rng(seed)
    X = rng.choice([-scale, scale], (r, s.n))
    Y = s.batch(0.5 + X)
    W = (
        s.batch((0.5 + X[:, None, :] + h * s.eye).reshape(-1, s.n)).reshape(r, -1)
        - Y[:, None]
    ) / h
    return X, W


def space(s, X, D):
    d = s.n
    y = s.test(np.full(d, 0.5))
    h = 0.0003
    p, m = s.batch(0.5 + h * np.vstack([s.eye, -s.eye])).reshape(2, -1)
    g = (p - m) / (2 * h)
    v = rp.unit(g)
    a, b = s.batch(0.5 + 0.026 * np.array([1.0, -1.0])[:, None] * v) - y
    alpha = (a + b) / 0.026**2
    A = D - D.mean(0)
    U, L, V = la.svd(A, full_matrices=False)
    return g, alpha, X - X.mean(0), A, L, V


def classify(X, A, L, V, n, alpha):
    Q = V[:n].T
    r, u, F = la.svd((A / alpha - X) @ Q, full_matrices=False)
    return u, F @ Q.T


def dirs(s, P, seed=361, rep=4, h=0.00014, sc=0.472):
    rng = np.random.default_rng(seed)
    m = len(P)
    T = []
    for j in range(m):
        R = np.linalg.qr(np.array(T).reshape(-1, m).T)[0].T
        v = rng.normal(size=m)
        for i in range(rep):
            w = rp.unit(v - (R @ v) @ R) @ P
            if i and i == rep - 1:
                w = np.clip(w * 2.2 * np.sqrt(s.n), -1.0, 1.0)
                w -= (R @ P @ w) @ (R @ P)
                w = np.clip(w, -1.0, 1.0) * sc
            else:
                w = w * sc / max(abs(w))
            Y = s.batch(0.5 + np.array([1.0, -1.0])[:, None] * w)
            x = 0.5 + (w if Y[0] > Y[1] else -w)
            v = s.batch(x + h * P) - max(Y)
        T.append(rp.unit(v))
    T = np.array(T)
    # Strongly correlated rows can represent a mixture of two modes.
    # Refit both members in their common complement.
    for _ in range(3):
        C = abs(T @ T.T - np.eye(m))
        if np.max(C) < 0.18:
            break
        i, j = np.unravel_index(C.argmax(), C.shape)
        R = np.linalg.qr(np.delete(T, [i, j], axis=0).T)[0].T
        for n in [i, j]:
            v = T[n]
            for l in range(4):
                w = rp.unit(v - (R @ v) @ R) @ P
                w = w * sc / max(abs(w))
                Y = s.batch(0.5 + np.array([1.0, -1.0])[:, None] * w)
                x = 0.5 + (w if Y[0] > Y[1] else -w)
                v = s.batch(x + h * P) - max(Y)
            T[n] = rp.unit(v)
            R = np.linalg.qr(np.vstack([R, T[n]]).T)[0].T
    return T


def probe(s, U, P, j):
    m = len(P)
    h = 0.22
    b = np.arange(m)
    X = np.stack([U, U * 0.83 + 0.169 * U[j]])
    t = np.cos(np.pi * np.arange(13) / 12.0)
    y = s.batch((0.5 + X[:, :, None, :] * t[:, None]).reshape(-1, s.n)).reshape(
        2, m, -1
    )
    H = np.linalg.pinv(np.polynomial.polynomial.polyvander(t, 8))
    a = y @ H[8]
    c = y @ H[7]
    if np.any(a <= 0):
        raise UnreliableModel
    return X, a, c


def fit(values, V, P, j):
    X, a, c = values
    k = (a / (np.einsum("pid,id->pi", X, V @ P) ** 8)) ** 0.125
    u = a**0.125
    v = np.einsum("pid,id->pi", X, (V @ P)[j]) * k
    q = c / (8 * u**6)
    rho = -2 * (q[1] / u[1] - q[0] / u[0]) / (v[1] / u[1] - v[0] / u[0])
    return (q[0] + v[0] * rho / 2) / u[0], rho, k[0]


def sign(s, P, T, top=0.432, h=0.000004, it=4):
    m = len(P)
    U = rp.angles(T @ P, top=top)
    x = 0.5 + np.vstack([U, -U])
    y = s.batch(x)
    D = (
        s.batch((x[:, None, :] + h * P).reshape(-1, s.n)).reshape(2 * m, -1)
        - y[:, None]
    ) / h
    D /= la.norm(D, axis=1)[:, None]
    a, b = np.split(D, 2)
    b = -b
    av = (a + b) * 0.5
    L = (b - a) @ av.T
    np.fill_diagonal(L, 0)
    i, j = linear_sum_assignment(-abs(L))
    sg = np.zeros(m)
    sg[j] = np.sign(L[i, j])
    A = np.where(sg[:, None] > 0, a, -b)
    B = np.where(sg[:, None] > 0, b, -a)
    U *= sg[:, None]
    V = (A + B) * 0.5
    values = probe(s, U, P, j)
    for r in range(it):
        if not r:
            t, rho, k = fit(values, V, P, j)
        u = np.einsum("ij,ij->i", U, V @ P)
        q = u + t / k
        p = u - t / k
        V = q[:, None] * A + p[:, None] * B
        V = V / la.norm(V, axis=1)[:, None]
        if r == it - 1:
            t, rho, k = fit(values, V, P, j)
    return V, t / k, rho / k, j, k


def bent(s, Q, P, x, alpha, r=0.42, h=0.0045):
    U = la.null_space(np.vstack([Q, P])).T
    # Differentiate along the less sensitive directions after a projected shift.
    V = np.vstack([np.zeros(s.n), Q])
    X = x[None] + V * r
    X = (
        x
        + (X - x)
        * np.minimum(
            1.0,
            np.min((0.486 - abs(x - 0.5)) / np.maximum(abs(X - x), 1.0e-16), axis=1),
        )[:, None]
    )
    y = s.batch(X)
    Y = s.batch((X[:, None, :] + h * U).reshape(-1, s.n)).reshape(len(X), -1)
    A = (Y - y[:, None]) / h
    Z = (A[1:] - A[0]) / (alpha * la.norm(X[1:] - x, axis=1)[:, None])
    C = np.linalg.qr((Q + Z @ U).T)[0].T
    U = la.null_space(np.vstack([C, P])).T
    a, b = np.split(s.batch(x + 0.00016 * np.vstack([C, -C])), 2)
    z = x - ((a - b) / (0.00032 * alpha)) @ C
    return C, U, z


def correct(s, W, t, C, U, j, h=0.000023):
    N = len(W)
    V = rp.angles(W, 0.46)
    X = 0.5 + V
    B = np.concatenate(
        [W[:, None, :], W[j, None, :], np.broadcast_to(U, (N, *U.shape))], axis=1
    )
    y = s.batch(X)
    F = s.batch((X[:, None, :] + h * B).reshape(-1, s.n)).reshape(N, -1) - y[:, None]
    M = np.diag(F[:, 0])
    M[np.arange(N), j] = F[:, 1]
    Z = la.solve(M, F[:, 2:])
    return W + Z @ U, la.null_space(np.vstack([C, W + Z @ U])).T


def modes7(s, z, V, r=28, h=1.1e-12):
    q = Slice(s, V.T, z)
    steps = (7.0e-11, 3.4e-9, 1.3e-7, 4.2e-06)
    K = tf.estimate(
        q, np.full(q.n, 0.5), r=r, h=h, stride=1.7e-9, steps=steps, threshold=0.008
    )
    R = la.orth(K.T).T @ V
    L = la.null_space(K).T @ V
    return R, L


def shape(s, z, U, h=0.000043, seed=473, small=0.021):
    rng = np.random.default_rng(seed)
    x = z + rng.uniform(-small, small, len(U)) @ U
    M, g, _, _ = curvature(Slice(s, U.T, x), np.full(len(U), 0.5), h)
    w, L = la.eigh(M)
    Q = L.T @ U
    return Q, w, x


def roughD(s, z, K, k=3, h=1.62e-11, seed=796):
    rng = np.random.default_rng(seed)
    X = z + rng.uniform(-0.026, 0.026, (k, len(K))) @ K
    M = np.stack([curvature(Slice(s, K.T, x), np.full(len(K), 0.5), h)[0] for x in X])
    D = joint(M, tolerance=5.0)
    a, b, c = la.svd(D, full_matrices=False)
    return a @ c @ K


def wave(s, z, Q):
    t = np.arange(-6.0, 7.0) * 0.011
    Y = s.batch((z + t[:, None, None] * Q).reshape(-1, s.n)).reshape(len(t), -1)
    p = np.ptp(Y, axis=0)
    i = np.argmax(p)
    b = np.polynomial.polynomial.polyfit(t, Y[:, i], 2)
    v = -0.5 * b[1] / b[2]
    R = p > 0.18 * (np.delete(p, i)).max()
    R[i] = False
    if not R.any():
        raise UnreliableModel
    r, h, w = ri.shiftwave(Y[:, R], t)
    mask = ~R
    mask[i] = False
    return z + v * Q[i] + r @ Q[R], Q[mask], Q[i], Q[R]


def phase(x, j, c=3.0, a=0.5):
    k = np.arange(j + 1)
    f = c ** (-k)
    u = x[:, None] * 2 * np.pi * f
    g = (a + 0.0 * k) ** (-k)
    h = f * 2 * np.pi / c
    return np.column_stack(
        [np.cos(u) @ ((1.0 - np.cos(h)) * g), np.sin(u) @ (np.sin(h) * g)]
    )


def coefs(L, m=18):
    X = np.linspace(-L, L, 2049)
    u = phase(X, m)
    v = np.arctan2(u[:, 1], u[:, 0])
    return X, v


def chord(s, x, D, h):
    y = s.test(x)
    a, b = s.batch(x + h * np.vstack([D, -D])).reshape(2, -1) - y
    return np.arctan2(a - b, a + b)


def trace5(s, p, D, start=0, end=20, scale=1.0):
    for i in range(start, end + 1):
        h = scale / 3.0 ** (i + 1)
        a = chord(s, p, D, h)
        L = 0.5 if i == 0 else 0.31
        X, v = coefs(L, i)
        t = np.interp(a, v, X)
        p = p - 3 * h * t @ D
    return p


def center5(s, z, D):
    limits = np.array([segment(z, v) for v in D])
    h = np.minimum(0.33, 0.98 * np.min(abs(limits), axis=1))
    y = s.test(z)
    a, b = s.batch(z + np.vstack([D, -D]) * np.tile(h, 2)[:, None]).reshape(2, -1) - y
    t = -np.arctan2((a - b) / np.sqrt(3.0), (a + b) / 3.0) / (2 * np.pi)
    return t


def estimates(s, z, E, seed=109, h=2.8e-5, n=8, amp=0.261):
    m = len(E)
    V = np.random.default_rng(seed).uniform(-amp, amp, (n, m)) @ E
    X = (
        z
        + V
        * np.minimum(
            1.0, np.min(np.where(V > 0, (0.984 - z) / V, (0.016 - z) / V), axis=1)
        )[:, None]
    )
    H = np.array([curvature(Slice(s, E.T, x), np.full(m, 0.5), h)[0] for x in X])
    return H


def edges(s, z, V, H, D, k=10, h=0.00009, seed=285, width=0.42):
    n = len(V)
    w = la.norm(D @ H @ D.T, axis=0)
    r, c = np.triu_indices(n, 1)
    ids = np.argsort(-w[r, c])[:n]
    i = r[ids]
    j = c[ids]
    rng = np.random.default_rng(seed)
    T = rng.uniform(-width, width, (k, n))
    X = T @ V
    T *= np.minimum(
        1.0, np.min(np.where(X > 0, (0.983 - z) / X, (0.017 - z) / X), axis=1)
    )[:, None]
    Y = z + T @ V
    L = V[i]
    R = V[j]
    U = np.vstack([V, -V, L + R, R - L, L - R, -L - R])
    q = s.batch((Y + h * U[:, None, :]).reshape(-1, s.n)).reshape(6, n, k)
    A, B, C, F, G, J = q
    a = (C - F - G + J) / (4 * h * h)
    p = ((C - G) + (F - J) - 2 * (A[j] - B[j])) / (2 * h**3)
    u = ((C - F) + (G - J) - 2 * (A[i] - B[i])) / (2 * h**3)
    mag = np.sqrt(p * p + u * u + a * a)
    norm = np.maximum(mag, np.max(mag, axis=1)[:, None] * 1.0e-5)
    a = a / norm
    p = p / norm
    u = u / norm
    M = np.eye(n)
    b = T[:, i].T
    c = T[:, j].T
    rhs = (p * c - u * b).ravel()
    J = (M[j, None] * p[:, :, None] - M[i, None] * u[:, :, None]).reshape(-1, n)
    x = la.lstsq(J, rhs)[0]
    for cutoff in [0.01, 0.003, 0.0009, 0.0003, 0.0001, 0.00003]:
        t = b - x[i, None]
        w = c - x[j, None]
        aux = a * (w * w - t * t) / np.copysign(np.maximum(abs(w * t), 0.0001), w * t)
        target = rhs - aux.ravel()
        weights = 1.0 / np.sqrt(1.0 + ((J @ x - target) / cutoff) ** 2)
        x = la.lstsq(J * weights[:, None], target * weights)[0]

    def fun(x):
        t = b - x[i, None]
        w = c - x[j, None]
        return (
            ((p * t - a) * w * w - (u * w - a) * t * t) / np.sqrt((t * w) ** 2 + 1.0e-7)
        ).ravel()

    x = least_squares(fun, x, loss="soft_l1", f_scale=0.00003, max_nfev=25).x
    return x


def diag(s, x, Q, h=1.0e-4, fac=0.5):
    y = s.test(x)
    a, b = s.batch(x + h * np.vstack([Q, -Q])).reshape(2, -1) - y
    return (
        x
        - np.clip(fac * h * (a - b) / np.maximum(a + b, 1.0e-17), -h * 3.0, h * 3.0) @ Q
    )


def projected(s, x, C, B, R, H, G, D):
    V = np.vstack([B, R, H])
    x = diag(s, x, C)
    x = diag(s, x, R, 0.00083)
    x = diag(s, x, V)
    # Keep the projected curvature probe wider than the leakage
    # from the rough block as the smooth gradient vanishes.
    for _ in range(11):
        x = diag(s, x, G, 0.001, 0.20)
    x = diag(s, x, C)
    x = diag(s, x, V, 2.0e-5)
    x = diag(s, x, V, 1.0e-6)
    return x


def dominant(s):
    X, D = landscape(s, r=int(np.ceil(0.46 * s.n)))
    g, alpha, y, A, L, V = space(s, X, D)
    gap = L[:-2] / np.maximum(1.0e-28, L[1:-1])
    n = 1 + np.argmax(gap)
    if n < 6 or max(gap) < 7.0 or n > s.n - 8:
        raise UnreliableModel
    u, F = classify(y, A, L, V, n, alpha)
    m = np.sum(u > 0.04)
    if not (3 <= m <= min(26, n - 1)):
        raise UnreliableModel
    P, Q = F[:m], F[m:]
    T = dirs(s, P, rep=3)
    a, t, rho, j, k = sign(s, P, T)
    W = a @ P
    sig = np.median(rho)
    x = 0.5 + (sig - t) @ W - ((Q @ g) / alpha) @ Q
    if np.max(abs(x - 0.5)) >= 0.488:
        raise UnreliableModel
    C, U, z = bent(s, Q, P, x, alpha)
    H, V = correct(s, W, t, C, U, j)
    return z, C, V, H


def interior(x, D):
    # Resolve unit-period ambiguity in the extracted coordinates before
    # any local correction would be distorted by clipping.
    if max(abs(x - 0.5)) < 0.39:
        return x
    U = np.vstack([D, -D, np.zeros(len(x))])
    Y = x + U[:, None, :] + U
    P = Y.reshape(-1, len(x))
    scores = np.max(np.abs(P - 0.5), axis=1) + 0.014 * np.linalg.norm(P - 0.5, axis=1)
    return P[np.argmin(scores)]


def explore(s):
    if not tg.feature(s):
        return False
    z, C, V, G = dominant(s)
    if not 10 <= len(V) <= 80:
        raise UnreliableModel
    K, L = modes7(s, z, V)
    Q, w, x = shape(s, z, L, seed=717)
    if len(Q) < 10:
        raise UnreliableModel
    start, E, B, R = wave(s, z, Q)
    if not 5 <= len(E) <= 28:
        raise UnreliableModel
    D = roughD(s, z, K, k=3, h=1.15e-11)
    b = center5(s, z, D)
    mech = np.vstack([B, R, E])

    M = estimates(s, z, E, n=8)
    T = sy._recover(M, 10, project=True)
    if T is None:
        raise UnreliableModel
    T = sy._refine(T, M)
    H = T @ E
    off = edges(s, z, H, M, T, h=0.00015, k=8)
    coarse = start + b @ D + off @ H
    coarse = interior(coarse, D)
    delta = D @ (coarse - start - off @ H)
    f = feasible(z + delta @ D, mech, 0.18)
    a = trace5(s, f, D, 1, 5)
    v = start + (delta + D @ (a - f)) @ D
    correction = edges(s, coarse, H, M, T, h=0.000158, k=6, seed=588, width=0.115)
    p = v + (off + correction) @ H
    a = tg.focus(s, p, H, r=0.087, k=51)
    y = trace5(s, a, D, 6, 20)
    x = projected(s, y, C, B, R, H, G, D)
    trace5(s, x, D, 17, 21)
    return True
