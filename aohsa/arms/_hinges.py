"""Infer a path of weak interactions in the active part of a flat landscape."""

import numpy as np
from scipy.linalg import null_space

from .._local import polish
from .._search import Search, UnreliableModel
from ._coupling import Block
from ._jumps import curve
from ._links import balance, line, sense
from ._seams import angular, focus, joined, locatewaves, sharpen, wavebasis


def sequence(q):
    rng = np.random.default_rng(3591)
    i, j = np.triu_indices(q.n, 1)
    seen = np.zeros((q.n, q.n), bool)
    for r in range(2):
        x = rng.uniform(0.18, 0.82, q.n)
        a = (rng.uniform(0.14, 0.86, q.n) - x)[:, None] * q.eye
        y = q.batch(x + np.vstack([np.zeros(q.n), a, a[i] + a[j]]))
        test = np.abs(y[1 + q.n :] - y[1 + i] - y[1 + j] + y[0]) > 1.0e-11 * np.ptp(y)
        seen[i[test], j[test]] = True
    seen |= seen.T | np.eye(q.n, dtype=bool)
    R, indices = np.unique(seen, axis=0, return_inverse=True)
    if len(R) != 4:
        raise UnreliableModel
    groups = [np.flatnonzero(indices == k) for k in range(len(R))]
    pattern = np.array([[seen[g[0], h[0]] for h in groups] for g in groups], bool)
    leaves = np.flatnonzero(pattern.sum(axis=1) == 2)
    if len(leaves) != 2:
        raise UnreliableModel
    i, j = sorted(leaves, key=lambda k: len(groups[k]))
    k = np.flatnonzero(pattern[i])[np.flatnonzero(pattern[i]) != i]
    h = np.flatnonzero(pattern[j])[np.flatnonzero(pattern[j]) != j]
    a, b, c, d = (groups[u] for u in [i, k[0], h[0], j])
    if k[0] == h[0] or len(a) != len(b) or len(c) != len(d) or len(a) >= len(c):
        raise UnreliableModel
    return a, b, c, d


def axis_pair(N, rng, h=0.000135, repeats=3, anchors=12):
    E = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    T = np.array([-2.0, -1.0, 1.0, 2.0])
    P = (T[:, None, None] * E).reshape(-1, 2)
    frames = []
    for i in range(repeats):
        x = rng.uniform(0.24, 0.76, 2)
        V = rng.uniform(0.08, 0.92, (anchors, N.m))
        vals = N.cross(x + h * np.vstack([np.zeros(2), P]), V)
        Y = vals[1:].reshape(4, 3, anchors) - vals[0]
        D = (Y[0] - 8 * Y[1] + 8 * Y[2] - Y[3])[:2] / (12 * h)
        H = (-Y[0] + 16 * Y[1] + 16 * Y[2] - Y[3]) / (12 * h * h)
        H[2] = (H[2] - H[0] - H[1]) * 0.5
        A = np.vstack([D, 0.008 * H])
        A -= A.mean(axis=1, keepdims=True)
        u, e, _ = np.linalg.svd(A, full_matrices=False)
        a, b, c = u[2:, -1]
        B = np.array([[a, c * 0.5], [c * 0.5, b]])
        w, U = np.linalg.eigh(B)
        index = np.argmax(abs(w))
        err = abs(w[1 - index] / w[index]) + e[-1] / e[-2]
        frames.append((err, U[:, index]))
    err, v = min(frames, key=lambda q: q[0])
    return np.array([v, [-v[1], v[0]]]), err


def axis_center(N, m=232, seed=745):
    n = N.n
    rng = np.random.default_rng(seed)
    P = np.array([[0.29] * n, [0.73] * n])
    R = np.eye(n)
    if n == 2:
        R, e = axis_pair(N, rng)
    elif n != 1:
        raise UnreliableModel
    x = np.full(n, 0.5)
    for u in R:
        a, b = line(N, P, u, m)
        x += a * u
    if max(abs(x - 0.5)) > 0.49:
        raise UnreliableModel
    y = balance(N, P, x, steps=11, rho=0.080)
    grid = rng.uniform(-0.071, 0.071, (9, n))
    grid *= np.minimum(1, 0.83 * np.min(0.5 - abs(y - 0.5)) / np.max(abs(grid)))
    a, b = sense(N, P, np.vstack([y + grid, y - grid])).reshape(2, -1)
    if np.max(abs(a - b)) > 1e-8 * np.ptp(a):
        raise UnreliableModel
    return balance(N, P, y, steps=3, rho=0.083)


def cross_modes(N, count=12, seed=771):
    n = N.n
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.18, 0.82, (count, n))
    V = rng.uniform(0.1, 0.9, (2, N.m))
    h = 0.000065
    H = h * np.array([-2.0, -1.0, 1.0, 2.0])[:, None, None] * np.eye(n)
    Y = sense(N, V, (X[:, None, None, :] + H).reshape(-1, n)).reshape(count, 4, n)
    G = (Y[:, 0] - 8 * Y[:, 1] + 8 * Y[:, 2] - Y[:, 3]) / (12 * h)
    _, sig, B = np.linalg.svd(G, full_matrices=False)
    split = 1 + np.argmax(sig[:-1] / np.maximum(sig[1:], 1.0e-30))
    if sig[split - 1] < 100 * sig[split]:
        raise UnreliableModel
    A, C = B[:split], B[split:]
    for j in range(2):
        h = 0.138
        z = np.vstack([C, -C])
        F = sense(N, V, (X[:, None, :] + h * z).reshape(-1, n)).reshape(count, 2, -1)
        U = (F[:, 0] - F[:, 1]) / (2 * h)
        corr = np.linalg.lstsq(G @ A.T, U, rcond=1.0e-9)[0]
        C = C - corr.T @ A
        C = np.linalg.qr(C.T)[0].T
        A = null_space(C).T
    return A, C


def transverse(q, i, j):
    N = Block(q, i, j)
    P, C = cross_modes(N)
    Q, D = cross_modes(N.reverse())
    U = np.zeros((len(P) + len(Q), q.n))
    U[: len(P), i] = P
    U[len(P) :, j] = Q
    a = q.attempt(3900, focus, U)
    if a is None:
        a = focus(q, U, seed=545, cap=10)
    r = q.section(j, np.full(q.n, 0.5), q.remaining)
    R = wavebasis(r, D)
    b = locatewaves(r, np.full(len(j), 0.5), R)
    x = 0.5 + a @ U
    x[j] += b @ R
    q.test(x)
    T = np.zeros((len(C), q.n))
    T[:, i] = C
    p = Search(
        lambda w: q.test(x + (w - 0.5) @ T),
        len(C),
        (np.zeros(len(C)), np.ones(len(C))),
        q.remaining,
        352,
    )
    if p.n == 1:
        curve(p, np.ones((1, 1)))
    else:
        p.attempt(4200, angular)
    x = x + (p.x - 0.5) @ T
    R0 = Search(
        lambda w: q.test(x + (w - 0.5) @ U),
        len(U),
        (np.zeros(len(U)), np.ones(len(U))),
        q.remaining,
        352,
    )
    R0.test(np.full(len(U), 0.5))
    R0.attempt(650, sharpen)
    R0.attempt(70 * len(U), polish, high=1.0e-8, low=1e-15, cycles=5)
    q.attempt(60 * q.n, polish, high=1e-6, low=1e-14, cycles=3)
    q.attempt(80 * q.n, sharpen)
    q.attempt(60 * q.n, polish, high=1e-9, low=1e-14, cycles=4)
    return True


def lattice(s, X):
    indices = s.active[X]
    for i in indices:
        points = np.tile(s.point, (161, 1))
        points[:, i] += np.arange(-80, 81) * np.spacing(s.point[i])
        s.physical_batch(points)
    if len(indices) == 2:
        step = np.arange(-11, 12)
        delta = np.array(np.meshgrid(step, step)).reshape(2, -1).T
        pts = np.tile(s.point, (len(delta), 1))
        pts[:, indices] += delta * np.spacing(s.point[indices])
        s.physical_batch(pts)


def hinge(s, groups):
    I, J = sorted((g.indices for g in groups), key=len, reverse=True)
    if len(I) < 6 or len(I) > 16 or len(J) < 2 or len(J) > 6:
        return
    a = np.full(s.n, 0.5)
    q = s.section(I, a, s.remaining)
    X, Y, Z, W = [I[j] for j in sequence(q)]
    if len(X) > 2:
        return
    q = s.section(J, a, s.remaining)
    if not joined(q, waves=True):
        return
    a[J] = q.x
    q = s.section(np.r_[X, Y], a, s.remaining)
    N = Block(q, np.arange(len(X)), np.arange(len(X), q.n))
    a[X] = axis_center(N)
    a[Y] = axis_center(N.reverse())
    q = s.section(np.r_[Z, W], a, s.remaining)
    transverse(q, np.arange(len(Z)), np.arange(len(Z), q.n))
    lattice(s, X)
    return 16
