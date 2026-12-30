"""Estimate latent directions from repeated jumps in the gradient."""

import numpy as np

from .._search import UnreliableModel
from ._texture import close


def seq(q, x, rng, count=28, h=5.5e-13, stride=2.4e-12):
    d = rng.normal(size=q.n)
    t = np.arange(count)
    p = x + t[:, None] * stride * d / np.linalg.norm(d)
    a = q.batch(p)
    b = q.batch((p[:, None, :] + h * q.eye).reshape(-1, q.n)).reshape(len(t), q.n)
    slopes = (b - a[:, None]) / h
    if not np.isfinite(slopes).all():
        raise UnreliableModel
    return slopes


def curve(q, D):
    V = np.linalg.inv(D).T
    V /= np.linalg.norm(V, axis=1)[:, None]
    x = np.full(q.n, 0.5)
    shifts = []
    for i, v in enumerate(V):
        t = np.arange(-28.0, 29.0) * 0.00213
        y = q.batch(x + np.outer(t, v))
        j = y.argmin()
        a, f = close(q, x, v, t[j], 0.00213, y[j], 7)
        shifts.append(a)
    p = x + np.array(shifts) @ V
    q.test(p)

    for h in [0.003, 0.00005, 1.0e-6, 1.0e-8, 1.0e-10]:
        for v in V:
            close(q, q.x, v, 0, h, q.best, cycles=5)
    return True


def choose(G, eps=0.103):
    """Vote across independent chains and refine each axial cluster."""
    m, _, n = G.shape
    diff = np.concatenate([G[:, i:] - G[:, :-i] for i in (1, 2)], axis=1)
    X = diff.reshape(-1, n)
    chain = np.arange(len(X)) // diff.shape[1]
    mag = np.linalg.norm(X, axis=1)
    keep = mag > 0.045 * np.percentile(mag, 83)
    mag = mag[keep]
    chain = chain[keep]
    X = X[keep]
    if len(X) < n:
        return
    A = X / mag[:, None]
    score = np.maximum(0.0, 1.0 - (2.0 / eps**2) * (1.0 - abs(A @ A.T)))
    row, col = np.where(score > 0)
    votes = np.zeros((len(A), m))
    np.maximum.at(votes, (row, chain[col]), score[row, col])
    hist = votes.sum(axis=1) + 0.23 * score.sum(axis=1) + 0.01 * mag / mag.max()
    basis = []
    for i in np.argsort(-hist):
        if any(abs(A[i] @ r) > 0.74 for r in basis):
            continue
        cur = A[i]
        for _ in range(4):
            dot = A @ cur
            w = 1.0 / (1.0 + (1.0 - abs(dot)) * 4 / eps**2) ** 2
            u = (np.sign(dot) * w) @ A
            cur = u / np.linalg.norm(u)
        if np.linalg.cond(basis + [cur]) > 3.7:
            continue
        basis.append(cur)
        if len(basis) == n:
            return np.stack(basis)


def jump(q, cycles=14, count=21, h=2.8e-13, stride=2.75e-12):
    if q.n > 18:
        return
    if q.n == 1:
        return curve(q, q.eye)
    rng = np.random.default_rng(781)
    n = q.n
    data = []
    points = rng.uniform(0.38, 0.62, (9 * cycles, n))
    y = q.batch(points)
    if np.ptp(y) <= 0 or not np.isfinite(y).all():
        return
    h = max(h, np.clip(1.0e-15 * np.max(abs(y)) / np.ptp(y), 1.0e-13, 3.1e-13))
    high = points[np.argsort(-y)[:cycles]]
    for i, p in enumerate(high):
        a = seq(q, p, rng, count, h, stride)
        data.append(a)
    D = choose(np.stack(data))
    if D is None:
        D = choose(np.stack(data), eps=0.175)
        if D is None:
            return
    return curve(q, D)


def rough(q):
    # Compare local second differences across scales before testing
    # for piecewise linear variation at the smallest resolved spacing.
    t = np.arange(-3.0, 4.0)
    u = np.random.default_rng(1295).uniform(-1, 1, q.n)
    a = q.batch(0.5 + t[:, None] * u * 1.0e-6)
    b = q.batch(0.5 + t[:, None] * u * 1.0e-8)
    return np.linalg.norm(np.diff(b, 2)) > 0.001 * np.linalg.norm(np.diff(a, 2))
