"""Identify reflection axes from the rank of their local responses."""

import numpy as np

from .._local import bfgs, curvature, polish
from .._search import UnreliableModel
from ._edges import guesses
from ._reflection import mirror
from ._texture import scaling, solve
from ._warm import fit


def balance(H, rounds=12):
    p, n, _ = H.shape
    W = np.eye(n)
    for _ in range(rounds):
        H = H / np.linalg.norm(H, axis=(1, 2))[:, None, None]
        a, v = np.linalg.eigh(np.sum(H @ H, axis=0))
        A = (v * (a ** (-0.32))) @ v.T
        W = W @ A
        H = A @ H @ A
    return H / np.linalg.norm(H, axis=(1, 2))[:, None, None], W


def rankfit(H, v, r=3, loops=28, debug=False):
    n = len(v)
    v = v / np.linalg.norm(v)
    u, w, b = np.linalg.svd(H @ v, full_matrices=False)
    loss = w[r:] @ w[r:]
    eps = 1.0e-5
    I = np.eye(n)
    for k in range(loops):
        A = H.reshape(len(H), -1)
        c = u[:, :r]
        b = b[:r]
        P = (A - c @ (c.T @ A)).reshape(-1, n, n)
        J = (P - b.T @ (b @ P)).reshape(-1, n)
        G = J.T @ J
        for trial in range(5):
            q = np.linalg.solve(G + I * eps, v)
            q = q / np.linalg.norm(q)
            u1, w1, b1 = np.linalg.svd(H @ q, full_matrices=False)
            error = w1[r:] @ w1[r:]
            if error < loss:
                break
            eps *= 8
        if error >= loss:
            break
        if debug:
            print(k, loss, error, eps, 1 - v @ q)
        diff = 1.0 - abs(v @ q)
        v = q
        loss = error
        u, b = u1, b1
        eps = max(1.0e-14, eps * 0.18)
        if diff < 1.0e-15:
            break
    return loss, v


def axisframe(H, rounds=5, limit=26, debug=None):
    Z, W = balance(H, rounds)
    n = len(W)
    S = np.linalg.eigh(Z)[1].transpose(0, 2, 1)
    ids = np.argsort(-abs(np.linalg.eigvalsh(Z)), axis=1)
    X = S[np.arange(len(S))[:, None], ids].transpose(1, 0, 2).reshape(-1, n)
    rng = np.random.default_rng(6884)
    sols = []
    for i in range(n * limit):
        a = X[i] if i < len(X) else rng.normal(size=n)
        if i >= len(X) or i % 8 == 7:
            if sols:
                R = np.array([e[1] for e in sols])
                Q = np.linalg.qr(R.T)[0]
                a = a - 0.96 * Q @ (Q.T @ a)
        loss, v = rankfit(Z, a)
        if loss > 2.5e-7:
            continue
        u = W @ v
        u /= np.linalg.norm(u)
        if sols:
            g = np.array([abs(u @ e[2]) for e in sols])
            j = g.argmax()
            if g[j] > 0.92:
                if loss < sols[j][0]:
                    sols[j] = (loss, v, u)
                continue
            if np.linalg.cond(np.array([e[2] for e in sols] + [u])) > 3.0:
                continue
        sols.append((loss, v, u))
        if len(sols) == n:
            break
    if debug is not None:
        debug.append((i, len(sols), np.array([e[0] for e in sols])))
    if not sols:
        return
    return np.stack([e[2] for e in sols])


def network(H, D):
    R = D @ H @ D.T
    G = R / np.linalg.norm(R, axis=(1, 2))[:, None, None]
    V = np.linalg.norm(G, axis=0)
    scale = np.sqrt(np.diag(V))
    np.fill_diagonal(V, 0.0)
    S = V / (scale[:, None] * scale)
    return S


def correct(H, D, cycles=2):
    n = len(D)
    # Fit one common frame while retaining only the strongest pair interactions.
    for _ in range(cycles):
        S = network(H, D)
        link = np.zeros((n, n), bool)
        link[np.arange(n)[:, None], np.argsort(-S, axis=1)[:, :2]] = True
        link = link | link.T
        r, c = np.triu_indices(n, 1)
        m = ~link[r, c]
        r = r[m]
        c = c[m]
        R = D @ H @ D.T
        R = R / np.linalg.norm(R, axis=(1, 2))[:, None, None]
        J = np.zeros((len(R), len(r), n, n))
        J[:, np.arange(len(r)), r, :] = R[:, c, :]
        J[:, np.arange(len(r)), c, :] = R[:, r, :]
        K = J.reshape(-1, n * n)
        y = R[:, r, c].ravel()
        A = K.T @ K
        A.flat[:: len(A) + 1] += 1.0e-14
        A.flat[:: n * n * n + n + n * n + 1] += 1.0
        delta = np.linalg.solve(A, -K.T @ y).reshape(n, n)
        if max(abs(delta).ravel()) > 0.05:
            break
        D = D + delta @ D
        D /= np.linalg.norm(D, axis=1)[:, None]
    return D


def dense(s):
    if s.n < 6:
        return mirror(s, verify=True)
    n = s.n
    count = 12 if n <= 18 else 9
    step = 3.65e-05 if n >= 22 else 1.28e-5
    X = 0.5 + np.random.default_rng(101).uniform(-0.26, 0.26, (count, n))
    H = np.stack([curvature(s, x, step)[0] for x in X])
    D = axisframe(H)
    if D is None or len(D) != n:
        raise UnreliableModel
    D = correct(H, D)
    S = network(H, D)
    Z = np.zeros_like(S)
    Z[np.arange(n)[:, None], np.argsort(-S, axis=1)[:, :2]] = 1
    S = S * np.maximum(Z, Z.T)
    p, w = guesses(s, D, None, S, 8 if n >= 22 else 9, 0.000165)
    x = 0.5 + p @ D
    for i in np.flatnonzero(w == 0):
        if s.remaining < 700:
            break
        u = D[i]
        a = np.linspace(-0.99, 0.99, 847)
        ok = np.max(abs(x + a[:, None] * u - 0.5), axis=1) < 0.4995
        if ok.sum() > 5:
            a = a[ok]
        X = x + a[:, None] * u
        y = s.batch(X)
        local = np.flatnonzero((y < np.roll(y, -1)) & (y < np.roll(y, 1)))
        if not len(local):
            continue
        idx = local[np.argsort(y[local])[:12]]
        v = a[idx, None] + np.linspace(-0.00125, 0.00125, 11)[None, :]
        Y = x + v.reshape(-1, 1) * u
        x = Y[s.batch(Y).argmin()]
    s.test(x)
    s.attempt(
        42 * n, bfgs, economical=True, working_set=True, delta=1.0e-8, diagonal=5.0e-7
    )
    if s.remaining > 18 * n and n >= 15:
        s.attempt(s.remaining, adjacent, D)
    s.attempt(24 * n, polish, high=2.0e-6, low=1.0e-12, cycles=2)
    return True


def combined(s, weak):
    # Check for a rough component between a quadratic trend and a weak
    # oscillating block. All subproblems share the outer evaluation ledger.
    a, b, c = weak
    q = s.section(b, s.x, s.remaining)
    h = q.attempt(100, scaling)
    if not h:
        return
    r = s.section(a, s.x, s.remaining)
    if not r.attempt(r.remaining, fit, max(425, int(1.25 * r.n * r.n)), use=False):
        return
    q = s.section(b, s.x, s.remaining)
    if q.attempt(q.remaining, solve, h) is None:
        return
    r = s.section(c, s.x, s.remaining)
    if r.attempt(r.remaining, dense):
        return 14


def adjacent(s, D):
    # Estimate local oscillation spacing with even chords. Compare
    # the nearest two neighboring minima before the final polish.
    h = 0.0027
    P = np.array([-2.0, -1.0, 1.0, 2.0])[:, None, None] * h * D[None, :, :]
    v = s.best
    a, b, c, d = s.batch(s.x + P.reshape(-1, s.n)).reshape(4, -1) - v
    scale = b + c
    ok = scale > 0
    r = np.divide(a + d, 4 * scale, out=np.ones_like(b), where=ok)
    use = ok & (r > 0.04) & (r < 0.89)
    W = np.pi * h / np.arccos(np.sqrt(r[use]))
    if not len(W):
        return
    shifts = W[:, None] * D[use]
    R = np.array([-2.0, -1.0, 1.0, 2.0])[:, None, None] * shifts
    step = R.reshape(-1, s.n)
    s.batch(s.x + step)
    if s.best < v:
        s.attempt(
            26 * s.n,
            bfgs,
            economical=True,
            working_set=True,
            delta=1.0e-8,
            diagonal=5.0e-7,
        )
