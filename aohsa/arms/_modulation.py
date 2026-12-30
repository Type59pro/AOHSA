"""Resolve radial weights in a component with a localized fast oscillation.

With the active coordinates of the oscillation held fixed, a filter
removing smooth terms measures its relative weight at different anchors.
Fit a projected model in this subspace. Transverse readings recover the
remaining coordinates. Paired log readings cancel changes in amplitude
when one of the held coordinates is varied.
"""

from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space, orth
from scipy.special import logsumexp

from .._local import bfgs
from .._search import UnreliableModel
from ._carrier import descend
from ._mixture import choosefit, pack, step, unpack
from ._steep import strong


def weights(Y, degree=4):
    Q = null_space(
        np.polynomial.chebyshev.chebvander(np.linspace(-1, 1, Y.shape[1]), degree).T
    )
    return (Y - Y[:, :1]) @ Q @ Q.T


def discover(s, tries=3, k=10, rho=0.1, h=0.000075, degree=5, rng=None):
    n = s.n
    if rng is None:
        rng = np.random.default_rng(5191)
    X = 0.5 + rng.uniform(-rho, rho, (tries, n))
    T = (np.arange(k) - 0.5 * (k - 1)) * h
    Z = X[:, None, None, :] + T[:, None] * s.eye[:, None, :]
    Y = s.batch(Z.reshape(-1, n)).reshape(-1, k)
    W = weights(Y, degree)
    A = np.linalg.norm(W, axis=1).reshape(-1, n)
    a, j = divmod(np.argmax(A), n)
    return X[a], j, T, W[a * n + j] / A[a, j], A


class Read:
    def __init__(self, s, i, T, W):
        self.s = s
        self.v = T[:, None] * s.eye[i]
        self.w = W

    def __call__(self, X):
        Y = self.s.batch((X[:, None, :] + self.v).reshape(-1, self.s.n)).reshape(
            -1, len(self.w)
        )
        return (Y - Y[:, :1]) @ self.w


def anchor(s, tries=3, k=8, rho=0.075, h=0.000068, degree=4, seed=5191, scale=0.046):
    rng = np.random.default_rng(seed)
    d = s.n
    x, j, T, W, _A = discover(s, tries, k, rho, h, degree, rng)
    M = Read(s, j, T, W)
    n = s.n
    B = np.vstack([x, x + scale * s.eye, x - scale * s.eye, x + 0.145 * s.eye])
    Y = s.batch((B[:, None, :] + M.v).reshape(-1, n)).reshape(len(B), k)
    V = weights(Y, degree)
    w = V[0] / np.linalg.norm(V[0])
    rel = V / (V @ w)[:, None]
    dY = np.linalg.norm(rel[1:] - rel[0], axis=1).reshape(3, -1)
    sig = (V[1:] @ w).reshape(3, -1) / (V[0] @ w)
    err = np.max(dY, axis=0)
    L = abs(sig[0] - 1) + abs(sig[1] - 1)
    mask = (err < 0.00009) & (L < 0.21) & (sig[-1] > 0.66) & (sig[-1] < 1.43)
    ids = np.flatnonzero(mask)
    locked = np.flatnonzero(~mask)
    return SimpleNamespace(d=d, n=len(ids), x=x.copy(), M=M, ids=ids, locked=locked)


def collect(R, Z):
    X = np.tile(R.x, (len(Z), 1))
    X[:, R.ids] = 0.5 + Z
    v = R.M(X)
    return np.log(abs(v))


def full(s, R, N=310, h=0.12, count=7, rho=0.1, seed=533):
    n = R.n
    if n < 3 or n >= s.n:
        raise UnreliableModel
    rng = np.random.default_rng(seed)
    W = np.empty((0, n))
    k = 3
    if n <= 9:
        Z = np.eye(n)
        W = Z[3:]
        a = np.ones(3)
        T = np.empty((0, n))
        G = np.empty((0, n))
    else:
        m = 2
        Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        W = Q[:m]
        B = Q[m:]
        T = rng.normal(size=(count, m)) @ W
        T *= np.minimum(
            0.25 / np.max(abs(T), axis=1), rho * np.sqrt(n) / np.linalg.norm(T, axis=1)
        )[:, None] * rng.uniform(0.2, 1.0, (count, 1))
        T[0] = 0
        t = h * np.sqrt(n / 30)
        D = null_space(np.ones((1, len(B) + 1))) @ B
        P = T[:, None, :] + D * t
        y = collect(R, P.reshape(-1, n)).reshape(len(T), -1)
        G = (y - y.mean(axis=1, keepdims=True)) @ D / t
        _, a, Z = np.linalg.svd(G, full_matrices=False)
    D = np.vstack([Z[:3], W])
    X = rng.normal(size=(N, len(D))) @ D
    L = N // 5
    X[:L] = Z[rng.integers(0, k, L)] * rng.choice([-1, 1], L)[:, None] + 0.14 * X[:L]
    scale = np.minimum(
        0.476 / np.max(abs(X), axis=1), 0.28 * np.sqrt(n) / np.linalg.norm(X, axis=1)
    )
    X *= scale[:, None] * rng.uniform(0.08, 1.0, (N, 1))
    Y = collect(R, X)
    nt = N // 5
    return SimpleNamespace(
        W=W,
        T=T,
        G=G,
        v=Z,
        a=a,
        D=D,
        X=X[:-nt],
        y=Y[:-nt],
        XT=X[-nt:],
        test=Y[-nt:],
        d=s.n,
        rank=3,
    )


def arrange(u, p):
    v, a, b, c = unpack(u, p)
    I = [0, *list(np.argsort(a[1:]) + 1)]
    return v[I], a[I], b[I], c


def frame(s, R, H, u, amount=0.13, variant=0):
    V, a, b, c = arrange(u, len(H.D))
    scale = 0.21 * np.sqrt(s.n)
    hs = scale * amount
    base = R.x.copy()
    base[R.ids] = 0.5
    Z = np.vstack(
        [
            V[0] * 0.66,
            V[1] * 0.65,
            -V[0] * 0.51,
            -V[1] * 0.58,
            np.zeros(len(H.D)),
            V[2] * 0.98,
            V[2] * 0.67,
            V[2] * 1.22,
        ]
    )
    if variant == 1:
        Z = Z[[0, 1, 2, 4, 5, 6]]
    if variant == 2:
        Z = Z[[0, 1, 2, 5, 6]]
    if variant == 3:
        Z = Z[[0, 1, 4, 5]]
    D = s.eye[R.ids].T @ H.D.T
    U = null_space(H.D).T @ s.eye[R.ids]
    B = np.vstack([U, s.eye[R.locked]])
    maxz = 0.483 - hs * np.max(abs(B), axis=0)
    Z = (
        Z
        * np.minimum(
            1.0, np.min(maxz / np.maximum(1.0e-14, abs(Z @ D.T * scale)), axis=1)
        )[:, None]
    )
    X = base + Z @ D.T * scale
    pts = X[None, :, :] + hs * B[:, None, :]
    Y = R.M(pts.reshape(-1, s.n)).reshape(len(B), len(X))
    P0 = np.sum((V[None, :, :] - Z[:, None, :]) ** 2, axis=2) + b + amount**2
    return SimpleNamespace(
        V=V,
        a=a,
        b=b,
        c=c,
        B=B,
        D=D,
        scale=scale,
        hs=hs,
        base=base,
        Y=Y,
        Z=Z,
        P0=P0,
        nfree=len(U),
        amount=amount,
        X=X,
    )


def lift(E):
    P0 = E.P0
    Y = np.log(abs(E.Y))
    t = E.amount
    n = len(Y)
    z = np.zeros((n, 3))
    locked = np.arange(n) >= E.nfree

    def err(q):
        R = np.maximum(1.0e-8, P0 - 2 * t * q[:, None, :])
        A = -R * E.a - 0.5 * np.log(R)
        W = np.exp(A - logsumexp(A, axis=2, keepdims=True))
        P = np.log(W[:, :, 0]) + E.c
        e = P - Y
        e[locked] -= np.mean(e[locked], axis=1, keepdims=True)
        W = -W
        W[:, :, 0] += 1.0
        J = t * W * (2 * E.a + 1 / R)
        J[locked] -= np.mean(J[locked], axis=1, keepdims=True)
        return e, J

    for i in range(10):
        r, J = err(z)
        step = np.array(
            [np.linalg.lstsq(mat, vec, rcond=1.0e-7)[0] for mat, vec in zip(J, r)]
        )
        step = np.clip(step, -0.18, 0.18)
        for j in range(6):
            zn = np.clip(z - step, -0.58, 0.58)
            rn, _ = err(zn)
            ok = np.linalg.norm(rn, axis=1) <= np.linalg.norm(r, axis=1)
            if np.all(ok):
                break
            step[~ok] *= 0.33
        z = zn
    r, J = err(z)
    return z


def rebuild(s, E, z, clip=True):
    if clip:
        z = z.copy()
        z *= np.minimum(
            1.05, np.sqrt(E.b) / np.maximum(1.0e-12, np.linalg.norm(z, axis=0))
        )
    return E.base + E.scale * (E.V @ E.D.T + z.T @ E.B)


def match(s, exps=(-23, -27, -30, -32, -31, -29, -33)):
    n = s.n
    M = np.zeros((2 * n, len(s.lower)))
    M[:, s.active] = np.vstack([s.eye, -s.eye])
    for i in exps:
        x = s.point.copy()
        y = s.best
        h = np.exp2(np.floor(np.log2(s.width)) + i)
        T = M.copy()
        T[:, s.active] *= h
        a, b = s.physical_batch(x + T).reshape(2, n)
        scale = np.median((a - y + b - y) / (2 * h))
        if scale <= 0:
            break
        v = (a - b) / (2 * scale)
        p = x.copy()
        p[s.active] -= v
        if np.linalg.norm(v) > 3 * np.max(h):
            break
        s.physical_batch(p[None, :])[0]


def refine(s, x, steps=50):
    if x is None:
        x = np.full(s.n, 0.5)
    y = s.test(x)
    if s.remaining < 4 * s.n:
        raise UnreliableModel
    q = s.section(np.arange(s.n), np.clip(x, 0.0, 1.0), s.remaining)
    q.test(np.clip(x, 0.0, 1.0))
    q.attempt(steps * s.n, bfgs, economical=True, working_set=True)
    b = q.best
    q.attempt(20 * s.n + 450, descend, q.x.copy(), 0.094, 10)
    v = q.best
    if s.n <= 22:
        q.attempt(55 * q.n, strong, q.x, q.best)
    s.attempt(s.remaining, match)
    return y, b, v, s.best


def amend(s, R, H, E, z, num=192, seed=8945):
    V = E.V @ H.D
    scale = E.scale
    # Add a normalized estimate of the missing transverse direction.
    correction = np.minimum(
        1.0, np.sqrt(E.b) / np.maximum(np.linalg.norm(z, axis=0), 1.0e-9)
    )
    r = (E.B.T @ z).T * correction[:, None]
    P = V + r[:, R.ids]
    Q = orth(P.T).T
    a = E.a
    M = P @ Q.T
    b = np.maximum(0.012, E.b - np.sum(r[:, R.ids] ** 2, axis=1))
    rng = np.random.default_rng(seed)
    len(P[0])
    Y = rng.normal(size=(num, len(P))) @ Q
    Y = Y / np.linalg.norm(Y, axis=1)[:, None] * rng.uniform(0.08, 1.22, (num, 1))
    near = num // 2
    Y[:near] = 0.12 * Y[:near] + P[-1] * rng.uniform(0.12, 1.2, (near, 1))
    Y *= np.minimum(1.0, 0.48 / (np.max(abs(Y), axis=1) * scale))[:, None]
    y = collect(R, Y * scale)
    U = pack(M, a, b, E.c)
    u, err = step(np.column_stack([Y @ Q.T, np.zeros(len(Y))]), y, U, 84)
    _M2, _a2, _b2, _c2 = unpack(u, len(Q))
    return SimpleNamespace(D=Q), u, err


def model(s, seed):
    compact = seed == 5191 and s.budget < 1500 * s.population.size
    if compact:
        R = anchor(s, tries=1, k=6, degree=3, seed=seed)
        if R.n < 2 and s.n >= 8 and s.remaining > 135 * s.n + 800:
            s.dense_ridge = True
            return
        many = len(R.locked) > s.n * 0.30 and s.n > 18
        H = full(s, R, h=0.19, count=6 if many else 4, N=145 if many else 126)
    else:
        R = anchor(s, tries=3, seed=seed)
        H = full(s, R, h=0.19, N=270 if s.n > 60 else 310)
    u, loss = choosefit(H)
    if loss > 0.005:
        return
    mode = 1 if s.n > 18 else 0
    if compact and not many and s.n > 18:
        mode = 3
    E = frame(s, R, H, u, 0.14, mode)
    z = lift(E)
    if s.n > 18:
        H, u, err = amend(s, R, H, E, z, (114 if many else 96) if compact else 164)
        if err < 0.002:
            E = frame(s, R, H, u, 0.14, 3)
            z = lift(E)
    X = rebuild(s, E, z)
    if not np.isfinite(X).all():
        raise UnreliableModel
    mismatch = abs(np.linalg.norm(z[:, -1]) - np.sqrt(E.b[-1]))
    good = (
        loss < 0.00005
        and mismatch < 0.35
        and E.a[-1] > max(E.a[:-1]) * 1.1
        and E.a[-1] < 70
        and np.max(abs(X[-1] - 0.5)) < 0.66
    )
    return X[-1], good


def recover(s):
    # These pilots use fixed anchors. A second call on the same objective
    # repeats the same failed tests and can consume the refinement reserve.
    if getattr(s, "modulation_checked", False):
        return False
    s.modulation_checked = True
    # Reuse the same budget for a different probe if the lifted length
    # contradicts the projected fit, or refinement strays from the model.
    backup = None
    for seed in [5191, 9299]:
        if s.remaining < (110 if seed == 5191 else 155) * s.n + 2600:
            break
        proposal = s.attempt(s.remaining, model, seed)
        if proposal is None:
            if seed == 5191 and getattr(s, "dense_ridge", False):
                from ._parallels import recover as fit_planes

                if s.attempt(s.remaining, fit_planes):
                    return True
            continue
        x, good = proposal
        if not good and s.remaining > 195 * s.n + 2800 and seed == 5191:
            backup = x
            continue
        steps = 32 if s.n > 60 or s.remaining < 75 * s.n else 52
        s.attempt(s.remaining, refine, x, steps)
        if np.linalg.norm(x - s.x) < 0.21 * np.sqrt(s.n):
            return True
    if backup is not None and s.remaining > 35 * s.n:
        s.attempt(s.remaining, refine, backup, 32)
    return False


def possible(s, seed=374):
    rng = np.random.default_rng(seed)
    v = rng.choice([-1.0, 1.0], s.n)
    x = 0.5 + rng.uniform(-0.01, 0.01, s.n)
    y = s.batch(x + np.arange(-8.0, 9.0)[:, None] * v * 0.000041)
    scale = np.ptp(y)
    high = np.linalg.norm(np.diff(y, 8))
    if seed == 374 and 5.0e-9 * scale < high <= 3.0e-8 * scale and s.remaining > 17:
        return possible(s, 814)
    return high > 3.0e-8 * scale
