"""Demodulate a multiplicative carrier over two independent blocks.

Filter out the local smooth trend with a pilot waveform calibrated at
each anchor. Double centering of the log amplitudes cancels any unknown
multiplicative factor depending only on the row or on the column of the
grid. Fit the remaining interaction and recover unobserved coordinates
with new, paired readings.
"""

from copy import copy
from types import SimpleNamespace

import numpy as np
from scipy.linalg import null_space, orth
from scipy.special import logsumexp

from .._local import bfgs
from .._search import UnreliableModel
from ._activity import squeeze
from ._carrier import descend
from ._mixture import pack, resp, unpack


def make(s, direction, r=None, k=15, h=0.00118, degree=8, order=3):
    if r is None:
        r = np.zeros(s.n)
    t = np.linspace(-1, 1, k)
    T = t[:, None] * direction * h * (k - 1) * 0.5
    y = s.batch(0.5 + r + T)
    U = np.polynomial.chebyshev.chebvander(t, degree)
    Q = np.linalg.qr(U, mode="complete")[0][:, degree + 1 :]
    z = (
        y
        - U[:, : min(4, degree + 1)]
        @ np.linalg.lstsq(U[:, : min(4, degree + 1)], y, rcond=None)[0]
    )
    M = (t[:, None] ** np.arange(order + 1)) * z[:, None]
    A = Q.T @ M
    mat = np.linalg.pinv(A)
    w = Q @ mat[0]
    return SimpleNamespace(
        t=t, T=T, r=r, w=w, s=s, Q=Q, P=mat @ Q.T, B=Q @ A, score=1 / np.linalg.norm(w)
    )


def evaluate(M, X, err=False):
    s = M.s
    Y = s.batch((0.5 + M.r + X[:, None, :] + M.T).reshape(-1, s.n)).reshape(len(X), -1)
    Y -= Y[:, [0]]
    if err:
        Z = Y @ M.P.T
        e = np.linalg.norm((Y - Z @ M.B.T) @ M.Q, axis=1)
        return np.log(abs(Z[:, 0])), e, Z
    return np.log(abs(Y @ M.w))


def isolate(s, seed=584, r=0.078, **kw):
    rng = np.random.default_rng(seed)
    trial = sorted(
        [make(s, s.eye[i], **kw) for i in rng.choice(s.n, min(s.n, 9), replace=False)],
        key=lambda M: -M.score,
    )
    M = trial[0]
    X = np.vstack([r * s.eye, -r * s.eye])
    _y, e, _z = evaluate(M, X, True)
    level = np.max(e.reshape(2, -1), axis=0) / M.score
    A = np.flatnonzero(level > 1.0e-4)
    B = np.flatnonzero(level <= 1.0e-4)
    return M, A, B


def double(Y):
    d = Y - np.mean(Y, axis=0, keepdims=True)
    return d - np.mean(d, axis=1, keepdims=True)


def build(
    s,
    count=11,
    sites=70,
    rho=0.29,
    h=0.012,
    ma=2,
    k=12,
    order=2,
    degree=7,
    seed=584,
    seed2=481,
):
    M, A, B = isolate(s, seed, k=12, order=2, degree=7)
    d = s.n
    n = len(B)
    s.mixed_carrier = n == 0
    if n < 5 or len(A) < 2:
        raise UnreliableModel
    rng = np.random.default_rng(seed2)
    # Build an orthogonal plane in the fast component.
    V = rng.choice([-1.0, 1.0], (len(A), len(A))) + 0.13 * rng.normal(
        size=(len(A), len(A))
    )
    W = np.linalg.qr(V)[0].T[:ma] @ s.eye[A]
    U = rng.normal(size=(count, ma))
    U /= np.linalg.norm(U, axis=1)[:, None]
    T = U @ W
    T *= np.minimum(0.429 / np.max(abs(T), axis=1), rho * np.sqrt(len(A)))[:, None]
    T *= np.linspace(0.0, 1.0, count)[:, None]
    I = M.T[-1] / np.linalg.norm(M.T[-1])
    P = []
    T2 = []
    for t in T:
        best = None
        for _ in range(4):
            r = t + (rng.normal(size=ma) @ W) * 0.0016
            L = make(s, I, r, k, 0.00118, degree, order)
            if best is None or L.score > best.score:
                best = L
            if L.score > M.score * 0.84:
                break
        P.append(best)
        T2.append(best.r)
    T = np.array(T2)
    if n > 6:
        D = null_space(np.ones((1, n + 1))) @ s.eye[B]
        F = np.array([evaluate(L, h * D) for L in P])
        G = double(F) @ D / h
        _, a, Q = np.linalg.svd(G[:, B], full_matrices=False)
        Z = Q[:5] @ s.eye[B]
    else:
        D = s.eye[B]
        F = None
        Z = D
        a = np.ones(n)
        G = np.zeros((count, d))
    X = rng.normal(size=(sites, len(Z))) @ Z
    m = sites // 3
    X[:m] = (
        Z[rng.integers(0, len(Z), m)] * rng.choice([-1, 1], m)[:, None] + 0.09 * X[:m]
    )
    X *= np.minimum(
        0.472 / np.max(abs(X), axis=1), 0.29 * np.sqrt(n) / np.linalg.norm(X, axis=1)
    )[:, None] * rng.uniform(0.075, 1.0, (sites, 1))
    X[0] = 0.0
    Y = np.array([evaluate(L, X) for L in P])
    if np.std(double(Y)) < 0.00002:
        raise UnreliableModel
    return SimpleNamespace(
        M=M, A=A, B=B, T=T, W=W, D=D, F=F, G=G, Z=Z, X=X, Y=Y, P=P, h=h, a=a, d=s.n
    )


class Family:
    def __init__(self, R):
        self.d = int(R.d)
        self.scale = 0.21 * np.sqrt(self.d)
        self.Q = np.vstack([R.Z, R.W])
        self.p = len(self.Q)
        self.Z = R.Z
        self.W = R.W
        X = ((R.T[:, None, :] + R.X[None, :, :]) @ self.Q.T / self.scale).reshape(
            -1, self.p
        )
        self.M = np.column_stack([X, np.zeros(len(X))])
        self.Y = double(R.Y)
        self.R = R

    def evaluate(self, u, jac=False):
        out = resp(self.M, u, jac)
        if not jac:
            return (double(out.reshape(self.Y.shape)) - self.Y).ravel()
        y, J = out
        return (double(y.reshape(self.Y.shape)) - self.Y).ravel(), double(
            J[:, :-1].reshape(*self.Y.shape, -1)
        ).reshape(len(y), -1)

    def step(self, u, steps=135, reg=0.0, eps=3.0e-10):
        p = self.p
        r, J = self.evaluate(u, True)
        base = r @ r
        lam = 0.001
        for i in range(steps):
            if base < eps**2 * len(r):
                break
            g = J.T @ r
            B = J.T @ J
            diag = np.maximum(B.diagonal(), max(B.diagonal()) * 3.0e-10)
            for _ in range(11):
                H = B.copy()
                H.flat[:: len(u)] += lam * diag + 1.0e-20
                v = np.linalg.solve(H, g)
                d = v / max(1.0, max(abs(v)) / 0.36)
                xn = u.copy()
                xn[:-1] -= d
                mat = xn[:-1].reshape(-1, p + 2)
                mat[:, p] = np.clip(mat[:, p], -3.0, 3.6)
                mat[:, p + 1] = np.clip(mat[:, p + 1], -1.8, 1.8)
                mat[:, :p] /= np.maximum(
                    1.0, np.linalg.norm(mat[:, :p], axis=1) / 1.94
                )[:, None]
                e = self.evaluate(xn)
                loss = e @ e
                if loss < base:
                    gain = (base - loss) / max(1.0e-60, d @ (2 * g - B @ d))
                    lam = max(
                        1.0e-14,
                        lam * (0.27 if gain > 0.75 else 2.1 if gain < 0.25 else 0.7),
                    )
                    break
                lam *= 6.0
            if loss >= base:
                break
            u = xn
            if base - loss < base * 1.0e-11:
                break
            base = loss
            r, J = self.evaluate(u, True)
        return u, np.sqrt(base / len(r))

    def start(self, k, rng, method=0):
        p = self.p
        len(self.Z)
        a = np.array([1.0, 0.55, 2.0, 0.35, 6.0])[:k] * np.exp(
            rng.uniform(-0.28, 0.28, k)
        )
        if method % 3 == 0:
            V = rng.normal(size=(k, p))
            V /= np.linalg.norm(V, axis=1)[:, None]
            V *= rng.uniform(0.6, 1.0, (k, 1))
        elif method % 3 == 1:
            V = np.eye(p)[:k] * 0.74 * rng.choice([-1.0, 1.0], (k, 1))
            V += rng.normal(size=(k, p)) * 0.124
        else:
            V = orth(rng.normal(size=(k, k)))
            V = np.column_stack([V * 0.81, 0.14 * rng.normal(size=(k, p - k))])
        b = rng.uniform(0.05, 0.43, k)
        return pack(V, a, b, 0.0)


class Profile(Family):
    def step2(self, u, steps=120, amt=0.025, prior=True, reg=0.2, eps=1.0e-8):
        p = self.p
        r, J = self.evaluate(u, True)
        base = r @ r
        lam = 0.0008
        np.sqrt(1.0 / max(12, self.d))
        lo = np.log(np.array([1.0, 0.60, 2.0, 0.4, 5.5]))
        hidden = np.sqrt(max(0.042, (len(self.R.A) - len(self.W)) / self.d))

        def guide(v):
            W = v[:-1].reshape(-1, p + 2)
            m = len(W)
            H = (m, m * (p + 2))
            ids = np.arange(m)
            B = np.zeros((m, m, p + 2))
            B[ids, ids, :p] = 2 * W[:, :p] * 0.5
            B[ids, ids, p + 1] = W[:, p + 1]
            C = np.eye(m * (p + 2)).reshape(m, p + 2, -1)
            D = np.vstack([B.reshape(H), C[:, p, :] * 0.29, C[:, p + 1, :] * 0.62])
            cost = np.r_[
                0.5 * (np.sum(W[:, :p] ** 2, axis=1) + W[:, p + 1] ** 2 - 1.18),
                0.29 * (W[:, p] - lo),
                0.62 * (W[:, p + 1] - hidden),
            ]
            return D, cost

        for i in range(steps):
            if base < eps**2 * len(r):
                break
            g = J.T @ r
            B = J.T @ J
            if prior and i < min(62, steps // 2) and base > len(r) * 2.0e-10:
                D, cost = guide(u)
                w = reg * base
                g += w * (D.T @ cost)
                B += w * (D.T @ D)
            diag = np.maximum(B.diagonal(), max(B.diagonal()) * 1.0e-10)
            for _ in range(9):
                H = B.copy()
                H.flat[:: len(u)] += lam * diag + 1.0e-21
                v = np.linalg.solve(H, g)
                d = v / max(1.0, max(abs(v)) / 0.35)
                xn = u.copy()
                xn[:-1] -= d
                mat = xn[:-1].reshape(-1, p + 2)
                mat[:, p] = np.clip(mat[:, p], -2.7, 3.0)
                mat[:, p + 1] = np.clip(abs(mat[:, p + 1]), 0.003, 1.6)
                mat[:, :p] /= np.maximum(
                    1.0, np.linalg.norm(mat[:, :p], axis=1) / 1.94
                )[:, None]
                e = self.evaluate(xn)
                loss = e @ e
                if loss < base:
                    gain = (base - loss) / max(1.0e-60, d @ (2 * g - B @ d))
                    lam = max(
                        1.0e-13,
                        lam * (0.23 if gain > 0.7 else 1.8 if gain < 0.2 else 0.64),
                    )
                    break
                lam *= 4.0
            if loss >= base:
                if prior:
                    prior = False
                    lam = 0.001
                    continue
                break
            u = xn
            if base - loss < base * 1.0e-11:
                break
            base = loss
            r, J = self.evaluate(u, True)
        return u, np.sqrt(base / len(r))

    def new(self, rng, mode=0):
        k = 5
        p = self.p
        q = len(self.Z)
        a = np.array([1.0, 0.55, 1.9, 0.37, 5.7]) * np.exp(rng.uniform(-0.17, 0.17, k))
        b = np.full(k, max(0.04, (len(self.R.A) - len(self.W)) / self.d))
        if mode == 0:
            V = np.column_stack(
                [np.linalg.qr(rng.normal(size=(4, 4)))[0], np.zeros((4, p - 4))]
            )
            V = np.vstack([V, np.eye(p)[4] * rng.choice([-1, 1])])
            V += rng.normal(size=(k, p)) * min(0.16, 1 / np.sqrt(self.d))
        elif mode == 1:
            V = rng.normal(size=(k, p))
        elif mode == 2:
            V = np.column_stack(
                [
                    np.linalg.qr(rng.normal(size=(q, q)))[0][:k],
                    rng.normal(size=(k, p - q)) / np.sqrt(self.d),
                ]
            )
        else:
            V = rng.normal(size=(k, p))
            V[:4, 4:] *= 0.23
            V[4] *= 0.12
            V[4, 4] = rng.choice([-1, 1])
        V /= np.linalg.norm(V, axis=1)[:, None]
        V *= np.sqrt(1.12 - b)[:, None]
        return pack(V, a, b, 0.0)


def along(P0, a, obs, t, maxnorm=0.78, steps=14):
    # Independent projections on missing directions, fitted from matched readings.
    t = np.broadcast_to(np.array(t), len(obs))[:, None, None]
    z = np.zeros((len(obs), len(a)))

    def score(z):
        R = np.maximum(1.0e-12, P0 + t * t - 2 * t * z[:, None, :])
        val = -a * R - 0.5 * np.log(R)
        P = np.exp(val - logsumexp(val, axis=2, keepdims=True))
        y = np.log(P[:, :, 0])
        r = y - obs
        r -= np.mean(r, axis=1, keepdims=True)
        w = -P
        w[:, :, 0] += 1.0
        J = t * (2 * a + 1 / R) * w
        J -= np.mean(J, axis=1, keepdims=True)
        return r, J

    for i in range(steps):
        r, J = score(z)
        d = np.array([np.linalg.lstsq(A, e, rcond=1.0e-9)[0] for A, e in zip(J, r)])
        d /= np.maximum(1.0, np.max(abs(d), axis=1) / 0.23)[:, None]
        for it in range(6):
            zn = np.clip(z - d, -maxnorm, maxnorm)
            rn, _ = score(zn)
            ok = np.linalg.norm(rn, axis=1) <= np.linalg.norm(r, axis=1)
            if np.all(ok):
                break
            d[~ok] *= 0.33
        z = zn
        if np.max(abs(d)) < 1.0e-8:
            break
    r, _ = score(z)
    return z, np.sqrt(np.mean(r * r, axis=1))


def base(V, a, b, X):
    R = np.sum((X[:, None, :] - V) ** 2, axis=2) + b
    phi = -a * R - 0.5 * np.log(R)
    return R, phi[:, 0] - logsumexp(phi, axis=1)


def trans(s, F, u, I, k=12, h=0.00118, degree=7, order=2, t=0.134, m=1):
    R = F.R
    V, a, b, _c = unpack(u, F.p)
    j = a.argmax()
    scale = F.scale
    B = null_space(R.W[:, R.A]).T @ s.eye[R.A]
    Z = F.Z
    P = V[:, : len(Z)]
    C = np.vstack([np.zeros(len(Z)), P * 0.74, -P * 0.69, P[j], 0.36 * P[j]])
    Y = C @ Z * scale
    Y *= np.minimum(1.0, 0.454 / np.maximum(1.0e-14, np.max(abs(Y), axis=1)))[:, None]
    Zn = Y @ F.Q.T / scale
    RR, y0 = base(V, a, b, Zn)
    limits = np.minimum(t, 0.429 / np.maximum(1.0e-10, np.max(abs(B), axis=1) * scale))
    np.random.default_rng(769)

    def model(T):
        L = make(s, I, T, k, h, degree, order)
        return evaluate(L, Y)

    a0 = model(np.zeros(s.n))
    obs = np.array([model(di * amp * scale) for di, amp in zip(B, limits)]) - a0 + y0
    z, _loss = along(RR, a, obs, limits)
    return V @ F.Q + z.T @ B


def obtainB(F, u, P):
    R = F.R
    if getattr(R, "F", None) is None:
        return P
    V, a, b, _c = unpack(u, F.p)
    X = R.T @ F.Q.T / F.scale
    RR, y0 = base(V, a, b, X)
    obs = R.F.T - R.Y[:, 0] + y0
    z, _loss = along(RR, a, obs, R.h / F.scale, maxnorm=0.7)
    Vb = z.T @ R.D
    pred = Vb @ R.Z.T
    return P + Vb - pred @ R.Z


def estimate(F, tries=55, short=38, accept=3.0e-7, seed=581):
    rng = np.random.default_rng(seed)
    R = F.R
    if short and short < len(R.X):
        S = copy(R)
        # Keep part of the axial set and part of the isotropic set.
        ind = np.linspace(0, len(R.X) - 1, short).astype(int)
        S.X = S.X[ind]
        S.Y = S.Y[:, ind]
        M = Profile(S)
    else:
        M = F
    best = 1.0e9
    ans = None
    n = 0
    for it in range(tries):
        a = it % 5
        u = M.start(5, rng, it % 3) if a <= 2 else M.new(rng, 3 if a == 3 else 0)
        if it % 4 < 2:
            w, loss = M.step(u, steps=83, eps=4.0e-8)
        else:
            w, loss = M.step2(u, steps=83, eps=4.0e-8)
        if loss < min(best * 1.8, 0.003) or it == 0:
            t, quality = F.step(w, steps=75, eps=4.0e-8)
            n += 1
            if quality < best:
                best = quality
                ans = t
            if best < accept:
                break
    if ans is None:
        raise UnreliableModel
    return ans, best, it + 1, n


def recover(s):
    par = {
        "count": 10 if s.n > 60 else 11,
        "sites": 58 if s.n > 60 else 70,
        "k": 12,
        "degree": 7,
        "order": 2,
        "h": 0.016 if s.n > 60 else 0.012,
    }
    if s.n >= 70:
        par.update(count=10, sites=46, k=10, degree=6, h=0.016)
    R = build(s, **par)
    F = Profile(R)
    u, loss, _, _ = estimate(F, tries=88, short=39)
    _V, a, _b, _ = unpack(u, F.p)
    if loss > 0.001:
        raise UnreliableModel
    I = R.M.T[-1] / np.linalg.norm(R.M.T[-1])
    Y = trans(s, F, u, I, k=par["k"], degree=par["degree"], order=par["order"])
    P = obtainB(F, u, Y)
    X = 0.5 + P * F.scale
    s.batch(X)
    i = np.argmax(a)
    x = np.clip(X[i], 0.01, 0.99)
    if s.remaining < 6 * s.n:
        raise UnreliableModel
    q = s.section(np.arange(s.n), x, s.remaining)
    q.test(x)
    q.attempt(23 * s.n, bfgs, economical=True, working_set=True)
    q.attempt(15 * s.n + 330, descend, q.x.copy(), 0.081, 8)
    q.attempt(32 * s.n, squeeze, rounds=14)
    return True
