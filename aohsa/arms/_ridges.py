"""Decompose a dense quadratic trend, a periodic field and a polynomial valley.

The eigenframe of one local Hessian is useful when the component rows
are orthogonal. In a tilted frame, third differences of a succession of
Hessians cancel every quartic polynomial. The varying harmonic field
remains. Two complementary sets of search directions follow by joint
diagonalization and a linear solve.
"""

import numpy as np

from .._local import curvature
from .._search import UnreliableModel
from .._structure import joint
from ._congruence import Slice
from ._polynomial import _coefficients, _stencil, offer


def enter(s):
    n = s.n
    center = np.full(n, 0.5)
    y = s.test(center)
    h = 0.002
    a, b = s.batch(center + h * np.vstack([s.eye, -s.eye])).reshape(2, n)
    g = (a - b) / (2 * h)
    d = g / np.linalg.norm(g)
    t = 0.19
    z = s.batch(center + t * np.array([-1.0, 1.0])[:, None] * d)
    k = (z.sum() - 2 * y) / t**2
    if k <= 0:
        raise UnreliableModel
    x = center - g / k
    for it in range(8):
        if max(abs(x - 0.5)) < 0.39:
            break
        x = np.clip(x, 0.18, 0.82)
        value = s.test(x)
        v = s.batch(x + h * s.eye)
        x = x - ((v - value) - 0.5 * (a + b - 2 * y)) / (h * k)
    if max(abs(x - 0.5)) >= 0.485:
        raise UnreliableModel
    return x, k


def coarse(s, h=3.8e-5):
    x, _ = enter(s)
    H, g, x, _ = curvature(s, x, h)
    A, B = np.linalg.eigh(H)
    I = A > 0.055 * A.max()
    Q, U = B[:, I].T, B[:, ~I].T
    center = x - ((Q @ g) / A[I]) @ Q
    return center, A[I], Q, U, H, g


def contrasts(s, x, U, h=0.000135, seed=352):
    # Two independent directions reduce the risk that a periodic
    # component is effectively constant along the sampled chord.
    # Reject stencils that contain a switch between two basins.
    rng = np.random.default_rng(seed)
    n = len(U)
    z = np.full(n, 0.5)
    D = []
    L = []
    F = None
    for i in range(2):
        for _ in range(5):
            d = rng.normal(size=n)
            d *= 0.00876 / np.std(d)
            d = d @ U
            d *= min(
                1.0, 0.39 * np.min(np.minimum(x, 1 - x) / np.maximum(1.0e-14, abs(d)))
            )
            X = x + np.array([-2.0, -1.0, 1.0, 2.0])[:, None] * d
            A = rng.normal(size=(3, n)) @ U
            T = np.arange(-2.0, 3.0)
            V = s.batch(
                (
                    X[:, None, None, :]
                    + h * T[None, None, :, None] * A[None, :, None, :]
                ).reshape(-1, s.n)
            ).reshape(4, len(A), -1)
            if np.max(abs(np.diff(V, n=4, axis=2))) < 0.027 * np.max(
                abs(np.diff(V, n=2, axis=2))
            ):
                break
        M = []
        for y in X:
            f = Slice(s, U.T, y)
            H = curvature(f, z, h)[0]
            B = curvature(f, z, 2 * h)[0]
            M.append((4 * H - B) / 3)
        L.extend(M)
        a, b, c, d = M
        D.append(d - a - 2 * (c - b))
        E = 4 * (b + c) - a - d
        if F is not None:
            D.append((E - F) * 0.5)
        else:
            F = E
    return np.array(L), np.array(D)


def slant(s, x, U):
    L, D = contrasts(s, x, U)
    p = len(U)
    _a, e, V = np.linalg.svd(D.reshape(-1, p), full_matrices=False)
    ratio = e[:-1] / np.maximum(1.0e-9, e[1:])
    k = np.argmax(ratio) + 1
    if (
        k + 1 < len(e)
        and ratio[k] > 30
        and e[k] > 1.0e-6 * e[0]
        and s.remaining > 8 * p * p + 2500
    ):
        # One almost silent mode can look like a separate gap. Add
        # fresh chords to distinguish a displaced node from noise.
        L1, D1 = contrasts(s, x, U, seed=2853)
        L = np.vstack([L, L1])
        D = np.vstack([D, D1])
        _a, e, V = np.linalg.svd(D.reshape(-1, p), full_matrices=False)
        ratio = e[:-1] / np.maximum(1.0e-9, e[1:])
        k = np.argmax(ratio) + 1
    if k < 2 or k > p - 2 or ratio[k - 1] < 16:
        raise UnreliableModel
    P = V[:k]
    R = V[k:]
    W = joint(P @ D @ P.T, tolerance=0.02)
    rows = np.linalg.solve(W.T, P)
    T = (R @ L).reshape(-1, p)
    _, e, A = np.linalg.svd(T, full_matrices=False)
    Z = np.linalg.solve(A[-k:] @ rows.T, A[-k:])
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Z = Z @ U
    R = R @ U
    t = 0.00355 * np.arange(-9.0, 10.0)
    Y = s.batch((x + t[:, None, None] * Z).reshape(-1, s.n)).reshape(len(t), -1)
    return R, Z, Y, t


def shiftwave(Y, t):
    M = Y.T
    h = t[1] - t[0]
    W = np.diff(M, n=3, axis=1)
    L = W[:, 1:-1]
    B = 0.5 * (W[:, :-2] + W[:, 2:])
    c = np.sum(L * B, axis=1) / np.sum(L * L, axis=1)
    freq = np.arccos(np.median(c)) / h
    D = np.stack(
        [np.ones(len(t)), t, t * t, np.cos(t * freq), np.sin(t * freq)], axis=1
    )
    P = np.linalg.lstsq(D, Y - Y.mean(axis=0), rcond=None)[0]
    center = -0.5 * P[1] / P[2]
    phase = np.arctan2(-P[4], -P[3])
    x = (phase + 2 * np.pi * np.rint((center * freq - phase) / (2 * np.pi))) / freq
    return x, center, freq


def modelq(Y, t, w=None):
    if w is None:
        _, _, w = shiftwave(Y, t)
    D = np.stack([np.ones(len(t)), t, t * t, np.cos(t * w), np.sin(t * w)], axis=1)
    _h, g, h2, A, B = np.linalg.lstsq(D, Y - Y.mean(axis=0), rcond=None)[0]
    c = np.median(h2)
    r = -0.5 * g / c
    phase = np.arctan2(-B, -A)
    z = (phase + 2 * np.pi * np.rint((r * w - phase) / (2 * np.pi))) / w
    return z, r, w, c, g, A, B


def findcross(s, x, Z, Y, t, cap=350, seed=622, wide=False):
    original = Y
    z, r, w, c, g, _A, _B = modelq(Y, t)
    period = 2 * np.pi / w
    if np.median(np.abs(z - r)) < 0.013 * period:
        return z
    rng = np.random.default_rng(seed)
    m = len(Z)
    org = s.test(x)
    S = []
    for j in range(6 if wide else 5):
        n = cap
        if wide:
            v = rng.uniform(-1.0, 1.0, (n, len(x)))
            V = (v @ Z.T) * (0.19 + 0.08 * j)
            V += rng.uniform(-0.67, 0.23, (n, 1)) * r
        elif j in [0, 1, 2]:
            D = rng.normal(size=(n, m))
            D /= (np.linalg.norm(D, axis=1) / np.sqrt(m))[:, None]
            margin = x - 0.5 + r @ Z
            bias = (np.clip(margin, -0.31, 0.31) - margin) @ Z.T
            V = r + D * (0.091 + j * 0.038) + bias * (j * 0.5)
        elif j == 3:
            v = rng.uniform(-1.0, 1.0, (n, len(x)))
            V = (v @ Z.T) * 0.29 + r * rng.uniform(-0.52, 0.43, (n, 1))
        else:
            V = r + rng.choice([-1.0, 1.0], (n, m)) * 0.122
        T = V @ Z
        h = 0.96 / np.maximum(
            1.0, np.max(np.where(T > 0, T / (1.0 - x), -T / x), axis=1)
        )
        V = np.round(h[:, None] * V / period) * period
        delta = np.max(abs(x - 0.5 + V @ Z), axis=1)
        S.extend(V[delta < 0.487])
    if not S:
        raise UnreliableModel
    D = np.array(S)
    use = rng.permutation(len(D))[:cap]
    D = D[use]
    pred = c * (D * D).sum(1) + D @ g
    resid = s.batch(x + D @ Z) - org - pred
    for i in np.argsort(resid)[:10]:
        if resid[i] > -0.00012 * c * len(Z):
            break
        b = x + D[i] @ Z
        h = min(0.00537, 0.15 * min(1.0 - max(b), min(b)) / np.max(abs(Z)))
        u = h * np.arange(-5.0, 6.0)
        Y = s.batch((b + u[:, None, None] * Z).reshape(-1, s.n)).reshape(len(u), m)
        a, r1, _, f, _, _, _ = modelq(Y, u, w)
        if f > c * 1.04 and np.median(abs(a - r1)) < 0.05 * period:
            return D[i] + a
    if not wide and s.remaining > 800 + 4 * len(Z) ** 2:
        return findcross(s, x, Z, original, t, 512, seed, True)
    return z


def common(s, x, Z, Y, t):
    W = np.diff(Y, n=3, axis=0)
    L = W[1:-1]
    B = 0.5 * (W[:-2] + W[2:])
    c = np.sum(L * B, axis=0) / np.sum(L * L, axis=0)
    freq = np.arccos(c) / (t[1] - t[0])
    if not np.all(np.isfinite(freq)) or min(freq) < 12.0:
        raise UnreliableModel
    w = np.median(freq)
    Z = Z * (w / freq)[:, None]
    t = (1.42 / w) * np.arange(-7.0, 8.0)
    Y = s.batch((x + t[:, None, None] * Z).reshape(-1, s.n)).reshape(len(t), -1)
    return Z, Y, t


def valley(s, U, x, cap=0.28, *, details=False):
    low = np.min(np.minimum(x, 1.0 - x))
    if low < 0.015:
        raise UnreliableModel
    k = min(cap, 1.12 * low)
    f = Slice(s, U.T, x, k)
    n = f.n
    z = np.full(n, 0.5)
    y = f.test(z)
    D = np.stack([np.cos(1.9 * np.arange(n) + 0.5), np.sin(2.4 * np.arange(n) + 0.2)])
    A = _stencil(f, z)[0]
    H = []
    for j, d in enumerate(D):
        step = 0.29 * d
        step *= min(1.0, 0.57 * low / (k * np.max(abs(step @ U))))
        H.append(_stencil(f, z + step)[0] + _stencil(f, z - step)[0] - 2 * A)
    a, V = np.linalg.eigh(H[0] + H[1])
    use = a > 1.0e-6 * a.max()
    W = V[:, use] / np.sqrt(a[use])
    _, B = np.linalg.eigh(W.T @ H[0] @ W)
    F = W @ B
    V[:, use] = F / np.linalg.norm(F, axis=0)
    h = 0.22
    if details:
        from ._tilted import sparse

        co = sparse(f, z, y, h * V.T)
    else:
        co = _coefficients(f, z, y, h * V.T)
    scores = []

    def record(u):
        v = f.call(u)
        scores.append((v, u.copy()))
        return v

    f.test = record
    offer(f, V, y, h, co, 10.0 * max(abs(co[0])), [])
    best = k * (min(scores, key=lambda t: t[0])[1] - 0.5)
    # A partial displacement may hit a box face before the other blocks
    # move. Avoid comparing clipped costs when ranking provisional roots.
    if not details and any(
        np.max(abs(x - 0.5 + k * (u - 0.5) @ U)) > 0.5 for _, u in scores
    ):
        linear, square, cubic, fourth = co

        def prediction(b):
            z = np.linalg.solve(V, b / (k * h))
            zz = z * z
            return linear @ z + z @ square @ z + zz @ (cubic @ z + fourth * zz)

        for _, u in scores:
            alt = k * (u - 0.5)
            if np.max(abs(x - 0.5 + alt @ U)) < 0.84 and prediction(alt) < prediction(
                best
            ):
                best = alt
    return (best, V, k * h, co) if details else best


def diffmat(s, x, V, h, second=False):
    p, q = s.batch(x + h * np.vstack([V, -V])).reshape(2, -1)
    g = (p - q) / (2 * h)
    if not second:
        return g
    return g, (p + q - 2 * s.test(x)) / h**2


def tune(s, y, k, Q, R, Z, rounds=3):
    x = y.copy()
    for i in range(rounds):
        h = 0.000017
        op = s.test(x)
        for j in range(3 if i == 0 else 2):
            g, w = diffmat(s, x, Z, 1.4e-5, True)
            step = -g / np.maximum(w, 1.0e-3 * np.max(w))
            if max(abs(step)) > 0.005:
                step = np.clip(step, -0.004, 0.004)
            x = x + step @ Z
        x = x - (diffmat(s, x, Q, 2.0e-7) / k) @ Q
        s.test(x)
        if i == 0 or (i <= 1 and len(R) < 18):
            F = Slice(s, R.T, x)
            H, g, _, _v = curvature(F, np.full(len(R), 0.5), h)
        else:
            g = diffmat(s, x, R, 1.3e-6)
        step = np.linalg.solve(H, g)
        if max(abs(step)) > 0.1:
            break
        x = x - step @ R
        b = s.test(x)
        if b > op + 1.0e-7:
            break
    return x


def orthogonal(s, center, U):
    t = 0.00565 * np.arange(-7.0, 8.0)
    Y = s.batch((center + t[:, None, None] * U).reshape(-1, s.n)).reshape(len(t), -1)
    W = np.diff(Y, n=5, axis=0)
    strength = np.max(abs(W), axis=0)
    i = np.argsort(strength)
    j = (
        np.argmax(
            strength[i[1:]] / np.maximum(1.0e-9 * strength.max(), strength[i[:-1]])
        )
        + 1
    )
    I, J = i[:j], i[j:]
    if len(I) < 2 or len(J) < 2 or min(strength[J]) < 100 * max(strength[I]):
        raise UnreliableModel
    return U[I], U[J], Y[:, J], t


def pilot_ridge(s, x, U):
    # High differences cancel the polynomial background.
    rng = np.random.default_rng(707)
    D = rng.normal(size=(16, len(U))) @ U
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    t = 0.0016 * np.arange(-9.0, 10.0)
    Y = s.batch((x + t[None, :, None] * D[:, None, :]).reshape(-1, s.n)).reshape(
        len(D), -1
    )
    A = np.array(
        [np.max(abs(np.diff(Y, n=p, axis=1)), axis=1) for p in (2, 3, 5, 7, 9)]
    )
    np.maximum(np.max(A, axis=0), 1.0e-24)
    ratios = np.median(A[2:] / np.maximum(A[1:-1], 1.0e-22), axis=1)
    np.linalg.norm(np.diff(Y, n=2, axis=1), axis=1)
    return np.r_[np.median(A, axis=1), ratios]


def ridges(s):
    from ._troughs import hunt

    if s.attempt(s.remaining, hunt):
        return True
    x, k, Q, U, H, _g = coarse(s)
    if not 1 <= len(Q) < s.n - 3 or len(U) < 4 or max(abs(x - 0.5)) > 0.463:
        return
    if min(k) < 0.14 * max(k) or np.max(abs(U @ H @ U.T)) > 0.0005 * max(k):
        return
    line = pilot_ridge(s, x, U)
    if np.mean(line[5:7]) < 0.0093 or (line[5] < 0.006 and line[7] > 0.046):
        from ._oblique import fitting

        return fitting(s, x, k, Q, U)
    if np.ptp(k) < 0.0001 * max(abs(k)):
        R, Z, Y, t = orthogonal(s, x, U)
    else:
        if s.remaining < 16 * len(U) ** 2 + 30 * s.n:
            return
        R, Z, Y, t = slant(s, x, U)
        # A switch between bowls can spoil a whole set of frequency
        # estimates. Test the residual after differencing out the trend.
        W = np.diff(Y, n=3, axis=0)
        L = W[1:-1]
        B = 0.5 * (W[:-2] + W[2:])
        c = (L * B).sum(0) / (L * L).sum(0)
        mismatch = np.linalg.norm(B - L * c, axis=0) / np.linalg.norm(L, axis=0)
        if np.median(mismatch) > 0.00014:
            v = np.random.default_rng(5).uniform(-0.06, 0.06, len(Z)) @ Z
            if max(abs(x - 0.5 + v)) < 0.42:
                x = x + v
                Y = s.batch((x + t[:, None, None] * Z).reshape(-1, s.n)).reshape(
                    len(t), -1
                )
        Z, Y, t = common(s, x, Z, Y, t)
    r = findcross(s, x, Z, Y, t, cap=490)
    b = valley(s, R, x)
    y = x + b @ R + r @ Z
    if max(abs(y - 0.5)) > 0.499:
        return
    s.test(y)
    tune(s, y, k, Q, R, Z, 4)
    return True


def explore(s):
    if not getattr(s, "stiff_chord", False) or s.remaining < max(140 * s.n, 2 * s.n**2):
        return
    with s.stage("components"), s.numerics():
        found = s.attempt(s.remaining - 40, ridges)
    if found:
        s.population.admit(s)
    return found
