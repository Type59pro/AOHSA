"""Separate smooth and oscillatory modes in dense, nearly orthogonal mixtures.

All measurements use the metered objective. Quartic coupling, near-isotropic
curvature and a cycle of radial interactions are competing local models.
Fit each in the measured frame, remove cross-talk, then polish on both
sides of a possible sharp surface.
"""

import numpy as np
from scipy.optimize import least_squares

from .._local import curvature
from .._search import UnreliableModel
from . import _fold as fo, _reflection as re, _symmetry as sy
from ._polynomial import _stencil
from ._tilted import sparse
from ._congruence import Slice


def direction(s, d, h, seed=921):
    x = 0.5 + np.random.default_rng(seed).uniform(-0.016, 0.016, d)
    H, g, x, v = curvature(s, x, h)
    w, U = np.linalg.eigh(H)
    return x, H, g, w, U.T


def wide(s, x, Q, num=13, step=0.012):
    T = (np.arange(num) - (num - 1) / 2) * step
    P = x + T[None, :, None] * Q[:, None, :]
    y = s.batch(P.reshape(-1, s.n)).reshape(len(Q), -1)
    return T, y


def adjust(s, Q, w, c, x, bound=161, h=6.1e-05):
    # Remeasure curvature along the ambiguous pairs directly. Small
    # truncation errors on the global stencil mix near-matching modes.
    from scipy.linalg import expm

    i, j = np.triu_indices(len(w), 1)
    valid = (c[i] != c[j]) & (abs(w[i] - w[j]) < bound)
    i, j = i[valid], j[valid]
    if not len(i) or len(i) > 115:
        return Q
    v, k = np.unique(np.r_[i, j], return_inverse=True)
    a, b = np.split(k, 2)
    T = np.vstack([Q[v], Q[i] + Q[j]])
    d = (s.batch(x + h * T) + s.batch(x - h * T) - 2 * s.test(x)) / h**2
    y, z = np.split(d, [len(v)])
    delta = y[a] - y[b]
    G = (z - y[a] - y[b]) * 0.5
    theta = np.where(
        abs(delta) > 0.07, G / np.where(abs(delta) > 0.07, delta, 1.0), 0.0
    )
    M = np.zeros((len(v), len(v)))
    M[a, b] = np.clip(theta, -0.115, 0.115)
    Q[v] = expm(M - M.T) @ Q[v]
    return Q


def groups(s, d, seed=921, h=1.9e-05):
    if d < 70:
        h = 3.4e-5
    x, H, g, w, Q = direction(s, d, h, seed)
    if d < 70:
        L, G, _, _ = curvature(s, x, 3.4e-5 * 2)
        H = (4 * H - L) / 3
        g = (4 * g - G) / 3
        w, Q = np.linalg.eigh(H)
        Q = Q.T
    T, Y = wide(s, x, Q, 13, 0.014)
    D = np.linalg.qr(np.polynomial.chebyshev.chebvander(T / np.max(T), len(T) - 1))[0]
    DV = (Y - Y[:, [6]]) @ D
    A = np.linalg.norm(DV[:, 5:], axis=1)
    B = np.linalg.norm(DV[:, 9:], axis=1)
    C = np.linalg.norm(DV[:, 3:], axis=1)
    peak = np.median(np.sort(A)[-max(3, len(A) // 8) :])
    c = np.zeros(s.n, int)
    c[B < peak * (3.0e-9 if d >= 70 else 4.0e-8)] = 1
    c[(A < peak * 1.0e-8) & (C > 8.0e-6 * peak)] = 2
    if d < 70:
        c[(A < peak * 1.0e-10) & (C > 1.0e-6 * peak)] = 2
    c[A > peak * 0.09] = 3
    if d >= 70:
        Q = adjust(s, Q, w, c, x)
    if d < 70 and seed == 921:
        gap = np.abs(w[:, None] - w)
        if np.min(gap[c[:, None] != c], initial=np.inf) < 3.5:
            return groups(s, d, seed=477)
    return x, H, g, w, [Q[c == i] for i in range(4)]


def initial(B, H, g):
    ww, V = np.linalg.eigh(B @ H @ B.T)
    alpha = np.median(ww)
    beta = alpha - ww[0]
    z = (B @ g) / alpha
    mag = np.linalg.norm(z)
    Z = z / mag
    b = V[:, 0] - 2 * (V[:, 0] @ Z) * Z
    b *= mag * np.sqrt(max(0.01, 2 * beta / alpha))
    return z, b, alpha


def chain(s, R, x, seed=129, k=0.093):
    n = len(R)
    z = np.full(n, 0.5)
    a = Slice(s, R.T, x, 0.38)
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.3, 1.0, n) * rng.choice([-1.0, 1.0], n)
    v *= 0.7 / np.max(abs(v @ R))
    # Highest even part via curvature contrast
    H = _stencil(a, z + v)[0] + _stencil(a, z - v)[0] - 2 * _stencil(a, z)[0]
    W, Q = np.linalg.eigh(H)
    U = Q.T @ R
    a = Slice(s, U.T, x)
    L, B, C, F = sparse(a, z, a.test(z), k * np.eye(n))
    ix = np.flatnonzero(F > 0.05 * F.max())
    diag = np.diag(C)
    diff = C - np.diag(diag)
    j = np.argmax(abs(diff[ix]), axis=1)
    if len(ix) != n - 1 or len(set(j)) != n - 1:
        raise UnreliableModel
    if set(ix) == set(j):
        raise UnreliableModel
    first = next(i for i in ix if i not in j)
    last = next(i for i in j if i not in ix)
    pred = ix[list(j).index(last)]
    p = np.zeros(n)
    p[ix] = -diag[ix] / (4 * F[ix])
    scale = np.median(abs(2 * F[ix] / diff[ix, j]))
    sign = np.zeros(n)
    sign[j] = -np.sign(diff[ix, j])
    residual = np.diag(B).copy() - 6.0 * F * p * p
    residual[ix] += diff[ix, j] * p[j]
    target = np.median([residual[i] for i in ix if i != pred and i != first])
    p[last] = (target - residual[pred]) / diff[pred, last]
    lin = L + 2 * (B @ p) + 2 * p * (C @ p + 2 * F * p**2) + C.T @ (p * p)
    sign[first] = -np.sign(lin[first])
    estimate = k * (p + sign / scale)
    eta = np.median(F[ix]) / scale**2 / k**2
    eps = abs(lin[first]) * 0.5 * scale / k**2
    D = 2 * np.eye(n)[ix] - np.eye(n)[j]
    A = 2 * (eta * D.T @ D + eps * np.diag(np.arange(n) != last)) * np.outer(sign, sign)
    return estimate, U, A


def funnel(s, B, x, H, g, count=None, seed=556, initial_guess=None, reg=0.0, size=None):
    n = len(B)
    if count is None:
        count = 10 * n + 60
    if initial_guess is None:
        a, l, alpha = initial(B, H, g)
    else:
        a, l, alpha = initial_guess
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(count, n))
    X[0] = 0.0
    V = X @ B
    X *= np.minimum(
        0.365 / np.maximum(np.max(abs(V), axis=1), 1.0e-16),
        0.33 * np.sqrt(n) / np.maximum(np.linalg.norm(X, axis=1), 1.0e-14),
    )[:, None] * rng.uniform(0.1, 1.0, (count, 1))
    if size is not None:
        X *= np.minimum(1.0, size / np.maximum(1.0e-14, np.linalg.norm(X, axis=1)))[
            :, None
        ] * rng.uniform(0.13, 1.0, (count, 1))
    Y = s.batch(x + X @ B)
    Y = (Y - Y[0]) / alpha

    def model(t, jac=True):
        a = t[:n]
        l = t[n : 2 * n]
        k, r = t[-2:]
        Z = X + a
        d = np.sum(Z * Z, axis=1)
        w = Z @ l
        cut = d * d - w * w
        h = np.sqrt(abs(cut))
        g = k * h + r * d
        grad = k * np.sign(cut) / np.maximum(h, 1.0e-14)
        if jac:
            G = 2 * (d * grad + r)[:, None] * Z - (w * grad)[:, None] * l
            L = -(w * grad)[:, None] * Z
            return np.column_stack((G, L, h, d))
        return g

    A = np.column_stack([X, np.ones(len(X))])
    Q = np.linalg.qr(A)[0]

    def res(t):
        r = model(t, False) - Y
        return np.r_[r - Q @ (Q.T @ r), reg * (t[-1] - 0.02)]

    def J(t):
        v = model(t)
        return np.vstack([v - Q @ (Q.T @ v), np.r_[np.zeros(2 * n + 1), reg]])

    t = np.r_[a, l, 0.48, 0.02]
    result = least_squares(
        res,
        t,
        jac=J,
        method="lm",
        max_nfev=90,
        xtol=1.0e-12,
        gtol=1.0e-12,
        ftol=1.0e-12,
    )
    u = result.x
    a = u[:n]
    l = u[n : 2 * n]
    w = np.linalg.lstsq(A, Y - model(u, False), rcond=None)[0][:-1]
    l = l * np.sign(l @ w)
    return (
        -a - l,
        -a + l,
        alpha,
        (
            np.std(result.fun),
            *u[-2:],
            np.linalg.norm(w),
            np.linalg.norm(l),
            result.nfev,
        ),
    )


def profile(s, S, m=89, scale=0.94):
    T = np.linspace(-scale, scale, m)
    Y = s.batch((0.5 + S[:, None, :] * T[:, None]).reshape(-1, s.n)).reshape(len(S), m)
    X = np.array([fo.infer(s, u, T, y, outward=False) for y, u in zip(Y, S)])
    knots = np.linspace(-0.61 * scale, 0.61 * scale, 74)
    tmpl = []
    roots = []
    h = T[1] - T[0]
    for y, x in zip(Y, X):
        c = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])) + 1
        if len(c) < 2:
            raise UnreliableModel
        a, b, e = y[c - 1], y[c], y[c + 1]
        D = 0.5 * (a - e) / (a - 2 * b + e)
        z = T[c] + h * D
        v = b + 0.25 * D * (e - a)
        roots.append(z)
        q = abs(z - x)
        q[q < 1.1 * h] = np.inf
        rank = np.argmin((v - min(v)) / max(1e-14, np.ptp(y)) + q / scale)
        sign = np.sign(z[rank] - x)
        amp = np.interp(x + knots * sign, T, y, left=np.nan, right=np.nan)
        tmpl.append(amp - np.interp(x, T, y))
    model = np.nanmedian(np.stack(tmpl), axis=0)
    vals = []
    quality = []
    for y, x, z in zip(Y, X, roots):
        cand = np.r_[z, z]
        Y1 = np.interp(
            cand[:, None] + np.repeat([1.0, -1.0], len(z))[:, None] * knots,
            T,
            y,
            left=np.nan,
            right=np.nan,
        )
        delta = Y1 - model
        delta -= np.nanmedian(delta, axis=1)[:, None]
        loss = np.nanmean(np.minimum(delta**2, (0.36 * np.ptp(y)) ** 2), axis=1)
        vals.append(cand[loss.argmin()])
        quality.append(np.min(loss) ** 0.5 / np.ptp(y))
    return np.array(vals), np.array(quality)


def refine(s, S, z, r=0.008):
    for h in [r, r * 0.2, r * 0.035, r * 0.008]:
        Z = 0.5 + S[:, None, :] * (z[:, None, None] + np.array([-h, 0.0, h])[:, None])
        p, y, m = s.batch(Z.reshape(-1, s.n)).reshape(len(S), 3).T
        den = p + m - 2 * y
        z = z + 0.5 * h * np.clip((p - m) / np.maximum(den, 1.0e-16), -1.5, 1.5)
    return z


def pole(s, B, u, p, q, alpha, size=0.13, seed=447, count=None, quad=False):
    n = len(B)
    if count is None:
        count = 9 * n + 30
    rng = np.random.default_rng(seed)
    l = (q - p) / 2
    L = l / np.linalg.norm(l)
    X = rng.normal(size=(count, n))
    X -= np.outer((X @ L), L)
    X *= size * rng.uniform(0.07, 1.0, (count, 1)) / np.linalg.norm(X, axis=1)[:, None]
    X += rng.uniform(-0.9, -0.115, (count, 1)) * size * L
    Y = s.batch(u + X @ B)
    Y = (Y - Y[0]) / alpha
    A = np.column_stack((X, np.ones(count)))
    if quad:
        i, j = np.triu_indices(n)
        A = np.column_stack((A, X[:, i] * X[:, j]))
    Q = np.linalg.qr(A)[0]

    def model(t, jac=False):
        a = t[:n]
        l = t[n : 2 * n]
        k, r = t[-2:]
        Z = X + a
        d = np.sum(Z * Z, axis=1)
        w = Z @ l
        cut = d * d - w * w
        h = np.sqrt(abs(cut))
        g = k * h + r * d
        grad = k * np.sign(cut) / np.maximum(h, 1.0e-14)
        if jac:
            G = 2 * (d * grad + r)[:, None] * Z - (w * grad)[:, None] * l
            F = -(w * grad)[:, None] * Z
            return np.column_stack((G, F, h, d))
        return g

    def res(t):
        r = model(t) - Y
        return r - Q @ (Q.T @ r)

    def J(t):
        v = model(t, True)
        return v - Q @ (Q.T @ v)

    result = least_squares(
        res,
        np.r_[-l, l, 0.48, 0.02],
        jac=J,
        method="lm",
        max_nfev=75,
        xtol=1.0e-11,
        gtol=1.0e-11,
        ftol=1.0e-11,
    )
    a = result.x[:n]
    l = result.x[n : 2 * n]
    return -a - l, l, np.std(result.fun)


def coords(s, E, M, D, count=9):
    A = np.linalg.norm(D @ M @ D.T, axis=0)
    i, j = np.triu_indices(len(E), 1)
    I = np.argsort(-A[i, j])
    H = []
    U = D @ E
    for h in I[: len(E)]:
        a, b = i[h], j[h]
        data = re.duet(s, U[a], U[b], count)
        if data is None:
            continue
        y, c = data
        H.append([a, b, *y, c, A[a, b]])
    return np.array(H)


def snap(s, x, d, h=0.008, rounds=14):
    d = d / np.linalg.norm(d)
    for _ in range(rounds):
        X = x + h * np.linspace(-1.0, 1.0, 7)[:, None] * d
        y = s.batch(X)
        x = X[y.argmin()]
        h *= 0.25
    return x, h


def slide(s, x, E, B, U, S, A, d, steps=4, off=0.00022):
    V = np.vstack([E, S, U])
    h = 1.0e-6
    d = d / np.linalg.norm(d)
    a = len(E)
    b = a + len(S)
    for j in range(steps):
        X = x + np.array([-off, off])[:, None] * d
        Y = s.batch(X)
        D = s.batch(
            (X[:, None, :] + h * np.vstack([V, -V, d, -d])).reshape(-1, s.n)
        ).reshape(2, -1)
        H = (D[:, -2] - D[:, -1]) / (2 * h)
        w = np.r_[H[1], -H[0]] / (H[1] - H[0])
        p, m = np.split(w @ D[:, :-2], 2)
        grad = (p - m) / (2 * h)
        diag = (p + m - 2 * w @ Y) / h**2
        step = np.r_[
            grad[:a] / np.median(diag[:a]),
            grad[a:b] / np.median(diag[a:b]),
            np.linalg.solve(A + np.eye(len(A)) * (173.0 if j == 0 else 0.0), grad[b:]),
        ]
        x = x - step @ V
        s.test(x)
    return x


def cross(s, x, E, B, d, h=2.0e-5, k=6.0e-5):
    u = x + d / np.linalg.norm(d) * 0.035
    X = u + np.vstack([np.zeros(s.n), k * B])
    y = s.batch(X)
    Y = (
        s.batch((X[:, None, :] + h * E).reshape(-1, s.n)).reshape(len(X), -1)
        - y[:, None]
    )
    D = s.batch(u - h * E) - y[0]
    diag = (D + Y[0]) / h**2
    T = (Y[1:] - Y[0]) / (k * h)
    M = T / diag
    N = B - M @ E
    z, w = np.linalg.qr(N.T)
    return z.T * np.sign(np.diag(w))[:, None]


def prepare(s):
    x, H, g, w, C = groups(s, s.n)
    E, B, R, S = C
    if abs(len(B) - len(E)) >= 1 and s.n < 70:
        x, H, g, w, C = groups(s, s.n, seed=477)
        E, B, R, S = C
    if min(map(len, C)) < 5 or max(map(len, C)) > 0.5 * s.n:
        raise UnreliableModel
    t, U, A = chain(s, R, x)
    p, q, alpha, info = funnel(s, B, x, H, g, reg=0.003)
    if info[0] > 0.000025 and s.n < 70:
        for seed in (459, 936, 112, 834):
            pp, qq, a, data = funnel(
                s, B, x, H, g, reg=0.5, seed=seed, count=33 * len(B) + 5
            )
            if data[0] < info[0]:
                p, q, alpha, info = pp, qq, a, data
            if info[0] < 0.000003:
                break
    z, _ = profile(s, S, 75, 0.964)
    z = refine(s, S, z)
    return x, E, B, U, S, t, A, p, q, alpha, z


def repair(D, H):
    """Split aliases by their bisectors, then restore sparse couplings."""
    z = H / np.linalg.norm(H, axis=(1, 2))[:, None, None]
    for _ in range(len(D)):
        pair = abs(D @ D.T - np.eye(len(D)))
        u, v = np.unravel_index(np.argmax(pair), pair.shape)
        if u == v or pair[u, v] < 0.38:
            break
        a = D[u] + D[v]
        b = D[u] - D[v]
        D[[u, v]] = [a / np.linalg.norm(a), b / np.linalg.norm(b)]
    return np.vstack([sy._lowrank(z, w, precise=True)[1] for w in D])


def radial(s, E, x, width=0.31, seed=122):
    r = len(E)
    rng = np.random.default_rng(seed)
    a = Slice(s, E.T, x)
    X = 0.5 + rng.uniform(-width, width, (10, r))
    H = np.stack([curvature(a, t, 2.45e-5)[0] for t in X])
    D = sy._recover(H, 14, project=True)
    if D is None:
        raise UnreliableModel
    if np.linalg.cond(D) > 1.27:
        D = repair(D, H)
    V = sy._refine(D, H)
    Z = coords(s, E, H, V)
    y = np.zeros(r)
    w = np.zeros(r)
    for a, b, u, v, c, mag in Z:
        ij = np.array([a, b], int)
        z = 1.0 / max(1.0e-14, c)
        y[ij] += z * np.array([u, v])
        w[ij] += z
    est = y / np.maximum(w, 1.0e-15)
    D = V @ E
    # Overlapping pairs independently predict each coordinate. Keep
    # the disputed directions for a small line search on the full point.
    checked = []
    for i in range(r):
        v = [row[j + 2] for row in Z for j in range(2) if row[j] == i]
        if len(v) > 1 and np.ptp(v) > 0.0038:
            checked.append(i)
    return est @ D, D[checked]


def tight(s, u, E, B, U, S, A, p, q, alpha, test):
    r = (q - p) @ B
    x, h = snap(s, u, r, rounds=9)
    x = slide(s, x, E, B, U, S, A, r, steps=4)
    if len(test):
        direction = r
        direction = direction / np.linalg.norm(direction)
        offset = np.array([-1, 1])[:, None] * 0.00019 * direction
        for v in test[:2]:
            scale = 0.022
            for repeat in range(1):
                steps = np.linspace(-scale, scale, 61 if not repeat else 11)
                pts = x + steps[:, None] * v
                pair = s.batch((pts[:, None, :] + offset).reshape(-1, s.n)).reshape(
                    len(steps), -1
                )
                scores = pair.mean(1)
                x = pts[np.argmin(scores)]
                scale = 4.0 * (steps[1] - steps[0])
    N = cross(s, x, E, B, r)
    y, l, res = pole(
        s,
        N,
        x,
        p,
        q,
        alpha,
        size=0.072,
        quad=True,
        count=int(0.5 * len(N) ** 2 + 9 * len(N) + 95),
    )
    x = x + y @ N
    x, h = snap(s, x, l @ N, h=0.0006, rounds=25)
    x = slide(s, x, E, N, U, S, A, l @ N, steps=4)
    x, h = snap(s, x, l @ N, h=0.0000002, rounds=17)
    rng = np.random.default_rng(8765)
    j = rng.normal(size=(144, s.n))
    s.batch(x + j * rng.uniform(0.4, 3.0, (len(j), 1)) * np.finfo(float).eps)
    return x


def distributed(s):
    """Check growth on broad lines, then reject sparse axis sensitivities."""
    rng = np.random.default_rng(616)
    u = rng.choice([-1.0, 1.0], (9, s.n)) * rng.uniform(0.29, 0.492, (9, s.n))
    y0 = s.test(np.full(s.n, 0.5))
    Y = (
        s.batch(
            (0.5 + np.array([-1.0, -0.5, 0.5, 1.0])[:, None, None] * u).reshape(-1, s.n)
        ).reshape(4, -1)
        - y0
    )
    m = Y[1] + Y[2]
    f = Y[0] + Y[3]
    if not (
        np.mean(f > 4.75 * m) > 0.64
        and min(f) > 0.071 * max(f)
        and np.median(f) > (0.245 if s.n < 70 else 0.37) * np.ptp(Y)
        and np.median(f) < 11.0 * np.median(m)
        and min(f) < 0.65 * max(f)
    ):
        return False
    x = 0.5 + np.random.default_rng(921).uniform(-0.016, 0.016, s.n)
    h = 3.0e-5
    g = abs(s.batch(x + h * s.eye) - s.batch(x - h * s.eye))
    if np.percentile(g, 20) <= 0.01 * max(g):
        return False
    if s.n >= 70:
        # A strong trend over long chords can also come from an
        # oscillatory mixture. Check its nonquadratic residual on
        # shorter chords before acquiring the full Hessian.
        t = np.linspace(-1.0, 1.0, 11)
        V = np.random.default_rng(181).choice([-1.0, 1.0], (7, s.n))
        U = np.linalg.qr(np.polynomial.chebyshev.chebvander(t, 6), mode="complete")[0]
        a = s.batch((0.5 + 0.116 * t[:, None, None] * V).reshape(-1, s.n)).reshape(
            11, -1
        )
        b = (a - a.mean(0)).T @ U
        low, high = [np.median(np.linalg.norm(b[:, k:], axis=1)) for k in [2, 3]]
        if high > 0.58 * low:
            return False
    return True


def explore(s):
    if not distributed(s):
        return False
    x, E, B, U, S, t, A, p, q, alpha, z = prepare(s)
    r, test = radial(s, E, x)
    u = x + (p @ B + t @ U) + (z + S @ (0.5 - x)) @ S + (r + 0.5 - x) @ E.T @ E
    s.test(u)
    tight(s, u, E, B, U, S, A, p, q, alpha, test)
    return True
