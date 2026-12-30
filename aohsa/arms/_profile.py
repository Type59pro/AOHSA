"""Transfer a measured one-dimensional profile between independent axes.

Find an odd center and the neighboring even fold on a long section.
Estimate the residual trend from opposite flanks. Compare translations,
reflections and scales in chunks, then refine the best local matches.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from .._search import UnreliableModel
from ._scatter import sparse_frame


def template(s, D, j, nt=171, lim=0.87):
    u = D[j]
    cap = min(lim, 0.488 / max(abs(u)))
    T = np.linspace(-cap, cap, nt)
    V = s.batch(0.5 + T[:, None] * u)
    amp = np.ptp(V)
    if not np.isfinite(V).all() or amp <= 0:
        raise UnreliableModel
    interp = CubicSpline(T, V)
    step = T[1] - T[0]
    centers = np.linspace(-cap + 0.17, cap - 0.17, 750)
    h = np.linspace(0.008, 0.165, 33)

    def odd(centers):
        r = centers[:, None]
        Z = interp(r + h) + interp(r - h)
        return np.mean(abs(Z - np.median(Z, axis=1, keepdims=True)), axis=1) / amp

    score = odd(centers)
    c = centers[score.argmin()]
    c = minimize_scalar(
        lambda z: odd(np.array([z]))[0], method="bounded", bounds=(c - step, c + step)
    ).x

    def even(ends):
        offs = np.linspace(0.06, 0.88, 32) * (ends[:, None] - c)
        x = interp(ends[:, None] - offs)
        y = interp(ends[:, None] + offs)
        return np.mean(abs(x - y), axis=1) / amp

    ref = np.r_[np.linspace(-0.34, -0.088, 510), np.linspace(0.088, 0.34, 510)]
    folds = c + ref
    folds = folds[abs(c + 1.90 * ref) < cap]
    if not len(folds):
        raise UnreliableModel
    hold = []
    for sign in [-1.0, 1.0]:
        h = folds[(folds - c) * sign > 0]
        if not len(h):
            continue
        r = even(h)
        p = h[np.argmin(r)]
        p = minimize_scalar(
            lambda z: even(np.array([z]))[0],
            method="bounded",
            bounds=(p - 0.001, p + 0.001),
        ).x
        w = interp(c + (p - c) * np.linspace(0.04, 0.96, 111))
        hold.append(
            (p - c, float(even(np.array([p]))[0]), float((min(w) - np.median(V)) / amp))
        )
    best = [v for v in hold if v[1] < 0.045]
    if not best:
        best = hold
    a = min(best, key=lambda z: z[2])
    return c, a[0], min(score), a[1]


def build(s, D, lim=0.87, nt=171, L=49):
    n = s.n
    ix = np.argsort(abs(D).max(1))
    for j in ix[:3]:
        c, p, e, b = template(s, D, j, nt, lim=lim)
        side = 0.5 / max(abs(D[j]))
        if abs(c + p) < side and max(e, b) < 0.068:
            break
    else:
        raise UnreliableModel
    if abs(c + 1.95 * p) >= side:
        raise UnreliableModel
    x = np.linspace(0, 1, L)
    w = s.batch(0.5 + (c + p * x[:, None]) * D[j])
    v = w - w[0]
    if not np.isfinite(v).all() or np.ptp(v) <= 0:
        raise UnreliableModel
    f = CubicSpline(x, v)
    roots = f.derivative().roots(extrapolate=False)
    if not len(roots):
        raise UnreliableModel
    root = roots[np.argmin(f(roots))]
    beta = []
    Y = s.batch(0.5 + (c + p * (2 - x[3:-3:4, None])) * D[j])
    Q = (Y - w[3:-3:4]) / (1 - x[3:-3:4]) ** 2
    beta = np.median(Q)
    return f, root, beta


def view(f, T, a, b, coef, der=False):
    z = b[..., None] + a[..., None] * T
    x = np.abs(z)
    k = np.maximum(0, np.floor(x))
    w = np.maximum(x - 1, 0)
    y = np.where(k > 0, 1 + k - x, x)
    v = np.sign(z) * f(y) + coef * w * w
    if not der:
        return v
    g = np.where(k > 0, -1.0, 1.0) * f(y, 1) + 2 * coef * w * np.sign(z)
    return v, g


def center(X):
    return X - np.mean(X, axis=-1, keepdims=True)


def solve(
    f,
    coef,
    T,
    Y,
    root,
    da=0.057,
    db=0.019,
    K=33,
    rep=7,
    amin=2.5,
    amax=10.2,
    block=20000,
):
    Y = center(Y)
    signs = np.arange(amin, amax, da)
    aa, bb = np.meshgrid(np.r_[signs, -signs], np.arange(-4.3, 6.1, db))
    use = abs((root - bb) / aa) < 0.86
    A, B = aa[use], bb[use]
    ids = []
    for j in range(0, len(A), block):
        V = center(view(f, T, A[j : j + block], B[j : j + block], coef))
        E = np.sum(V * V, axis=1)[None, :] - 2 * Y @ V.T
        ix = np.argpartition(E, K, axis=1)[:, :K]
        ids.append(ix + j)
    ix = np.hstack(ids)
    A, B = A[ix], B[ix]
    for it in range(rep + 1):
        V, grad = view(f, T, A, B, coef, True)
        d = center(V) - Y[:, None, :]
        if it == 0:
            sel = np.argpartition(np.sum(d * d, axis=-1), K, axis=1)[:, :K]
            A, B = [np.take_along_axis(M, sel, axis=1) for M in (A, B)]
            continue
        X = center(grad * T)
        G = center(grad)
        x = (X * X).sum(-1)
        u = (X * G).sum(-1)
        g = (G * G).sum(-1)
        h = (d * X).sum(-1)
        v = (d * G).sum(-1)
        det = x * g - u * u
        A -= np.clip((h * g - u * v) / det, -0.16, 0.16)
        B -= np.clip((v * x - h * u) / det, -0.06, 0.06)
    err = np.mean(d * d, axis=-1) ** 0.5 / np.std(Y, axis=-1)[:, None]
    ix = np.argsort(err, axis=1)
    return tuple(np.take_along_axis(M, ix, axis=1) for M in (A, B, err))


def fit(s, k=14):
    n = s.n
    d = np.cos(1.719 * np.arange(n) + 0.73)
    w = s.batch(0.5 + np.arange(-2.0, 3.0)[:, None] * 7.7e-6 * d)
    if np.linalg.norm(np.diff(w, 3)) >= 0.0015 * np.linalg.norm(np.diff(w)):
        return
    key = np.arange(min(n, 8))
    X = 0.26 * s.eye[key]
    y = s.test(np.full(n, 0.5))
    y1 = s.batch(0.5 + X) - y
    y2 = s.batch(0.5 + X + np.roll(X, 1, axis=0)) - y
    if np.count_nonzero(abs(y2 - y1 - np.roll(y1, 1)) < 1.0e-10 * max(abs(y1))) < 3:
        return
    D, _ = sparse_frame(s, h=3.2e-6, num=2)
    return match(s, D, k)


def match(s, D, k=14):
    n = s.n
    f, root, coef = build(s, D, nt=135 if getattr(s, "brief_chain", False) else 171)
    t = 0.46 * (
        np.linspace(-1, 1, k) + np.random.default_rng(2608).uniform(-0.72, 0.72, k) / k
    )
    Y = s.batch(0.5 + (t[:, None] * D[:, None, :]).reshape(-1, n)).reshape(n, -1)
    if not np.isfinite(Y).all() or min(np.ptp(Y, axis=1)) <= 0:
        raise UnreliableModel
    A, B, E = solve(f, coef, t, Y, root)
    if max(E[:, 0]) > 0.12 or np.median(E[:, 0]) > 0.013:
        return
    # Compare independent samples before trusting a simultaneous update.
    ids = np.argsort(E[:, 0])[-min(5, n) :]
    probe = np.array([-0.246, 0.339])
    expected = view(f, probe, A[ids, 0], B[ids, 0], coef)
    costs = s.batch(0.5 + (probe[:, None] * D[ids, None, :]).reshape(-1, n)).reshape(
        len(ids), -1
    )
    if max(abs(np.diff(costs - expected, axis=1).ravel())) > 0.1 * np.ptp(Y):
        return
    z = 0.5 + ((root - B[:, 0]) / A[:, 0]) @ D
    if not np.isfinite(z).all() or max(abs(z - 0.5)) > 0.5:
        return
    prev = s.best
    val = s.test(z)
    for it in range(4):
        h = 1.2e-5 * 0.3**it
        a, b = s.batch(z + h * np.vstack([D, -D])).reshape(2, n)
        q = a + b - 2 * val
        if min(q) <= 0:
            break
        z = z - (0.5 * h * (a - b) / q) @ D
        val = s.test(z)
    return val < prev
