"""Explore a family of basins around a measured central cusp."""

from types import SimpleNamespace
import numpy as np
from .._local import bfgs
from .._search import UnreliableModel
from . import _lift as li
from . import _steep as st
from ._lift import plane, newstep, refine, root
from ._steep import transverse
from ._mixture import prepared, pack, unpack, resp, loadinfo


def bracket(s, seed=3920, turns=4, h=0.0012, order=7, width=321):
    rng = np.random.default_rng(seed)
    T = (np.arange(width) - width // 2) * h
    for it in range(turns):
        v = rng.uniform(-1, 1, s.n)
        v /= np.max(abs(v))
        a = (
            rng.uniform(-0.016, 0.016, s.n)
            if it % 2 == 0
            else rng.uniform(-0.115, 0.115, s.n)
        )
        X = 0.5 + a + T[:, None] * v
        y = s.batch(X)
        if not np.all(np.isfinite(y)):
            continue
        m = order // 2
        div = [1, 2, 6, 20, 70, 252, 924][m]
        z = abs(np.diff(y, order)) / div
        peaks = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] > z[2:])) + 1
        base = max(1.0e-13 * np.ptp(y), 2.0 * np.median(z))
        for k in peaks[np.argsort(-z[peaks])[:12]]:
            if z[k] < base:
                break
            t = T[k + m] + h / 2
            w = h
            for _ in range(9):
                w *= 0.18
                a1 = t + w * np.arange(-7.0, 8.0)
                ya = s.batch(0.5 + a + a1[:, None] * v)
                dy = abs(np.diff(ya, 5)) / 6.0
                j = np.argmax(dy)
                if dy[j] < 0.12 * z[k]:
                    break
                t = (a1[j + 2] + a1[j + 3]) / 2
            else:
                p, q = a1[j + 2], a1[j + 3]
                lo, hi = ya[j + 2], ya[j + 3]
                for _ in range(19):
                    t = (p + q) * 0.5
                    cost = s.test(0.5 + a + t * v)
                    if abs(cost - lo) > abs(cost - hi):
                        q, hi = t, cost
                    else:
                        p, lo = t, cost
                if abs(hi - lo) > 0.06 * z[k]:
                    return 0.5 + a + t * v, v, np.array([lo, hi])


def frame(s, p, v, values):
    from scipy.linalg import null_space
    from ._sheet import binary, Sheet

    mag = abs(values[1] - values[0])
    base = p + 3.0e-7 * s.eye
    dy = s.batch(base + 6.0e-13 * v) - s.batch(base - 6.0e-13 * v)
    active = abs(dy) < 0.48 * mag
    if not active.any():
        return
    I = s.eye[active]
    for delta, span in [(2.0e-9, 2.0), (2.0e-10, 3.0), (3.0e-11, 9.0), (3.0e-12, 32.0)]:
        t = s.attempt(s.remaining, binary, p + delta * I, v, span * delta, 20, mag)
        if t is not None:
            break
    if t is None:
        return
    axis = ((p + delta * I - t) @ v) / (v @ v * delta)
    axis /= np.linalg.norm(axis)
    w = axis @ I
    if abs(w @ v) < 0.001:
        return
    B = null_space(axis[None, :]).T @ I
    if len(B):
        for step, width in [(1.0e-5, 1.0e-9), (0.0009, 1.0e-10), (0.018, 3.0e-11)]:
            for factor in [1.0, 0.2, 0.04]:
                sites = p + factor * step * B
                T = s.attempt(s.remaining, binary, sites, w, width * factor, 23, mag)
                if T is not None:
                    break
            if T is None:
                return
            shift = ((sites - T) @ w) / (step * factor)
            w += shift @ B
            w /= np.linalg.norm(w)
            B = null_space(w[active][None, :]).T @ I
    offset = (p - 0.5) @ w
    if abs(offset) > 0.435:
        return
    return Sheet(s, 0.5 + offset * w, w, null_space(w[None, :]).T)


def cloud(s, g, k=3, num=440, count=8, step=0.014, rho=0.105, seed=477, basis=None):
    rng = np.random.default_rng(seed)
    g.precise = False

    def log(X, h=6.0e-13, check=False):
        v = g.value(g.c + X @ g.D, h=h, check=False)
        return np.log(np.maximum(1.0e-20, v))

    g.log = log
    W, T, G, a, v = transverse(g, count=count, step=step, rho=rho)
    if basis is not None:
        contrast = basis[0] * np.exp(-log(np.zeros((1, g.n)))[0])
        if basis[1] > 1.8 and contrast > 3.0e4 and a[0] * np.sqrt(s.n) < 63.0:
            k = 3
        elif contrast > 1.0e3:
            num = 440
    V = np.vstack([v[:k], W])
    Z = rng.normal(size=(num, len(V)))
    m = num // 2
    Z[:m] *= 0.12
    Z[np.arange(m), rng.integers(0, k, m)] += rng.choice([-1.0, 1.0], m)
    X = Z @ V
    u = np.maximum(1.0e-12, np.max(abs(X @ g.D), axis=1))
    scale = np.minimum(
        (0.48 - np.max(abs(g.c - 0.5))) / u,
        0.26 * np.sqrt(g.n) / np.linalg.norm(X, axis=1),
    )
    if s.n <= 16 and np.linalg.norm(g.c - 0.5) > 0.3:
        shift = X @ g.D
        span = np.min(
            (0.488 - np.sign(shift) * (g.c - 0.5)) / np.maximum(1.0e-15, abs(shift)),
            axis=1,
        )
        scale = np.minimum(span, 0.28 * np.sqrt(g.n) / np.linalg.norm(X, axis=1))
    X *= scale[:, None] * rng.uniform(0.12, 0.98, (num, 1))
    X = np.vstack([T, X])
    y = log(X)
    mask = np.isfinite(y) & (y > max(-26.0, np.percentile(y, 80) - 12.0))
    if mask.sum() < min(135, num // 2):
        raise UnreliableModel
    X = X[mask]
    y = y[mask]
    m = len(y) // 5
    return SimpleNamespace(
        W=W,
        T=T,
        G=G,
        a=a,
        v=v,
        D=V,
        X=X[:-m],
        y=y[:-m],
        XT=X[-m:],
        test=y[-m:],
        center=g.c,
        normal=g.u,
        directions=g.D,
        d=s.n,
        rank=k,
    )


def adjust(X, y, u, free, steps=75, rtol=2e-11):
    res, J = resp(X, u, True)
    r = res - y
    base = r @ r
    lam = 0.001
    for it in range(steps):
        if base <= len(X) * rtol**2:
            break
        J = J[:, free]
        B = J.T @ J
        grad = J.T @ r
        diag = np.maximum(B.diagonal(), 1.0e-18)
        loss = base
        for _ in range(10):
            H = B.copy()
            H.flat[:: len(B) + 1] += lam * diag + 1.0e-19
            delta = np.linalg.solve(H, grad)
            delta = delta / max(1.0, np.max(abs(delta)) / 0.45)
            new = u.copy()
            new[free] -= delta
            if max(abs(new[:-1])) > 5.2:
                lam *= 6.0
                continue
            val = resp(X, new) - y
            loss = val @ val
            if loss < base:
                gain = (base - loss) / max(1.0e-50, delta @ (2 * grad - B @ delta))
                lam = max(
                    1.0e-14,
                    lam * (0.24 if gain > 0.75 else 2.0 if gain < 0.25 else 0.7),
                )
                break
            lam *= 6.0
        if loss >= base:
            break
        u = new
        if (base - loss) < base * 1.0e-12:
            break
        base = loss
        val, J = resp(X, u, True)
        r = val - y
    return u, np.sqrt(base / len(X))


def leading(R, k, starts=4, seed=781, eq=False):
    R.rank = k
    X, y, XT, Y, V, _, scale = prepared(R)
    n = len(V)
    rng = np.random.default_rng(seed)
    off = np.linalg.norm(R.center - 0.5) / scale
    r = np.sum(X[:, :-1] ** 2, axis=1) + X[:, -1]
    B = np.column_stack([X[:, :-1], r, np.ones(len(X))])
    sub = r < np.quantile(r, 0.35)
    beta = np.linalg.lstsq(B[sub], (y - 0.5 * np.log(r + off**2))[sub], rcond=None)[0]
    direction = beta[:-2]
    length = np.linalg.norm(direction)
    v = direction / length
    a0 = max(0.15, (length - 0.85) / 2.16)
    a1 = max(0.15, a0 + beta[-2] + 0.35)
    free = np.ones((k, n + 2), bool)
    free[-1, :n] = False
    free[-1, -1] = False
    mask = np.r_[free.ravel(), True]
    best = np.inf
    answer = None
    for rep in range(starts):
        d = 1.075 if rep == 0 else rng.uniform(0.85, 1.22)
        w = np.linalg.qr(np.column_stack([v, rng.normal(size=(n, n - 1))]))[0].T[:k]
        w[0] = d * v
        w[-1] = 0
        w[1:-1] *= rng.choice([-1, 1], (k - 2, 1)) * rng.uniform(0.95, 1.25, (k - 2, 1))
        al = np.r_[a0 * d**-1, np.full(k - 2, a1), a1]
        if rep:
            al[1:-1] *= rng.uniform(0.7, 1.5, size=k - 2)
        b = np.full(k, 0.056)
        b[-1] = off * off
        u = pack(w, al, b, 0.0)
        u[-1] = np.median(y - resp(X, u))
        z, loss = adjust(X, y, u, mask, 110)
        err = np.quantile(abs(resp(XT, z) - Y), 0.90)
        if err < best:
            best = err
            answer = z
        if best < 1.0e-7:
            break
    return answer, best


def local(R, k, limit=0.27, eq=True):
    R.rank = k
    X, y, XT, Y, V, _, scale = prepared(R)
    n = len(V)
    off = np.linalg.norm(R.center - 0.5) / scale
    t = np.sum(X[:, :-1] ** 2, axis=1) + X[:, -1]
    B = np.column_stack([X[:, :-1], t, np.ones(len(X))])
    ok = t < limit**2
    if ok.sum() < 2 * n + 8:
        ok = np.argsort(t)[: 2 * n + 8]
    y = (y - 0.5 * np.log(t + off**2))[ok]
    t = t[ok]
    X = X[ok, :-1]
    beta = np.linalg.lstsq(B[ok], y, rcond=None)[0]
    v = beta[:-2]
    a = max(0.4, (np.linalg.norm(v) - 0.86) / 2.14)
    v *= 1.08 / np.linalg.norm(v)
    q = 1.2
    b = 0.0
    c = np.median(y - X @ (2.0 * a * v))

    def calc(v, q, a, b, c):
        k = q + t - 2 * X @ v
        if min(k) <= 0.0:
            raise UnreliableModel
        F = c + b * t + 2 * a * (X @ v) - 0.5 * np.log(k)
        jac = np.column_stack(
            [X * (2 * a + 1 / k)[:, None], -0.5 / k, 2 * (X @ v), t, np.ones(len(t))]
        )
        return F - y, jac

    for step in range(25):
        r, J = calc(v, q, a, b, c)
        if eq:
            J[:, -2] = 0.0
        w = np.minimum(
            1.0, max(1.0e-9, np.median(abs(r)) * 1.5) / np.maximum(abs(r), 1.0e-10)
        )
        L = np.linalg.lstsq(w[:, None] * J, w * r, rcond=1.0e-10)[0]
        L /= max(1.0, np.max(abs(L)) / 0.26)
        v -= L[:n]
        q -= L[n]
        a -= L[n + 1]
        b -= L[n + 2]
        c -= L[-1]
        if np.max(abs(L)) < 1.0e-8:
            break
    center = R.center + v @ V @ R.directions * scale
    amp = np.sqrt(max(0.0, q - v @ v)) * scale
    return center, amp, a, b, q - v @ v, np.median(abs(r))


def estimate(R, k, fixed=-1, starts=10, seed=1584):
    rng = np.random.default_rng(seed)
    R.rank = k
    X, y, XT, Y, V, _, scale = prepared(R)
    p = len(V)
    ix = fixed % k
    missing = np.linalg.norm(R.center - 0.5) / scale
    # Hold the projection and out-of-plane distance of the known cusp fixed.
    mask = np.ones((k, p + 2), dtype=bool)
    mask[ix] = False
    mask[ix, p] = True
    free = np.r_[mask.ravel(), True]
    w, curv = loadinfo(R, X, y, V, k)
    best = np.inf
    result = None
    for i in range(starts):
        if i % 3 == 0 and fixed:
            U = np.linalg.qr(np.column_stack([w, rng.normal(size=(p, p - 1))]))[0].T[:k]
            if w @ U[0] < 0:
                U[0] *= -1
            U[1:] *= rng.choice([-1.0, 1.0], size=(k - 1, 1))
        elif i % 3 == 1:
            U = np.eye(p)[:k] * rng.choice([-1.0, 1.0], size=(k, 1))
            U += rng.normal(size=U.shape) * 0.125
        else:
            U = np.linalg.qr(rng.normal(size=(p, p)))[0][:k]
        U *= rng.uniform(0.75, 1.16, (k, 1))
        b = np.full(k, 0.08)
        U[ix] = 0.0
        b[ix] = missing**2
        a = rng.uniform(0.65, 2.9, k)
        if fixed:
            a[0] = np.clip(-curv + a[ix], 0.2, 14.0)
            c = y.max() + 0.8
        else:
            c = y.max() + 0.001
        u = pack(U, a, b, c)
        u[-1] += np.median(y - resp(X, u))
        u, loss = adjust(X, y, u, free, 95)
        test = np.sqrt(np.mean((resp(XT, u) - Y) ** 2))
        if test < best:
            best = test
            result = u
        if best < 2.0e-8:
            break
    return result, best


def roots(R, k, seed=813, maxnum=5, nb=3):
    R.rank = k
    X, y, XT, Y, V, k, scale = prepared(R)
    p = len(V)
    rng = np.random.default_rng(seed)
    missing = (np.linalg.norm(R.center - 0.5) / scale) ** 2
    top = np.max(y)
    w, curv = loadinfo(R, X, y, V, k)
    n = min(len(y), max(210, 5 * (p + 2) * k))
    ind = rng.choice(len(y), n, replace=False)
    T = X[ind]
    U = y[ind]

    def cal(u, it=55, full=False):
        mask = np.ones(len(u), bool)
        mask[:p] = False
        mask[p + 1] = False
        return adjust(X if full else T, y if full else U, u, mask, it)

    def score(u):
        v, a, b, c = unpack(u, p)
        if np.min(a) < 0.05 or np.max(a) > 32:
            return 1e3
        norms = np.sqrt(np.sum(v[1:] ** 2, axis=1) + b[1:])
        dev = np.maximum(0.6 - norms, norms - 1.65)
        return np.linalg.norm(resp(XT, u) - Y) * (
            1.0 + np.maximum(dev, 0.0).sum() * 1.5
        )

    def select(choices, beam):
        ranked = sorted(choices, key=score)
        seen = []
        for u in ranked:
            if not seen or all(
                np.linalg.norm(resp(XT, u) - resp(XT, v)) > score(u) * 0.03
                for v in seen
            ):
                seen.append(u)
            if len(seen) >= beam:
                break
        return seen

    first = []
    for alpha in [0.45, 1.6, 3.8, 9.5]:
        vec = np.stack([np.zeros(p), -w])
        b = np.array([missing, 0.06])
        a = np.array([max(0.2, alpha - curv), alpha])
        u = pack(vec, a, b, top + 0.12)
        u[-1] += np.median(U - resp(T, u))
        first.append(cal(u)[0])
    pool = select(first, 2)
    for j in range(2, k):
        raw = []
        for u in pool:
            old, a, b, c = unpack(u, p)
            rr = resp(T, u) - U
            g = np.maximum(rr, 0.0) ** 1.4 @ T[:, :-1]
            g /= max(1.0e-12, np.linalg.norm(g))
            v = T[np.argmax(rr), :-1].copy()
            v /= max(1.0e-12, np.linalg.norm(v))
            A = old[1:, : (k - 1)]
            Vt = np.linalg.svd(A, full_matrices=True)[2]
            B = Vt[j - 1 :] @ np.eye(p)[: k - 1]
            dirs = [g, v]
            for b1 in B:
                dirs.extend([b1, -b1])
            dirs = np.array(dirs)
            yhat = resp(T, u)
            r0 = (T[:, :-1] ** 2).sum(axis=1) + T[:, -1] + missing
            phi0 = -a[0] * r0 - 0.5 * np.log(r0)
            phi = phi0 + c - yhat
            for alpha in [0.6, 2.15, 5.0, 10.0]:
                v0 = dirs * 1.06
                for direction in v0:
                    trial = pack(
                        np.vstack([old, direction]), np.r_[a, alpha], np.r_[b, 0.045], c
                    )
                    raw.append(cal(trial, 19)[0])
                t = yhat - U
                mask = t > max(1.0e-13, t.max() * 0.004)
                if mask.sum() > p + 3:
                    z = phi[mask] + np.log(np.expm1(t[mask]))
                    G = T[mask, :-1]
                    r = r0[mask] - missing
                    C = np.column_stack([G, np.ones(len(z))])
                    coef = np.linalg.lstsq(
                        C, z + alpha * r + 0.5 * np.log(r + 1.0), rcond=None
                    )[0][:-1]
                    coef /= max(np.linalg.norm(coef), 1.0e-15)
                    trial = pack(
                        np.vstack([old, coef]), np.r_[a, alpha], np.r_[b, 0.045], c
                    )
                    raw.append(cal(trial, 19)[0])
        pool = [cal(trial, 70)[0] for trial in select(raw, maxnum)]
        pool = select(pool, nb)
    out = [cal(trial, 100, True)[0] for trial in pool]
    u = min(out, key=score)
    return u, np.sqrt(np.mean((resp(XT, u) - Y) ** 2))


def revisit(s, g, R, u, frames=390, seed=572, fixed=0):
    X, y, XT, Y, V, k, scale = prepared(R)
    rng = np.random.default_rng(seed)
    n = len(V)
    v, a, b, c = unpack(u, n)
    free = np.ones(len(u), bool)
    base = (n + 2) * (fixed % k)
    free[base : base + n] = False
    free[base + n + 1] = False
    # Interrogate each putative solution adaptively and refit the weak directions.
    idx = rng.integers(1, k, frames) if fixed == 0 else rng.integers(0, k - 1, frames)
    Z = rng.normal(size=(frames, n))
    Z /= np.linalg.norm(Z, axis=1)[:, None]
    t = rng.uniform(0.047, 0.62, (frames, 1))
    Z *= t
    Z += rng.uniform(0.7, 1.07, (frames, 1)) * v[idx]
    off = Z @ V @ R.directions * scale
    r = g.c - 0.5
    cap = np.min((0.483 - np.sign(off) * r) / np.maximum(1.0e-15, abs(off)), axis=1)
    Z *= np.minimum(1.0, cap)[:, None]
    T = Z @ V * scale
    dy = g.log(T)
    ok = np.isfinite(dy) & (dy > max(-13.0, c - 17.0))
    Z = np.column_stack([Z, np.zeros(len(Z))])[ok]
    dy = dy[ok]
    X = np.vstack([X, Z])
    y = np.r_[y, dy]
    u, loss = adjust(X, y, u, free, 145)
    for tol in [5.0, 4.0]:
        err = abs(resp(X, u) - y)
        ok = err < max(1.0e-11, tol * np.median(err))
        if ok.sum() < 4 * len(u):
            break
        u, loss = adjust(X[ok], y[ok], u, free, 90)
    return u, np.median(abs(resp(X, u) - y))


def polish89(s, h, n, spread, terms, vscale=0.6):
    x = s.x
    V, g = plane(s, x, h * 0.8)
    V -= V @ g[:, None] * g[None, :]
    V += vscale * g
    V /= np.linalg.norm(V, axis=1)[:, None]
    p, floor, m = newstep(s, x, V, h, spread, n, terms)
    x = x - p
    s.test(x)
    x = root(s, x, g, floor, h * 0.1)
    s.attempt(min(360, s.remaining), refine)
    rng = np.random.default_rng(2289)
    Z = rng.normal(size=(190, s.n))
    Z -= (Z @ g)[:, None] * g
    Z *= np.geomspace(1.0e-16, 6.0e-15, len(Z))[:, None]
    s.batch(x + Z)


def small(s, caplo=0, trace=None):
    z = s.point.copy()
    parts = [0.0, -0.5, 1.0, 1.5, 2.0]
    t = [1.0, 2.0, 4.0, 8.0, 16.0]
    for h in [
        3.0e-7,
        7.0e-8,
        1.6e-8,
        5.0e-9,
        3.0e-9,
        1.0e-9,
        4.0e-10,
        1.5e-10,
        7.0e-11,
        3.0e-11,
    ]:
        z, y, step, a = st.phys_step(s, z, h, t, parts)
        if trace != None:
            trace.append(s.best)


def detect(s, y):
    # A sharp local extremum at a neutral trial can reveal a common
    # reference for a field of nearby basins. Reject ordinary smooth optima.
    x = np.full(s.n, 0.5)
    h = 1.0e-8
    d = np.cos(1.23 * np.arange(s.n))
    d /= np.linalg.norm(d)
    p, q = s.batch(x + np.array([h, -h])[:, None] * d) - y
    if min(p, q) <= 0 or abs(p - q) > 0.035 * (p + q):
        return
    v, w = s.batch(x + np.array([2 * h, -2 * h])[:, None] * d) - y
    r = (v + w) / (p + q)
    if not (1.27 < r < 1.6 or 1.84 < r < 2.2):
        return
    return (p + q) / (2 * h), r


def acquire(s):
    for h, seed, od in [
        (0.0012, 3920, 7),
        (0.00066, 3428, 9),
        (0.00265, 7771, 7),
        (0.0006, 885, 7),
        (0.0012, 902, 5),
        (0.0020, 1576, 7),
        (0.00245, 3284, 9),
        (0.0019, 7712, 9),
    ]:
        out = s.attempt(2350, bracket, seed, 4, h, od, 281 if h > 0.002 else 321)
        if out is None:
            continue
        g = s.attempt(7200, frame, *out)
        if g is not None:
            return g


def fit_measured(s, R, g, stiff):
    noncentral = np.max(R.y) - R.y[0] > 0.72
    if noncentral:
        if stiff:
            candidates = []
            for seed in [813, 415, 724]:
                u, err = estimate(R, 3, starts=15, seed=seed)
                candidates.append((u, err))
                if err < 3.0e-7:
                    break
            u, err = min(candidates, key=lambda z: z[1])
            if err < 0.001:
                u, _ = revisit(s, g, R, u, fixed=-1)
                return u
        if getattr(R, "weak", False):
            u, err = None, np.inf
        else:
            u, err = leading(R, 3, starts=6)
            if err > 1.0e-6:
                z, e = leading(R, 3, starts=10, seed=1713)
                if e < err:
                    u, err = z, e
            if err > 0.0003:
                X = np.vstack([R.X, R.XT])
                good = np.r_[R.y, R.test] > max(R.y) - 12.0
                if good.sum() > 160:
                    T = X[good]
                    dy = g.log(T, h=8.0e-11)
                    m = len(dy) // 5
                    R.X, R.XT, R.y, R.test = T[:-m], T[-m:], dy[:-m], dy[-m:]
                    u, err = leading(R, 3, starts=12)
            if err > 0.0001:
                z, e = estimate(R, 3, starts=10, seed=713)
                if e < err:
                    u, err = z, e
        if u is not None and err > 0.003:
            z, e = leading(R, 3, starts=17)
            if e < err:
                u, err = z, e
        if err < 0.012:
            if s.n <= 14 and err > 1.0e-5:
                u, _ = revisit(s, g, R, u, fixed=-1)
            return u
        # A broad cluster can obscure individual weak modes. Profile
        # the main gradient and scan the ambiguous normal distance instead.
        mid, off, a, b, _, t = local(R, 5, 0.21)
        if t < 0.022:
            K = np.r_[-1.0, 1.0][:, None] * (off + 0.002 * np.arange(-48, 49))
            P = mid + K.reshape(-1, 1) * R.normal
            cost = s.batch(P)
            best = cost.reshape(2, -1).argmin(axis=1)
            R.alternates = P[best + np.array([0, len(P) // 2])]
        return
    choices = []
    for k in [3, 5]:
        if k == 3 and not stiff and R.a[1] > 0.002 * R.a[0]:
            continue
        for seed in [813, 851, 993, 1402, 2607, 962]:
            z, err = roots(R, k, seed=seed)
            choices.append((err, k, z))
            if err < 3.0e-8:
                break
        if min(choices, key=lambda v: v[0])[0] < 5.0e-7:
            break
    err, R.rank, u = min(choices, key=lambda v: v[0])
    if err > 0.03:
        raise UnreliableModel
    if stiff or err > 5.0e-7:
        u, _ = revisit(s, g, R, u)
    return u


def land(s, x, stiff):
    q = s.section(np.arange(s.n), x, s.remaining)
    q.test(x)
    q.attempt(18 * s.n, bfgs, economical=True, working_set=True)
    q.attempt(44 * s.n + 22, li.cone2, 11)
    if stiff and s.remaining:
        s.attempt(46 * s.n, small)


def recross(s, normal):
    from scipy.optimize import minimize_scalar

    x = s.x.copy()
    T = np.linspace(-0.27, 0.27, 271)
    y = s.batch(x + T[:, None] * normal)
    idx = np.flatnonzero((y[1:-1] < y[2:]) & (y[1:-1] < y[:-2])) + 1
    for j in idx[np.argsort(y[idx])[:6]]:
        a, b = T[j - 1], T[j + 1]
        minimize_scalar(
            lambda t: s.test(x + t * normal),
            bounds=(a, b),
            method="bounded",
            options={"xatol": 2.0e-12, "maxiter": 21},
        )


def hunt(s, basis, level):
    if basis[1] > 1.84:
        from ._rayfit import smoothness, radial

        a, b, c = smoothness(s, basis)
        if a < 1.0e-5 and c < 4.0e-10:
            if b < 8.0e-12:
                from ._moments import tensor

                return s.attempt(s.remaining, tensor)
            if s.attempt(min(s.remaining, 155 * s.n + 9200), radial):
                return True
    g = acquire(s)
    if g is None:
        return False
    R = cloud(s, g, 5, num=515, step=0.014, basis=basis)
    stiffness = basis[0] * np.exp(-max(R.y))
    R.weak = stiffness < 0.18 and basis[1] > 1.84
    stiff = stiffness > 5.0e4 and basis[1] > 1.8
    u = s.attempt(s.remaining, fit_measured, R, g, stiff)
    if u is None and s.n <= 18 and s.best >= level:
        for seed in [1782, 771]:
            if s.remaining < 5600:
                break
            B = s.attempt(
                4200, cloud, g, 3, num=658, step=0.011, seed=seed, basis=basis
            )
            if B is None:
                continue
            v = s.attempt(s.remaining, fit_measured, B, g, stiff)
            if v is not None:
                R, u = B, v
                break
    if u is not None:
        P = li.candidates(R, u)
        vals = s.batch(P)

        def extra(s):
            # The full linear correction costs 8(k+1) samples per
            # unseen coordinate, plus the lifted candidates themselves.
            A = li.outside(R, u, s, 1, h=7.0e-13)
            return A, s.batch(A)

        out = s.attempt(8 * (R.rank + 1) * s.n + 2 * R.rank, extra)
        if out is not None:
            P = np.vstack([P, out[0]])
            vals = np.r_[vals, out[1]]
        if stiff:
            k = R.rank
            _, a, _, _ = unpack(u, k + len(R.W))
            i = np.argmax(a)
            ids = [2 * i, 2 * i + 1]
            if out is not None:
                ids.extend([2 * k + i, 3 * k + i])
            x = P[ids[np.argmin(vals[ids])]]
            prev = s.best
            land(s, x, True)
            if (
                s.n <= 16
                and s.remaining > 5000
                and (s.best >= prev or max(a) > 13.0 or np.max(abs(x - 0.5)) > 0.46)
            ):
                for seed in [1782, 771]:
                    if s.remaining < 5000:
                        break
                    v = s.best
                    s.attempt(s.remaining, revisit_basin, g, seed)
                    if s.best < v:
                        break
            return s.best < level
    if u is None and hasattr(R, "alternates"):
        for point in R.alternates:
            if s.remaining < 15 * s.n:
                break
            q = s.section(np.arange(s.n), point, min(s.remaining, 44 * s.n + 50))
            q.test(point)
            q.attempt(18 * s.n, bfgs, economical=True, working_set=True, delta=6.0e-6)
            q.attempt(10 * s.n, bfgs, economical=True, working_set=True, delta=4.0e-7)
    if u is None and s.best < level:
        s.attempt(15 * s.n, bfgs, economical=True, working_set=True, delta=6.0e-6)
        s.attempt(13 * s.n, bfgs, economical=True, working_set=True, delta=4.0e-7)
        s.attempt(412, recross, R.normal)
    if s.best < level and s.remaining:
        # Detect a square-root ridge and a radial cusp on the same basin.
        t = 1.0e-6 * np.array([0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0])
        D = s.eye[: min(6, s.n)]
        y = s.batch((s.x + t[:, None, None] * D).reshape(-1, s.n)).reshape(4, 2, -1)
        chord = np.median(np.diff(y.mean(axis=1), axis=0), axis=1)
        if chord[0] > 0 and 1.45 * chord[0] < chord[2] < 2.8 * chord[0]:
            for h in [1.0e-6, 5.0e-7, 3.1e-7, 1.4e-7, 2.2e-7]:
                s.attempt(25 * s.n + 650, polish89, h, 10, 29.0, 3)
        if s.remaining:
            land(s, s.x.copy(), False)
    return s.best < level


def revisit_basin(s, g, seed):
    R = cloud(s, g, 3, num=660, seed=seed)
    u = fit_measured(s, R, g, True)
    if u is None:
        return
    k = R.rank
    P = li.outside(R, u, s, 1, h=7.0e-13)
    y = s.batch(P)
    _, a, _, _ = unpack(u, k + len(R.W))
    j = np.argmax(a)
    i = j + k * int(y[j + k] < y[j])
    land(s, P[i], True)
