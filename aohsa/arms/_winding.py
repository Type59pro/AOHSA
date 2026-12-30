"""Follow a faint radial signal through two coupled families of oscillations.

Estimate invariant subspaces from the same projected curvatures used for
the strong waves. Find a stationary slice for the noisy group before
measuring the much weaker envelope. Transport the slice using mixed
differences and spend the remaining calls in the coupled subspace.
"""

from types import SimpleNamespace
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize

from .._search import UnreliableModel
from ._oblique import feasible
from . import _alternating as a, _align as ac


def divide(H, U):
    n = len(U)
    if not 7 <= n <= 36:
        raise UnreliableModel
    r, t = np.triu_indices(n, 1)
    E = np.eye(n * n).reshape(-1, n, n)
    V = E[:, None] @ H
    V -= V.transpose(0, 1, 3, 2).copy()
    F = V[:, :, r, t].reshape(n * n, -1)
    C = F @ F.T
    a, J = la.eigh(C, subset_by_index=[0, 6])
    Q = J[:, 1].reshape(n, n)
    g = la.eigvals(Q)
    i = np.argsort(g.real)
    k = np.argmax(np.diff(g.real[i])) + 1
    if k > n // 2:
        k = n - k
        i = i[::-1]
    if not 2 <= k < n or a[1] > 0.35 * a[2]:
        raise UnreliableModel
    l, h = [np.mean(g.real[z]) for z in (i[:k], i[k:])]
    return (
        la.svd(Q - h * np.eye(n))[2][:k] @ U,
        la.svd(Q - l * np.eye(n))[2][: n - k] @ U,
        a,
        Q,
        g,
    )


def prepare(s, x, K, D, E, R, I, U, H, sup):
    w = ac.periodic(s, x, D, k=49, lim=0.66, heads=5)
    y = feasible(x + w @ D, la.orth(np.vstack([R, E, I]).T).T, 0.19)
    grid = np.linspace(-0.056, 0.056, 15)
    Y = s.batch((y + grid[:, None, None] * E).reshape(-1, s.n)).reshape(len(grid), -1)
    W = np.diff(Y, n=3, axis=0)
    l = W[1:-1]
    u = 0.5 * (W[:-2] + W[2:])
    c = np.sum(u * l, axis=0) / np.sum(l * l, axis=0)
    e = la.norm(u - l * c, axis=0) / la.norm(l, axis=0)
    use = (e < 0.002) & (c > 0.05) & (c < 0.98)
    R = la.orth(np.vstack([R, E[~use]]).T).T
    E = E[use]
    waves = [a.ow.ri.shiftwave(v[:, None], grid) for v in Y[:, use].T]
    v = np.array([w[0][0] for w in waves])
    freq = np.array([w[2] for w in waves])
    # Estimate an envelope penalty per period across the measured waves.
    periods = 2.0 * np.pi / freq
    coeff = []
    for series, f, period in zip(Y[:, use].T, freq, periods):
        B = np.stack(
            [np.ones_like(grid), grid, grid**2, np.sin(f * grid), np.cos(f * grid)],
            axis=1,
        )
        coeff.append(period**2 * la.lstsq(B, series - series.mean())[0][2])
    scale = np.median(coeff)
    z = feasible(y + v @ E, np.vstack([R, I]), 0.145)
    for h in [0.00083, 0.00013, 0.00003, 0.000007]:
        z = a.ow.interpolate(s, z, D, E, h)
    T = a.shear(s, z, K, D, E)
    Y, X, als, Q, g = divide(R @ U.T @ H @ U @ R.T, R)
    X = sup(X)
    r = ac.prior(z, np.vstack([R, T, I]), 6)
    z = ac.valley(s, r, E, 0.0066, m=7)
    z = ac.valley(s, z, E, 0.0033, m=6)
    z = ac.valley(s, z, np.vstack([D, E]), 0.00067, m=6)
    z = ac.valley(s, z, np.vstack([D, E]), 0.000035)
    return SimpleNamespace(X=X, Y=Y, T=T, D=D, E=E, I=I, z=z, scale=scale, freq=freq)


def settle(s, x, Y, scale=0.005, maxiter=46, bound=0.4, mode=0):
    v = s.test(x)
    a = la.norm(s.batch(x + 0.001 * Y) - v)

    def fun(z):
        y = x + scale * z @ Y
        w = s.test(y)
        h = 1.0e-8
        return (w - v) / a, scale * (s.batch(y + h * Y) - w) / (a * h)

    r = minimize(
        fun,
        np.zeros(len(Y)),
        jac=True,
        method="BFGS",
        options={"gtol": 1.0e-4, "maxiter": maxiter},
    )
    return x + scale * r.x @ Y


def local(s, z, Y, h=5.0e-6, steps=13, maxi=0.021, mode=1, control=0.8, seed=376):
    y = z.copy()
    rng = np.random.default_rng(seed)
    h0 = h
    hist = []
    best = 1.0e10
    for i in range(steps):
        H = a.half(s, y, Y, h)
        g = ac.par(s, y, Y, min(3.0e-7, h * 0.1))[0]
        w = la.norm(g)
        lam, P = la.eigh(H)
        val = abs(lam)
        hist.append([w, val.min(), val.max()])
        if w < best:
            best = w
            p = y
            B = H
        if w < 0.06:
            break
        v = P.T @ g
        d = maxi * np.arctan((v / lam) / maxi)
        d = P @ d
        y = y - d @ Y
        if max(abs(y - 0.5)) > 0.45:
            break
        if w < 5:
            h = 1.8e-6
    return p, B, np.array(hist), best


def envelope(
    s, t, seed=743, mode=1, steps=3, scale=0.005, mi=50, rngshift=0.0, h=5.0e-6
):
    X = t.X
    Y = t.Y
    J = np.vstack([t.D, t.E])
    z = t.z
    if rngshift:
        z = z + np.random.default_rng(seed).uniform(-rngshift, rngshift, len(Y)) @ Y
    y = settle(s, z, Y, maxiter=mi, mode=mode, scale=scale)
    y, W, b, w = local(s, y, Y, h=h, steps=9, mode=1, maxi=0.014)
    y = ac.center(s, y, X, True)
    H = a.half(s, y, X, 1.8e-6)
    la.cholesky(H)
    for it in range(steps):
        # Reuse gradient probes to check if the radial centering left a narrow well.
        h = [0.000094, 0.000009, 0.0000017, 0.0000007][it]
        g, d = ac.par(s, y, J, h)
        motion = g / np.maximum(1.0e-10, d)
        cap = 9 if it < 1 and np.max(np.abs(motion)) > 0.00056 else 4
        y = y - np.clip(motion, -cap * h, cap * h) @ J
        g = ac.par(s, y, Y, 1.7e-7)[0]
        step = la.solve(W, g)
        if la.norm(step) < 0.005:
            y = y - step @ Y
        y = ac.newton(s, y, X, 3.0e-7, H)
    return y, H, W, w


def slope(s, y, X, H, h=0.021):
    g = ac.par(s, y, X, h)[0]
    g2 = ac.par(s, y, X, 2 * h)[0]
    g = (4 * g - g2) / 3
    v = -la.solve(H, g)
    f = la.norm(g)
    v = v / la.norm(v)
    c = np.sqrt(len(X)) * np.clip(
        np.log(0.00025 * np.median(np.diag(H)) / f) * 0.018, 0.008, 0.255
    )
    return v, c, f


def balance(s, t, p, H, W, z, num=4, sc=1.0, only=False):
    Y = t.Y
    if only:
        g = ac.par(s, z, Y, 5.0e-7)[0]
        if la.norm(g) < 35:
            return z
    d = z - p
    v = np.zeros_like(p)
    for j in range(num):
        b = (j + 1) / num
        g = ac.par(s, p + b * (d + v), Y, 4.0e-7)[0]
        u = la.solve(W, g) / b
        ma = 0.006
        if la.norm(u) > ma:
            if j == 0:
                a, B = la.eigh(W)
                u = B @ ((B.T @ g) * a / (a * a + (abs(B.T @ g) / ma) ** 2)) / b
            else:
                u = np.zeros_like(u)
        v -= sc * u @ Y
    return z + v


def trace(s, t, mode=1, steps=3, method=1):
    y, H, W, w = envelope(s, t, mode=1, steps=4, scale=0.0065, mi=90)
    J = np.vstack([t.D, t.E])
    Y = t.Y
    X = t.X
    p = y.copy()
    m = len(X)
    L = la.pinv(np.vstack([X, Y, J, t.I]))[:, :m]
    A = []
    B = []
    rng = np.random.default_rng(806)
    for it in range(steps):
        if it:
            y = ac.valley(s, y, t.E, 0.0048)
            y = ac.valley(s, y, J, 0.00053)
            y = ac.steer(s, y, X, H, 4)
            for i in range(2):
                y = ac.valley(s, y, J, [0.000033, 0.0000029][i])
                g = ac.par(s, y, Y, 5.0e-7)[0]
                d = la.solve(W, g)
                if la.norm(d) < 0.009:
                    y = y - d @ Y
                y = ac.newton(s, y, X, 3.0e-7, H)
            h = 0.009 if it == 1 else 0.006
            g = ac.par(s, y, X, 0.018)[0]
            g0 = ac.par(s, y, X, 3.0e-7)[0]
            y, g = ac.focus(s, y, X, H, g, h, 3, g0)
            f = la.norm(g)
            v = -la.solve(H, g)
            v /= la.norm(v)
        else:
            v, c, f = slope(s, y, X, H)
        q = (y - p) @ L
        A.append(q)
        B.append(v)
        if it == 0:
            dist = c * 1.088
            tgt = q + dist * v
        else:
            tgt, e = ac.intersect(A[-2:], B[-2:], np.ones(2))
            if la.norm(tgt - q) > 0.68 or (tgt - q) @ v < 0:
                tgt = (
                    q
                    + np.clip(
                        np.log(0.00021 * np.median(np.diag(H)) / f) * 0.018, 0.006, 0.12
                    )
                    * np.sqrt(m)
                    * v
                )
        r = y + (tgt - q) @ X
        yield y, r, H, f, v
        z = rng.normal(size=m)
        z *= (0.108 if it == 0 else 0.071) / la.norm(z)
        u = feasible(r + z @ X, t.I, 0.088)
        y = balance(s, t, y, H, W, u, num=6) if it == 0 else u


def prepare2(s, t, mode=1):
    for j, (x, r, H, f, v) in enumerate(trace(s, t, mode)):
        if j == 0:
            p = x
        if j == 1:
            h = x
    # Check side wells where the interference gradient is close to zero.
    if t.scale > 0:
        h = 0.013
        g = ac.par(s, p, t.E, h)[0]
        period = 2 * np.pi / t.freq
        bias = g / (1.0 - np.sinc(h * t.freq / np.pi))
        correction = np.clip(np.rint(bias * period / (2 * t.scale)), -2.0, 2.0)
        if np.any(correction):
            r = r - (correction * period) @ t.E
    u = feasible(r, t.I, 0.104)
    J = np.vstack([t.D, t.E])
    for step in [0.00068, 0.000047]:
        u = ac.valley(s, u, J, step)
    for b in ac.beam(s, u, t.X, H, k=3, h=0.00074):
        u = b
    T = np.vstack([t.Y, t.T])
    return SimpleNamespace(u=u, T=T, H=H, p=p, h=h)


def tangent(s, p, T, X, H, h=5.0e-7, ratio=0.6):
    """Cancel a transverse cusp using mixed differences at its tip.

    Whiten the angular curvature. A mixed chord gives a change in
    radius along each whitened axis. A diagonal chord then resolves
    the unknown radius, with a correction for local quadratic error.
    """
    m = len(X)
    # Whiten the locally observed angular curvature
    eig, B = la.eigh(H)
    A = (B * np.sqrt(np.median(eig) / eig)).T @ X
    W = np.vstack([np.eye(m), -np.ones((1, m)) / np.sqrt(m)])
    U = W @ A * ratio
    x = p + h * T
    v = s.test(p)
    e, f = (s.batch(p + h * np.vstack([U, -U])).reshape(2, -1) - v) / h
    b = s.batch(x)
    Y = s.batch((x[:, None] + h * U).reshape(-1, s.n)).reshape(len(T), -1)
    cross = (Y - b[:, None]) / h - e
    slope = np.median(e + f) * 0.5
    z = s.batch(p + 0.5 * h * np.vstack([U[:7], -U[:7]])).reshape(2, -1)
    raw = np.median(np.sum(z - v, axis=0) / h)
    alpha = max(2.0 * raw - slope, 1.0e-10)
    beta = slope - alpha
    if not np.isfinite(alpha) or alpha <= 1.0e-10:
        raise UnreliableModel
    u = cross / alpha
    R = u + 1.0
    V = 0.5 * (R**2 - 1.0)
    corrections = 4
    res = []
    for v, r in zip(V, R):
        B1 = np.column_stack([W, -r])
        w = la.lstsq(B1, v)[0]
        for j in range(corrections):
            a = W @ w[:m]
            d = r - 2 * beta / alpha * a
            w = la.lstsq(np.column_stack([W, -d]), 0.5 * (d**2 - 1.0))[0]
        res.append(w[:m])
    q = np.array(res)
    return T - ratio * q @ A


def combine(
    s, x, V, I, allowance, seed=345, r=0.22, cool=9.75, amp=1.22, sc=0.84, blend=0.38
):
    """Estimate the two displacements using opposite corners of rectangles.

    The first contrast cancels activity confined to the second space.
    The mixed difference provides another estimate of the weaker slope.
    After coarse alignment, work in joint orthogonal directions.
    """
    rng = np.random.default_rng(seed)
    B = la.orth(V.T).T
    Y, T = np.split(V, 2)
    U = la.orth(Y.T).T
    W = la.orth((T - (T @ U.T) @ U).T).T
    n = len(B)
    m = len(U)
    k = max(1, (allowance - 1) // (2 * n))
    best = x
    val = s.test(x)
    velocity = np.zeros(s.n)

    def unit(d):
        return d / max(la.norm(d), 1.0e-14)

    for j in range(k):
        t = j / max(1, k - 1)
        h = r * np.exp(-cool * (t + (-0.11) * t * (1.0 - t)))
        z = x + 0.38 * velocity
        if t < 0.63:
            A = la.qr(rng.normal(size=(m, m)))[0] * np.sqrt(m) @ U
            C = la.qr(rng.normal(size=(m, m)))[0] * np.sqrt(m) @ W
            D = np.vstack([A + amp * C, A - amp * C, -A + amp * C, -A - amp * C])
        else:
            A = la.qr(rng.normal(size=(n, n)))[0] * np.sqrt(n) @ B
            D = np.vstack([A, -A])
        P = a.safe(z + h * D, I, 6)
        y = s.batch(P)
        idx = y.argmin()
        if y[idx] < val:
            val = y[idx]
            best = P[idx]
        f = (y - np.median(y)) / max(y.std(), 1.0e-14)
        if t < 0.63:
            q1, q2, q3, q4 = f.reshape(4, m)
            alpha = (q1 + q2 - q3 - q4) * 0.25
            beta = (q1 - q2 + q3 - q4) * 0.25
            if t >= 0.12:
                link = (q1 - q2 - q3 + q4) * 0.25
                beta = (1.0 - blend) * unit(beta) + blend * unit(link * alpha)
            delta = (
                -1.29
                * h
                * (unit(alpha) @ A + sc * amp * unit(beta) @ C)
                / np.sqrt(3 * m)
            )
        else:
            delta = -1.29 * h * np.mean(f[:, None] * D, axis=0)
        velocity = 0.54 * velocity + (1.0 - 0.54) * (delta + 0.38 * velocity)
        x = (1.0 - 0.1) * (z + delta) + 0.1 * best
    return best


def follow(
    s,
    c,
    B,
    I,
    N,
    seed=345,
    r=0.22,
    cool=9.0,
    boost=0.38,
    nudge=0.1,
    gain=1.31,
    rate=0.54,
):
    """Pair opposite displacements on a random orthonormal basis."""
    rng = np.random.default_rng(seed)
    n = len(B)
    k = max(1, (N - 1) // (2 * n))
    x = best = c
    val = s.test(c)
    v = np.zeros(s.n)
    for j in range(k):
        t = j / max(1, k - 1)
        h = r * np.exp(-cool * t)
        d = la.qr(rng.normal(size=(n, n)))[0] * np.sqrt(n)
        d = np.vstack([d, -d])
        z = x + boost * v
        pts = a.safe(z + h * (d @ B), I, 5)
        y = s.batch(pts)
        u = np.argsort(y)
        if y[u[0]] < val:
            val = y[u[0]]
            best = pts[u[0]]
        f = (y - np.mean(y)) / max(y.std(), 1.0e-15)
        delta = -gain * h * np.mean(f[:, None] * d, axis=0) @ B
        v = rate * v + (1.0 - rate) * (delta + boost * v)
        x = (1.0 - nudge) * (z + delta) + nudge * best
    return best


def explore(s, x, K, D, E, R, I, U, H, sup):
    t = prepare(s, x, K, D, E, R, I, U, H, sup)
    b = prepare2(s, t)
    U = tangent(s, b.u, b.T, t.X, b.H)
    T = la.orth(U.T).T
    budget = s.remaining - 2 * (len(t.E) + len(t.D)) - 3 * (len(t.X) * 2 + 21) - 12 - 0
    if len(t.Y) == len(t.T) and T.shape[0] == len(U):
        y = combine(s, b.u, U, t.I, budget)
    else:
        y = follow(s, b.u, T, t.I, budget)
    y = ac.valley(s, y, t.E, 0.0028, m=7)
    y = ac.valley(s, y, t.D, 0.00045, m=7)
    s.test(y)
    for x in ac.beam(s, y, t.X, b.H, k=3, h=0.00015):
        s.test(x)
    return True
