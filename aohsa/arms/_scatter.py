"""Estimate additive coordinates directly from one-sided curvature samples.

A joint diagonalization is accepted only when all three independent probes
are consistent. A fourth probe supports a shared quadratic background.
"""

import numpy as np
from .._local import bfgs
from .._structure import joint
from .._search import UnreliableModel
from ._latent import carrier
from ._harmonic import Fields


def stencil(s, x, h):
    n = s.n
    p = x + h * s.eye
    y = s.test(x)
    t = s.batch(p) - y
    i, j = np.triu_indices(n)
    v = s.batch(p[i] + h * s.eye[j]) - y - t[i] - t[j]
    H = np.empty((n, n))
    H[i, j] = H[j, i] = v / h**2
    return H


def modes(s, num=3, h=1.0e-6, seed=147, diff=False, width=0.23, strict=0.1):
    n = s.n
    P = 0.5 + np.random.default_rng(seed).uniform(-width, width, (num, n))
    H = np.stack([stencil(s, x, h) for x in P])
    if diff:
        H = H[1:] - H[:1]
    D = joint(H, tolerance=strict)
    B = D @ H @ D.T
    ratio = np.linalg.norm(B - np.eye(n) * B) / np.linalg.norm(B)
    return D, ratio


def spectrum(s, D, step, count=8):
    n = s.n
    t = np.arange(-count, count + 1)
    y = s.batch((0.5 + step * t[:, None] * D[:, None, :]).reshape(-1, n)).reshape(n, -1)
    d = np.diff(y, 3, axis=1)
    r = np.sum((d[:, :-2] + d[:, 2:]) * d[:, 1:-1], 1) / (
        2 * np.sum(d[:, 1:-1] ** 2, 1)
    )
    omega = np.arccos(np.clip(r, -1.0, 1.0))
    Q = t / count
    design = np.stack(
        [
            np.ones_like(y),
            np.tile(Q, (n, 1)),
            np.tile(Q * Q, (n, 1)),
            np.cos(omega[:, None] * t),
            np.sin(omega[:, None] * t),
        ],
        axis=-1,
    )
    p = (np.linalg.pinv(design) @ y[:, :, None])[:, :, 0]
    e = np.max(abs(y - np.einsum("ijk,ik->ij", design, p)), axis=1) / np.ptp(y, axis=1)
    p[:, 1] /= step * count
    p[:, 2] *= 2 / (step * count) ** 2
    return e, p, omega / step


def recover(s, D, step=0.0047, count=7, refine=True):
    e, p, omega = spectrum(s, D, step, count)
    W = np.linalg.inv(D) * omega
    c = np.median(p[:, 2])
    if not c > 0 or np.median(e) > 0.003 or min(omega) <= 1.0e-6:
        return
    Q = c * s.eye
    g = np.linalg.solve(D, p[:, 1])
    M = Fields(g, Q, W, p[:, 3], p[:, 4])
    x = M.center()
    s.test(0.5 + M.snap(x))
    if refine:
        # Use complete oscillations to remove the periodic background
        # and measure slopes after crossing the switch.
        rng = np.random.default_rng(243)
        V = rng.uniform(-0.435, 0.435, (120, s.n))
        pattern = np.sign(x)
        U = np.linspace(0, 1, 30)[:, None]
        dirs = (abs(x) > np.quantile(abs(x), U)) * 0.44 * pattern
        a = abs(x) / np.max(abs(x))
        C = np.clip(a / 0.44, 0, 1)
        W = rng.uniform(size=(560, s.n))
        shifts = 0.448 * np.where(
            W < C, pattern, np.where(W < (1.0 + C) * 0.5, 1.0, -1.0)
        )
        if s.n <= 15:
            # The smaller basin may lie entirely inside the outer probes.
            # Retain the angular coverage at two intermediate radii.
            z = rng.choice([-1.0, 1.0], (230, s.n))
            w = rng.uniform(0.108, 0.29, (len(z), 1))
            shifts[-len(z) :] = np.clip(x + w * z, -0.432, 0.432)
        V = np.vstack([dirs, shifts, V])
        obj = s.batch(0.5 + V)
        y = obj - M.val(V)
        v = V[y.argmin()]
        fs = s.test(0.5 + v)
        for _ in range(2):
            t = 2 * np.pi / omega
            A = t[:, None] * D
            a, b = s.batch(0.5 + v + np.vstack([A, -A])).reshape(2, -1)
            dg = np.linalg.solve(D, (a - b) / (2 * t))
            k = np.median((a + b - 2 * fs) / (t * t))
            if not k > 0:
                break
            u = v - dg / k
            p = M.snap(u)
            s.test(0.5 + p)
            grad = dg - (M.g + M.Q @ v)
            v = np.clip(v - 0.18 * grad / max(abs(grad)), -0.44, 0.44)
            fs = s.test(0.5 + v)
    return True


def readout(s, D, step, count, retry, tolerance):
    n = s.n
    T = np.arange(-count, count + 1)
    y = s.batch((0.5 + step * T[:, None] * D[:, None, :]).reshape(-1, n)).reshape(n, -1)
    opts = []
    for i in range(n):
        best = None
        t = step
        Y = y[i]
        for k in range(2):
            with s.numerics():
                v = s.attempt(s.remaining, lambda s: carrier(Y))
                if v is not None:
                    x, e, freq, quad = v
                    if (
                        quad > 0.0
                        and 0.32 < freq < 3.05
                        and abs(x * t * count) < 1.75
                        and (best is None or e < best[0])
                    ):
                        best = (e, x * t * count, freq / t)
            if k or (best is not None and best[0] < tolerance):
                break
            t = retry
            Y = s.batch(0.5 + t * T[:, None] * D[i])
        if best is None:
            return
        opts.append(best)
    return np.array(opts)


def pulse(s, D, step=0.0037, count=13, retry=0.0051):
    opts = readout(s, D, step, count, retry, 0.03)
    if opts is None:
        return
    return advance(s, D, opts)


def advance(s, D, opts):
    n = s.n
    e, x, w = opts.T
    z = 0.5 + x @ D
    s.test(z)
    # use repeated grid spacing per direction to remove the oscillatory factor
    for i in range(4):
        h = 2 * np.pi / w
        a = h[:, None] * D
        v0 = s.test(z)
        v1, v2 = s.batch(z + np.vstack([a, -a])).reshape(2, n)
        diag = v1 + v2 - 2 * v0
        delta = 0.5 * (v1 - v2) / diag
        delta = np.where(diag <= 0.0, 0.0, np.clip(delta, -4.0, 4.0))
        z = z - (delta * h) @ D
        s.test(z)
    return True


def stationary(s):
    n = s.n
    if s.remaining < 1.5 * (n + 1) * (n + 2) + 18 * n:
        return
    D, err = modes(s, h=2.4e-6, strict=0.004)
    e, p, omega = spectrum(s, D, 0.017, 8)
    if np.median(e) > 0.003 or min(omega) <= 1.0e-6 or min(p[:, 2]) <= 0:
        return
    x = -p[:, 1] / p[:, 2]
    phase = np.arctan2(-p[:, 4], -p[:, 3])
    phase += 2 * np.pi * np.rint((x * omega - phase) / (2 * np.pi))
    s.test(0.5 + (phase / omega) @ D)
    s.attempt(28 * n, bfgs, economical=True, working_set=True, diagonal=0.015)
    return True


def packets(s):
    n = s.n
    geometry = (n + 1) * (n + 2) // 2
    if s.remaining < 3 * geometry + 24 * n:
        return
    P = 0.5 + np.random.default_rng(147).uniform(-0.23, 0.23, (4, n))
    H = np.stack([stencil(s, x, 7.0e-7) for x in P])
    D = s.attempt(s.remaining, lambda s: joint(H, tolerance=0.001))
    if D is not None:
        # A constant-amplitude sinusoid has a second-order recurrence
        # after removing the quadratic trend. Test a few directions
        # before paying for the more general amplitude fit.
        count = min(6, n)
        a = s.batch(
            (
                0.5 + 0.0037 * np.arange(-10.0, 11.0)[:, None] * D[:count, None, :]
            ).reshape(-1, n)
        ).reshape(count, -1)
        r = np.diff(a, 3, axis=1)
        p = r[:, 1:-1]
        z = r[:, :-2] + r[:, 2:]
        k = np.sum(z * p, 1) / np.sum(p * p, 1)
        if (
            np.median(
                np.linalg.norm(z - k[:, None] * p, axis=1) / np.linalg.norm(p, axis=1)
            )
            < 0.02
        ):
            D = None
    if D is not None and s.attempt(58 * n, pulse, D):
        s.attempt(27 * n, bfgs, economical=True, working_set=True, diagonal=0.002)
        return True
    if s.remaining < 18 * n + 610:
        return
    B = H[1:] - H[:1]
    D = joint(B, tolerance=0.001)
    if recover(s, D):
        s.attempt(36 * n, bfgs, economical=True, working_set=True, diagonal=0.06)
        return True


def blocks(s, groups, step=0.012, h=1.35e-06, count=5):
    """Estimate oscillatory coordinates jointly over the independent blocks."""
    n = s.n
    frame = np.zeros((n, n))
    A = np.zeros((n, 5))
    O = np.zeros(n)
    for ix in groups:
        m = len(ix)
        q = s.section(ix, np.full(n, 0.5), s.remaining)
        P = 0.5 + np.random.default_rng(147).uniform(-0.23, 0.23, (3, m))
        H = np.stack([stencil(q, x, h) for x in P])
        D = joint(H, tolerance=0.0016)
        e, p, w = spectrum(q, D, step, count)
        if not (np.min(w) > 1.0e-6 and np.median(e) < 0.002 and np.min(p[:, 2]) > 0):
            return
        frame[np.ix_(ix, ix)] = D
        A[ix] = p
        O[ix] = w

    D = frame
    x = -A[:, 1] / A[:, 2]
    phase = np.arctan2(-A[:, 4], -A[:, 3])
    phase += 2 * np.pi * np.rint((x * O - phase) / (2 * np.pi))
    if max(abs(x * O - phase)) > 0.85:
        return
    z = 0.5 + (phase / O) @ D
    if max(abs(z - 0.5)) > 0.502:
        return
    s.test(z)
    # The observed curvature gives local step sizes in the recovered frame.
    for step in [1.0e-4, 5.0e-6, 2.5e-7]:
        x = s.x
        v = s.best
        left, right = s.batch(x + step * np.vstack([-D, D])).reshape(2, n)
        den = right + left - 2 * v
        if (den <= 0).any():
            break
        delta = 0.5 * step * (right - left) / den
        if max(abs(delta) * O) > 0.4:
            break
        s.test(x - delta @ D)
    s.attempt(
        17 * n, bfgs, economical=True, working_set=True, diagonal=0.035, delta=2.0e-9
    )
    return 1


def sparse_frame(s, h=3.55e-5, num=3, ds=147, forward=0):
    n = s.n
    P = 0.5 + np.random.default_rng(ds).uniform(-0.23, 0.23, (num, n))
    H = np.zeros((num, n, n))
    v = h * s.eye
    a = np.arange(n)
    y = s.batch(P)
    g = s.batch((P[:, None, :] + v).reshape(-1, n)).reshape(num, -1) - y[:, None]
    b = -v if not forward else 2 * v
    m = s.batch((P[:, None, :] + b).reshape(-1, n)).reshape(num, -1) - y[:, None]
    H[:, a, a] = g + m if not forward else m - 2 * g
    groups = []
    mask = np.ones(n, bool)

    def link(i, j):
        V = v[i] + v[j]
        z = s.batch(P[0] + V) - y[0] - g[0, i] - g[0, j]
        return z

    while mask.any():
        j = np.flatnonzero(mask)[0]
        mask[j] = False
        k = np.flatnonzero(mask)
        if not len(k):
            raise UnreliableModel
        o = link(j, k)
        hit = np.abs(o) > max(2e-8 * max(abs(H[0, a, a])), abs(y[0]) * 1.2e-14)
        H[0, j, k] = H[0, k, j] = o
        g1 = k[hit]
        if len(g1) == 0 or len(g1) >= min(24, 0.67 * n):
            raise UnreliableModel
        groups.append(np.r_[j, g1])
        mask[g1] = False

    def pairs(skip):
        b = [
            (k[i + skip], k[j + skip])
            for k in groups
            if len(k) > 1 + skip
            for i, j in zip(*np.triu_indices(len(k) - skip, 1))
        ]
        if not b:
            return np.array([], int), np.array([], int)
        return np.array(b).T

    i, j = pairs(1)
    if len(i):
        H[0, i, j] = H[0, j, i] = link(i, j)
    i, j = pairs(0)
    if len(i):
        X = v[i] + v[j]
        H[1:, i, j] = (
            s.batch((P[1:, None, :] + X).reshape(-1, n)).reshape(num - 1, -1)
            - y[1:, None]
            - g[1:, i]
            - g[1:, j]
        )
        if not forward:
            H[:, i, j] += (
                s.batch((P[:, None, :] - X).reshape(-1, n)).reshape(num, -1)
                - y[:, None]
                - m[:, i]
                - m[:, j]
            )
            H[:, i, j] *= 0.5
        H[:, j, i] = H[:, i, j]
    D = np.zeros((n, n))
    for k in groups:
        B = H[:, k[:, None], k]
        D[np.ix_(k, k)] = joint(B, tolerance=0.02)
    return D, groups


def resolve(s, D, step=0.014, count=3, refine=2):
    n = s.n
    T = np.arange(-count, count + 1)
    y0 = s.test(np.full(n, 0.5))
    y = s.batch((0.5 + step * T[T != 0, None] * D[:, None, :]).reshape(-1, n)).reshape(
        n, -1
    )
    y = np.insert(y, count, y0, axis=1)
    r = np.diff(y, n=3, axis=1)
    w = np.arccos(
        np.clip(
            np.sum((r[:, 2:] + r[:, :-2]) * r[:, 1:-1], axis=1)
            / np.sum(2 * r[:, 1:-1] ** 2, axis=1),
            -1,
            1,
        )
    )
    phi = w[:, None] * T
    A = np.stack(
        [
            np.ones_like(y),
            np.tile(T, (n, 1)),
            np.tile(T * T, (n, 1)),
            np.cos(phi),
            np.sin(phi),
        ],
        axis=-1,
    )
    if min(w) < 0.065:
        raise UnreliableModel
    u = (np.linalg.pinv(A) @ y[:, :, None])[:, :, 0].T
    e = np.max(abs(np.einsum("ijk,ki->ij", A, u) - y) / np.ptp(y, axis=1)[:, None])
    if e > 3.0e-5 or min(u[2]) <= 0:
        raise UnreliableModel
    phase = np.arctan2(-u[4], -u[3])
    x = -u[1] / (2 * u[2])
    phase += 2 * np.pi * np.rint((x * w - phase) / (2 * np.pi))
    z = 0.5 + (phase * step / w) @ D
    res = np.max(abs(x * w - phase))
    if res > 1.86 or max(abs(z - 0.5)) > 0.5001:
        raise UnreliableModel
    # The harmonic model predicts the positive directional curvature at a
    # common minimum. A single forward evaluation per direction then suffices.
    curv = (2 * u[2] + w**2 * np.hypot(u[3], u[4])) / step**2
    value = s.test(z)
    for i in range(refine):
        h = 4.0e-6 / 1.6**i
        cost = s.batch(z + h * D)
        z = z + (0.5 * h - (cost - value) / h / curv) @ D
        if not np.isfinite(z).all() or max(abs(z - 0.5)) > 0.5001:
            raise UnreliableModel
        value = s.test(z)
    return True


def sparse_wave(s):
    """Check a short trigonometric recurrence before recovering the active blocks."""
    n = s.n
    k = int(np.ceil(np.sqrt(n))) + int(n > 16)
    t = np.linspace(-0.47, 0.47, 4 * k + 9)
    y = s.batch(0.5 + t[:, None] * s.eye[0])
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        return
    z = np.diff(y, n=3) / np.ptp(y)
    if max(abs(z)) < 0.012:
        return
    L = np.lib.stride_tricks.sliding_window_view(z, 2 * k + 1)
    L = L[:, : k + 1] + L[:, ::-1][:, : k + 1]
    sv = np.linalg.svd(L, compute_uv=False)
    if sv[-1] > 1.5e-11 * sv[0]:
        return
    if n >= 72:
        D, _ = sparse_frame(s, h=1.85e-06, num=2, ds=147, forward=True)
        return resolve(s, D, 0.012)
    D, _ = sparse_frame(s)
    return resolve(s, D)


def envelopes(s, h=3.2e-6, step=0.0038, count=5):
    """Resolve an oscillation with a quadratic amplitude on independent axes."""
    n = s.n
    # A smooth modulated carrier loses third differences on a fine chord.
    # Persistent roughness belongs to the multiscale search instead.
    d = np.cos(1.719 * np.arange(n) + 0.73)
    fine = s.batch(0.5 + 0.000085 * np.arange(-2.0, 3.0)[:, None] * d)
    if not np.isfinite(fine).all() or np.linalg.norm(
        np.diff(fine, 3)
    ) >= 0.055 * np.linalg.norm(np.diff(fine)):
        return
    D, _ = sparse_frame(s, h=h, num=2)
    c = s.test(np.full(n, 0.5))
    steps = np.arange(-count, count + 1)
    y = s.batch(
        0.5 + (step * steps[steps != 0, None] * D[:, None, :]).reshape(-1, n)
    ).reshape(n, -1)
    y = np.insert(y, count, c, axis=1)
    if not np.isfinite(y).all() or min(np.ptp(y, axis=1)) <= 0:
        raise UnreliableModel
    pos = np.empty(n)
    for i, row in enumerate(y):
        x, e, w, a = carrier(row)
        if not (a > 0 and e < 1.0e-6 and 0.15 < w < 3.113):
            raise UnreliableModel
        pos[i] = x * step * count
    z = 0.5 + pos @ D
    if max(abs(z - 0.5)) > 0.5 or not np.isfinite(z).all():
        raise UnreliableModel
    v = s.test(z)
    for j in range(4):
        h = 2.5e-5 / 2**j
        u, w = s.batch(z + h * np.vstack((D, -D))).reshape(2, n)
        den = u + w - 2 * v
        if min(den) <= 0:
            raise UnreliableModel
        z = z - (h * 0.5 * (u - w) / den) @ D
        v = s.test(z)
    return True
