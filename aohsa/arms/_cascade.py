"""Resolve residual groups after a high-order block has been removed."""

import numpy as np
from scipy.linalg import eig

from .._local import curvature, polish, bfgs
from .._search import UnreliableModel
from .._structure import partition
from ._chain import fill
from ._cusp import refine
from ._fractional import find
from ._harmonic import screen
from ._jumps import jump, rough
from ._latent import correct, curve, frame
from ._radial import locate
from ._reflection import mirror
from ._texture import scaling, solve


def return_axes(q, step=1.45e-5, seed=675):
    rng = np.random.default_rng(seed)
    n = q.n
    A, B = [curvature(q, x, step)[0] for x in rng.uniform(0.2, 0.8, (2, n))]
    if not np.isfinite(A + B).all():
        raise UnreliableModel
    val, Z = eig(A, B)
    if np.max(abs(val.imag)) > 1.0e-7 or not np.isfinite(Z).all():
        raise UnreliableModel
    U = Z.real.T
    return U / np.linalg.norm(U, axis=1)[:, None]


def harmon(q, step=1.45e-5, seed=675):
    if q.n >= 24 and q.remaining > 340 * q.n:
        step = 5.8e-05
    U = return_axes(q, step, seed)
    t = np.arange(-10.0, 11.0)
    h = 0.0145
    X = h * t[:, None, None] * U
    Y = q.batch((0.5 + X).reshape(-1, q.n)).reshape(len(t), q.n)
    Z = np.diff(Y, n=3, axis=0)
    w = np.arccos(
        np.sum((Z[:-2] + Z[2:]) * Z[1:-1], axis=0) / (2 * np.sum(Z[1:-1] ** 2, axis=0))
    )
    T = w[:, None] * t
    F = np.stack(
        [np.ones_like(T), t + 0 * T, t * t + 0 * T, np.cos(T), np.sin(T)], axis=-1
    )
    coeff = (np.linalg.pinv(F) @ (Y.T - Y[10, :, None])[:, :, None]).squeeze(2)
    _, b, a, c, d = coeff.T
    if min(a) <= 0:
        raise UnreliableModel
    slope = -b / (2 * a)
    p = np.arctan2(-d, -c)
    z = p + 2 * np.pi * np.rint((slope * w - p) / (2 * np.pi))
    loc = 0.5 + (h * z / w) @ U
    x = loc
    if max(abs(x - 0.5)) > 0.5 or max(abs(z - slope * w)) > 2:
        raise UnreliableModel
    q.test(x)
    scale = (2 * a + w * w * np.hypot(c, d)) / (h * h)
    for delta in [1.0e-6, 1.0e-7, 8.0e-8]:
        grad = (q.batch(x + delta * U) - q.batch(x - delta * U)) / (2 * delta)
        x = x - (grad / scale) @ U
        q.test(x)
    return True


def scan(q, D):
    W = np.linalg.inv(D).T
    grid, keep = (147, 14) if q.remaining > 1100 * q.n else (98, 11)
    t = np.array([curve(q, d, w, grid, keep, wide=True) for d, w in zip(D, W)])
    q.test(0.5 + t @ D)
    return True


def fast(q):
    D = return_axes(q)
    D, k = correct(q, D)
    if k > 0.0007:
        return
    return D


def cascade(s, ids, groups):
    from ._components import more, neighbors, folded

    quick = getattr(s, "rapid_groups", False)
    from ._groups import _describe

    q = s.section(ids, s.x, s.remaining)
    compact = (
        quick
        and s.population is not None
        and s.budget >= 1500 * s.population.size
        and 4 <= len(groups) <= 5
        and 4 <= len(ids) <= 8
        and all(len(t.indices) >= 3 for t in groups)
    )
    q.brief_chain = compact
    if not q.attempt(q.remaining, fill, 2 if compact else 4):
        return
    if len(groups) == 3 and s.remaining > 3100 and len(ids) < 8:
        from ._seams import triad

        if s.attempt(s.remaining, triad, groups):
            return 15
    if not compact and (len(groups) > 3 or any(len(t.indices) < 2 for t in groups)):
        ix = np.sort(np.concatenate([t.indices for t in groups]))
        q = s.section(ix, s.x, s.remaining)
        alt = q.attempt(min(18 * q.n, q.remaining), partition)
        if alt and len(alt) < len(groups):
            groups = _describe(s, [ix[k] for k in alt], 1.56)
    weak = []
    for t in groups:
        q = s.section(t.indices, s.x, s.remaining)
        if q.n >= 2 and q.attempt(q.remaining, screen, np.arange(q.n)):
            if (
                (quick and q.attempt(q.remaining, more, True))
                or q.attempt(q.remaining, harmon)
                or q.attempt(q.remaining, more)
            ):
                continue
        if q.n >= 2 and not compact and q.attempt(q.remaining, find):
            q.attempt(q.remaining, refine)
            if q.n == 2:
                q.attempt(q.remaining, neighbors)
        else:
            weak.append(t.indices)
    textured = False
    texture = None
    scanned = False
    rough_groups = []
    for i, indices in enumerate(weak):
        if getattr(s, "folded", None) == set(indices):
            scanned = True
            continue
        q = s.section(indices, s.x, s.remaining)
        q.test(s.x[indices])
        q.brief_chain = compact
        h = None if compact else q.attempt(q.remaining, scaling)
        axes = q.attempt(q.remaining, solve, h, True and quick) if h else None
        if axes is not None:
            texture = indices, axes
            textured = True
        elif i == len(weak) - 1 and textured:
            if not q.attempt(
                q.remaining, mirror, verify=True, compact=quick and q.n >= 14
            ):
                return
        elif i == len(weak) - 1 and i > 0:
            if not q.attempt(q.remaining, locate, compact=True):
                if q.remaining < 300 * q.n or not q.attempt(q.remaining, locate):
                    return
            if q.remaining > 260 * q.n:
                q.attempt(65 * q.n, polish, high=2.0e-8, low=1.0e-14, cycles=4)
        elif q.n == 1 or scanned or q.attempt(14, rough):
            from ._creases import planes, detect_ridges

            if 2 <= q.n <= 14 and q.remaining > 300 * q.n + 300:
                if detect_ridges(q, np.cos(1.719 * np.arange(q.n) + 0.73)):
                    rng = np.random.default_rng(814)
                    y = q.batch(rng.uniform(0.17, 0.83, (17, q.n)))
                    ratio = abs(y.mean()) / np.ptp(y)
                    out = q.attempt(
                        295 * q.n + 85,
                        planes,
                        ratio,
                        N=47 if compact else 65,
                        repeat=55 if compact else 51,
                    )
                    if out is not None:
                        rough_groups.append(indices)
                        continue
                elif q.n <= 4:
                    from ._seams import cap, tilted_cap

                    if q.attempt(min(1700, q.remaining), cap) or q.attempt(
                        min(2000, q.remaining), tilted_cap
                    ):
                        q.attempt(52 * q.n + 90, refine)
                        if q.n == 2:
                            q.attempt(180, neighbors)
                        continue
            rough_groups.append(indices)
            cycles = max(8, int(1.82 * q.n))
            q.attempt(q.remaining, jump, cycles, 23)
        else:
            if quick and q.n >= 6 and q.attempt(q.remaining, folded):
                scanned = True
                continue
            D = q.attempt(q.remaining, fast)
            if D is None:
                D = frame(q, quick=True)
            scan(q, D)
            if q.remaining > 900 * q.n:
                q.attempt(25 * q.n, bfgs, economical=True, working_set=True)
            scanned = True
    for ix in rough_groups:
        if s.remaining > 1200 * len(ix) and len(ix) >= 3:
            q = s.section(ix, s.x, s.remaining)
            q.test(s.x[ix])
            q.attempt(
                q.remaining,
                jump,
                min(36, 3 * len(ix) + 8),
                25,
                h=3.5e-13,
                stride=2.2e-12,
            )
    if len(ids) <= 21 and s.remaining > 175 * len(ids):
        # With the rest of the fit fixed, revisit a very flat coupled valley.
        q = s.section(ids, s.x, min(s.remaining, 108 * len(ids) + 280))
        q.test(s.x[ids])
        q.attempt(q.remaining, bfgs, delta=4.0e-8)
    if quick and texture is not None:
        indices, D = texture
        if len(indices) >= 12 and s.remaining > 195 * len(indices):
            from ._texture import revisit

            q = s.section(indices, s.x, s.remaining - 240)
            q.test(s.x[indices])
            q.attempt(q.remaining, revisit, D)
    return 13
