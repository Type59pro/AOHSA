"""Track a narrow basin masked by a slowly varying background.

Estimate the direction from the asymmetry of opposite high differences.
Short local descents keep independent incumbents while sharing the budget.
"""

import numpy as np
from .._local import bfgs
from .._search import UnreliableModel
from ._activity import sharp
from ._lift import cone2


def compatible(s):
    rng = np.random.default_rng(322)
    U = rng.choice([-1.0, 1.0], (4, s.n))
    t = np.linspace(-0.45, 0.45, 31)
    y = s.batch((0.5 + t[None, :, None] * U[:, None, :]).reshape(-1, s.n)).reshape(
        4, -1
    )
    w = np.ptp(y, axis=1)
    if min(w) <= 0:
        return False
    lo, hi = (
        np.median(np.max(abs(np.diff(y, n=p, axis=1)), axis=1) / w) for p in [3, 22]
    )
    return 7.0e-5 < lo < 0.04 and 0.00046 < hi < 8.0


def arrows(s, mid, span, count, div=45, powers=(22, 28, 32), seed=7161):
    n = s.n
    rng = np.random.default_rng(seed)
    D = rng.choice([-1.0, 1.0], (count, n))
    t = np.linspace(-1.0, 1.0, div)
    X = mid + t[None, :, None] * (D * span)[:, None, :]
    Y = s.batch(X.reshape(-1, n)).reshape(count, div)
    spectra = []
    for p in powers:
        w = np.diff(Y, n=p, axis=1)
        l = w.shape[1] // 2
        for skip in (1, min(3, l - 1)):
            a = np.linalg.norm(w[:, l + skip :], axis=1)
            b = np.linalg.norm(w[:, : l + 1 - skip], axis=1)
            floor = np.mean(a + b) * 1.0e-9
            z = np.log((a + floor) / (b + floor))
            v = np.linalg.lstsq(D, z, rcond=None)[0]
            if np.linalg.norm(v) > 0:
                spectra.append(v / np.linalg.norm(v))
    if len(spectra) < 4:
        raise UnreliableModel
    u = np.mean(spectra, axis=0)
    if np.linalg.norm(u) < 0.7:
        raise UnreliableModel
    u /= span
    u /= np.linalg.norm(u)
    return u


def narrow(s):
    if not compatible(s):
        return
    n = s.n
    for seed in (7161, 1931):
        u = arrows(s, 0.5, 0.496, n * 5, 41, (24, 28, 32), seed)
        x = np.clip(0.5 + 0.065 * np.sqrt(n) * u, 0.32, 0.68)
        v = arrows(
            s, x, np.minimum(x, 1.0 - x) - 0.004, n * 6, 37, (22, 26, 30), seed + 1098
        )
        x = np.clip(x + 0.192 * np.sqrt(n) * v, 0.04, 0.96)
        q = s.section(np.arange(n), x, s.remaining)
        q.test(x)
        q.attempt(120 * n, bfgs, economical=True, working_set=True)
        q.attempt(60 * n, cone2, 14)
        # A long step can reach a different sharp basin. Do not use
        # that as evidence for a center in the estimated direction.
        if (
            sharp(q)
            and q.best <= s.best
            and np.linalg.norm(q.x - x) < 0.156 * np.sqrt(n)
        ):
            return True
        if s.remaining < 620 * n:
            break
