"""Short projected searches on a reliable chord or a rough surface."""

import numpy as np

from .._local import bfgs, line


def sweep(s):
    for _ in range(6):
        x = s.x.copy()
        u = 0.07
        shift = np.where(x >= 0.5, -u, u)
        order = np.argsort(-abs(s.batch(x + shift[:, None] * s.eye) - s.best))
        for j in order:
            line(s, s.x, s.best, s.eye[j], grid=6, keep=1, steps=4)


def scale(s, h=0.29, center=True):
    n = s.n
    x = np.full(n, 0.5) if center else s.x.copy()
    for i in range(25):
        u = h * 0.75**i
        y = s.batch(x + np.vstack([u * s.eye, -u * s.eye]))
        g = y[:n] - y[n:]
        g = -g * np.sqrt(n) / np.linalg.norm(g)
        t = u * np.geomspace(0.1, 3.1, 17)
        v = x + t[:, None] * g
        cost = s.batch(v)
        if cost.min() <= s.best or (center and i == 0):
            x = np.clip(v[cost.argmin()], 0.0, 1.0)
        else:
            x = s.x.copy()


def active(s, grid=8, steps=4, fraction=0.65, initial=0.022):
    """Rank the responsive coordinates again after every pass."""
    live = getattr(s, "responsive", None)
    if live is None or not len(live):
        return
    for turn in range(12):
        x = s.x.copy()
        u = initial if turn % 2 == 0 else 0.13
        shift = np.where(x[live] >= 0.5, -u, u)
        cost = abs(s.batch(x + shift[:, None] * s.eye[live]) - s.best)
        ids = live[np.argsort(-cost)[: max(3, round(fraction * len(live)))]]
        for j in ids:
            line(s, s.x, s.best, s.eye[j], grid=grid, keep=1, steps=steps)


def motion(s):
    if hasattr(s, "responsive"):
        return active(s, 5, 4, 1.0, 0.05)
    error, rough = s.chord_shape

    high = rough > 0.63 or (rough > 0.14 and error < 0.035)
    narrow = rough < 0.10 and error > 0.031
    total = s.remaining
    if s.n >= 70 and error > 0.035 and not high:
        # Leave room for estimating transversal gradients on large problems.
        total = min(total, 9 * s.n)
    if rough > 1.45 and s.n >= 62:
        total = min(total, 7 * s.n)
    if high:
        s.attempt(total, scale, h=0.29, center=rough < 1.5)
    elif narrow:
        return s.attempt(total, sweep)
    s.attempt(total, bfgs, economical=True, working_set=True, diagonal=0.06)


def inclined(s, resume):
    """Keep the inverse Hessian longer on steep smooth trends with a weak ripple."""
    from ._activity import ratios
    from ._modulation import possible

    error, rough = s.chord_shape
    eligible = 20 <= s.n <= 110 and 0.0005 < error < 0.018 and 0.0007 < rough < 0.045
    if not eligible and (not (0.0004 < error < 0.03 and rough < 0.01) or s.n < 20):
        return
    b, _c, u, e = np.median(ratios(s), axis=0)
    pilot_start = s.ne
    if eligible and -4.8 < b < -2.4 and u > -1.4 and e < -9.5:
        from ._beat import dense

        if dense(s):
            s.mixed_carrier = True
            return True
    if not (0.0004 < error < 0.03 and rough < 0.01) or s.n < 20:
        return
    if -4.75 < b < -2.85 and u > -0.85 and e < -9.0:
        # Compare a second basin after the first local fit reaches a plateau.
        # Charge the carrier pilot to this local search. A rejected
        # hypothesis must leave the allocation for later arms intact.
        spent = s.ne - pilot_start
        resume()
        cap = 49 * s.n - spent if s.n >= 70 else 2310
        s.attempt(cap, bfgs, economical=True, working_set=True, diagonal=0.06)
        if s.n < 70 and s.remaining > 40 * s.n:
            rng = np.random.default_rng(3471)
            restarts = 2 if s.n > 40 else 1
            for i in range(restarts):
                x = np.clip(
                    s.x + (0.12 if s.n <= 40 else 0.07) * rng.normal(size=s.n), 0.0, 1.0
                )
                q = s.section(np.arange(s.n), x, 45 * s.n)
                q.test(x)
                q.attempt(
                    43 * s.n - (spent if i == restarts - 1 else 0),
                    bfgs,
                    economical=True,
                    working_set=True,
                    diagonal=0.06,
                )
        return True
    if -11.0 < b < -5.85 and u > -0.7 and e < -3.6 and possible(s):
        if s.n >= 45:
            from ._chain import probe

            if s.attempt(17, probe, 90.0):
                return True
        if s.n >= 65:
            from ._steep import noisy

            if noisy(s):
                s.weak_sheet = True
                return True
        s.weak_carrier = True
        cap = min(8700, max(4550, 108 * s.n))
        s.attempt(
            cap,
            bfgs,
            economical=True,
            working_set=True,
            diagonal=0.00075 if s.n >= 70 else 0.06,
        )
        return True
    return False
