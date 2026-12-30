"""Seed local and structured fits using short projections and existing parents."""

import numpy as np
from scipy.interpolate import CubicSpline

from .._local import bfgs
from .._search import UnreliableModel


def smooth(s):
    # A strongly convex chord supports a quadratic trend. Distinguish
    # a small oscillating term from a smooth non-polynomial remainder.
    n = s.n
    if not 5 <= n <= 140 or s.remaining < 120 * n:
        return
    d = np.cos(1.719 * np.arange(n) + 0.73)
    t = np.linspace(-0.43, 0.43, 9)
    paid = getattr(s, "midpoint_value", None)
    reuse = (
        n > 16
        and paid is not None
        and s.population is not None
        and s.remaining > 151 * n
        and paid <= np.quantile(s.population.costs, 0.3)
    )
    if reuse:
        y = np.insert(s.batch(0.5 + t[t != 0, None] * d), 4, paid)
    else:
        y = s.batch(0.5 + t[:, None] * d)
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        return
    if (
        n >= 10
        and s.remaining > 150 * n
        and (
            reuse
            or y[4] <= np.min(y) + 0.0001 * np.ptp(y)
            or (n <= 16 and y[4] <= np.median(y))
        )
        and s.population is not None
        and y[4] <= np.quantile(s.population.costs, 0.3)
    ):
        from ._reference import detect, hunt

        basis = s.attempt(4, detect, y[4])
        if basis is not None and s.attempt(
            min(0.973 * s.remaining, 30100), hunt, basis, y[4]
        ):
            return True
    P = np.polynomial.polynomial.polyvander(t, 4)
    coef = np.linalg.lstsq(P, y, rcond=None)[0]
    power = coef[-1]
    quality = np.linalg.norm(y - P @ coef) / np.ptp(y)
    s.chord_residual = quality
    short = None
    s.early_mix = (
        17 <= n <= 108
        and s.population is not None
        and 1.3e-13 < quality < 4.0e-6
        and s.remaining > 235 * n
    )
    s.mixed_wave = (
        s.population is not None
        and 8 <= n <= 108
        and not s.early_mix
        and s.remaining > 245 * n
        and (
            (4.0e-6 < quality < 0.10 and power * 0.43**4 > 5.0e-5 * np.ptp(y))
            or 0.25 < quality < 0.90
        )
    )
    s.high_chain = (0.000008 if s.n <= 14 else 0.0001) < quality < (
        0.41 if s.n <= 14 else 0.18
    ) and power * 0.43**4 > (
        0.0012 if s.n <= 14 and quality < 0.0001 else 0.005
    ) * np.ptp(y)
    s.positive_trend = 0.002 < quality < 0.25 and coef[2] > 0
    s.fourth_wave = quality < 0.004 and power > 0.000002 * np.ptp(y)
    s.stiff_chord = (
        2.0e-12 < quality < (4e-06 if n < 14 else 1.65e-6)
        and 5.0e-10 < max(abs(coef[3:])) / np.ptp(y) < 0.002
        and coef[2] > 0
    )
    s.quadratic_chord = quality < 1.0e-11 and np.max(abs(coef[3:])) < 1.0e-8 * np.ptp(y)
    if (
        8 <= n <= 16
        and 0.006 < quality < 0.32
        and coef[2] * 0.43**2 > 0.12 * np.ptp(y)
        and s.remaining > 155 * n + 1200
    ):
        if s.budget >= 1500 * s.population.size:
            from ._activity import fast_envelope

            if s.attempt(104 * n + 1500, fast_envelope, d):
                return True
        else:
            s.envelope_pending = (d, None)
    if s.early_mix and s.budget >= 1500 * s.population.size:
        return
    if (
        s.quadratic_chord
        and s.population is not None
        and n >= 8
        and s.remaining > 20 * n
    ):
        from ._polynomial import sparse_model

        if s.attempt(min(s.remaining, 18 * n + 100), sparse_model, d, y):
            return True
    if 8 <= n < 40 and quality < 1.0e-11 and np.max(abs(coef[3:])) < 1.0e-8 * np.ptp(y):
        from ._polynomial import bounded

        if n > 16:
            s.attempt(min(300, 9 * n + 20), extrapolate, step=0.016, floor=0.002)
        if s.attempt(s.remaining, bounded):
            return True
    if quality < 1.0e-5 and power * 0.43**4 > 0.00012 * np.ptp(y):
        center = -coef[3] / (4 * power)
        quadratic = abs(coef[2] - 6 * power * center**2)
        if quadratic < 1.2 * power and (quality > 2.0e-10 or quadratic < 0.012 * power):
            if quality < 8.0e-14 and n >= 8:
                from ._section import projected_groups

                if s.attempt(17 * n + 110, projected_groups, d, y):
                    s.initial_section = True
                    return True
            return ridge(s, d, t, y, power, center, quality)
        if quality < 5.0e-11 and power * 0.43**4 > 2.0e-4 * np.ptp(y):
            s.exact_fourth = True
            from ._background import radial

            if n >= 8 and s.attempt(s.remaining, radial, d, t, y, 4):
                return True
            if s.exact_fourth and s.population is not None:
                from ._compressed import pooled, estimate

                if 8 <= n <= 12 and s.attempt(34 * n + 40, pooled):
                    s.exact_fourth = False
                    return True
                if (
                    17 <= n <= 64
                    and s.budget >= 1500 * s.population.size
                    and s.attempt(
                        min(3 * n * n + 95 * n + 250, 0.32 * s.remaining), estimate
                    )
                ):
                    s.exact_fourth = False
                    return True
    if 5.0e-10 < quality < 0.06 and n >= 16:
        coef6 = np.polynomial.polynomial.polyfit(t, y, 6)
        if coef6[-1] * 0.43**6 > 0.00001 * np.ptp(y) and np.linalg.norm(
            np.polynomial.polynomial.polyval(t, coef6) - y
        ) < 1.0e-10 * np.ptp(y):
            from ._background import radial

            if s.attempt(s.remaining, radial, d, t, y, 6):
                return True

    if (
        8 <= n <= 16
        and 0.052 < quality < 0.45
        and coef[2] > 0
        and s.remaining > 110 * n
    ):
        if s.attempt(61 * n + 80, coupled_center, y[4]):
            return True
    if (
        8 <= n <= 120
        and 0.014 < quality < 0.28
        and coef[2] * 0.43**2 > 0.18 * np.ptp(y)
        and s.remaining > 148 * n
    ):
        if n <= 16:
            from ._scatter import sparse_wave

            short = s.batch(0.5 + 0.0072 * np.arange(-2.0, 3.0)[:, None] * d)
            rough = np.linalg.norm(np.diff(short, 3))
            variation = np.linalg.norm(np.diff(short))
            if rough < 0.008 * variation:
                pass
            elif rough < 1.32 * variation:
                if s.attempt(42 * n + 80, sparse_wave):
                    return True
            else:
                from ._paired_phase import shifted

                if s.attempt(58 * n + 80, shifted):
                    return True
        else:
            s.harmonic_chord = True
    if 9 <= n <= 16 and 0.16 < quality <= 0.28 and s.remaining > 220 * n:
        from ._creases import discover

        if s.attempt(s.remaining, discover, d) is not None:
            return True
    if n > 16 or (
        s.budget < 1500 * s.population.size
        and (0.01 < quality < 0.04 or quality > 0.28)
    ):
        X = 0.5 + np.arange(-6.0, 7.0)[:, None] * 0.0072 * d
        if short is not None:
            gap = np.concatenate((s.batch(X[:4]), short, s.batch(X[9:])))
        else:
            gap = (
                np.insert(s.batch(X[np.arange(13) != 6]), 6, paid)
                if reuse
                else s.batch(X)
            )
        if not np.isfinite(gap).all():
            return
        first = np.linalg.norm(np.diff(gap))
        third = np.linalg.norm(np.diff(gap, 3))
        if first > 0 and quality > 1.0e-5:
            s.chord_shape = (quality, third / first)
            if (
                16 < n <= 60
                and 0.0035 < quality < 0.28
                and third < 0.29 * first
                and coef[2] * 0.43**2 > 0.12 * np.ptp(y)
                and np.linalg.norm(np.diff(gap, 5)) <= max(0.005 * first, 1.3 * third)
                and s.remaining > 155 * n + 1200
            ):
                if s.budget >= 1500 * s.population.size:
                    from ._activity import fast_envelope

                    if s.attempt(104 * n + 1500, fast_envelope, d, gap):
                        return True
                else:
                    s.envelope_pending = (d, gap)

            if (
                66 <= n <= 116
                and quality > 0.022
                and third > 0.61 * first
                and s.remaining > 258 * n
                and s.budget < 1500 * s.population.size
            ):
                s.rough_chord = y

            if (
                16 < n <= 120
                and 0.001 < quality < 0.12
                and 1.53 * first < third < 3.95 * first
                and np.ptp(gap) < 0.105 * np.ptp(y)
                and coef[2] > 0
                and s.remaining > 135 * n
            ):
                if n > 64 and s.budget >= 1500 * s.population.size:
                    from ._harmonic_moments import recover as moments

                    if s.attempt(37 * n, moments):
                        return True
                    s.long_probe = "_paired_phase"
                elif s.budget >= 1500 * s.population.size:
                    from ._paired_phase import shifted

                    if s.attempt(67 * n + 80, shifted):
                        return True
                else:
                    s.shifted_pending = True
            if (
                8 <= n <= 120
                and 0.032 < quality < 0.75
                and coef[2] * 0.43**2 > 0.14 * np.ptp(y)
                and 1.7 * first < third < 3.9 * first
                and 0.081 * np.ptp(y) < np.ptp(gap) < 0.71 * np.ptp(y)
                and s.remaining > 122 * n
            ):
                if n > 64 and s.budget >= 1500 * s.population.size:
                    s.long_probe = "_scatter"
                elif n <= 16 or s.budget >= 1500 * s.population.size:
                    from ._scatter import envelopes

                    if s.attempt(54 * n + 80, envelopes):
                        return True
                else:
                    if n > 64:
                        s.deferred_amplitude = True
                    else:
                        s.modulated_pending = True

            if (
                16 < n <= 120
                and 0.03
                < quality
                < (0.175 if n > 64 and s.budget < 1500 * s.population.size else 0.45)
                and coef[2] > 0
                and 0.42 * first < third < 2.1 * first
                and np.linalg.norm(np.diff(gap, 5)) > 1.35 * third
                and s.remaining > 120 * n
            ):
                if s.attempt(51 * n + 80, coupled_center, y[4]):
                    return True
            if (
                getattr(s, "harmonic_chord", False)
                and 0.15 * first < third < 1.35 * first
                and np.linalg.norm(np.diff(gap, 5)) < 1.35 * third
            ):
                if s.budget >= 1500 * s.population.size:
                    from ._scatter import sparse_wave

                    if s.attempt(48 * n + 80, sparse_wave):
                        return True
                else:
                    s.harmonic_pending = True
            s.bent_ripple = (
                0.003 < quality < 0.14
                and 0.08 * first < third < 2.2 * first
                and coef[2] * 0.43**2 > 0.12 * np.ptp(y)
                and np.ptp(gap) < 0.17 * np.ptp(y)
            )
            # Large higher differences identify a persistent oscillation.
            # Keep the full opening for smooth trends at both scales.
            s.fast_ripple = np.linalg.norm(np.diff(gap, 6)) > max(
                0.0003 * first, 0.1 * third
            )
        if (
            8 <= n <= 110
            and 0.29 < quality < 1.3
            and 0.11 * first < third < 1.53 * first
            and np.ptp(gap) > 0.34 * np.ptp(y)
            and s.remaining > 126 * n
        ):
            if n > 64 and s.budget >= 1500 * s.population.size:
                s.long_probe = "_profile"
            elif s.budget >= 1500 * s.population.size:
                from ._profile import fit as fit_profile

                if s.attempt(65 * n + 350, fit_profile):
                    return True
            else:
                s.profile_pending = True
        s.wide_scan = bool(
            third > 0.17 * first
            and np.ptp(gap) > 0.18 * np.ptp(s.population.costs)
            and np.linalg.norm(np.diff(y, 3)) > 0.9 * np.ptp(y)
        )
        if (
            9 <= n <= 16
            and quality > 0.17
            and third > 1.08 * first
            and s.remaining > 180 * n
        ):
            from ._creases import discover

            if s.attempt(s.remaining, discover, d) is not None:
                return True
        if (
            n >= 24
            and 0.001 < quality < 0.2
            and third < 0.35 * first
            and np.ptp(gap) < 0.065 * np.ptp(y)
            and s.remaining > 190 * n
        ):
            s.power_chain = True
        if (
            80 <= n <= 108
            and 246 * n <= s.remaining
            and quality > 0.175
            and (quality > 0.60 or third > 1.12 * first)
            and s.population is not None
            and s.budget < 1500 * s.population.size
        ):
            # A weak rough component can be obscured by much larger waves.
            # Compare a short chord to the broad range before spending a full
            # covariance allowance or fitting a dense interaction graph.
            w = s.batch(0.5 + (2.7e-6 * np.arange(-4.0, 5.0))[:, None] * d)
            norm = np.linalg.norm
            ratio = norm(np.diff(w, 3)) / max(norm(np.diff(w)), 1.0e-200)
            if 0.001 < ratio < 0.72 and norm(np.diff(w, 2)) < 0.00015 * np.ptp(y):
                from ._coupled_axes import screen

                s.interleaved = screen(s)
                if s.interleaved:
                    return
        if (
            n > 16
            and quality > 0.175
            and (third > 1.12 * first or (quality > 0.6 and third > 0.61 * first))
            and np.ptp(gap) > 0.347 * np.ptp(y)
            and s.remaining > 180 * n
        ):
            from ._creases import detect_ridges, discover

            if detect_ridges(s, d):
                if s.attempt(s.remaining, discover) is not None:
                    return True
            else:
                from ._edges import train

                arc = s.batch(0.5 + (np.arange(-4, 5) * 0.0005)[:, None] * d)
                if 0.004 * np.linalg.norm(np.diff(arc)) < np.linalg.norm(
                    np.diff(arc, 3)
                ) < 0.53 * np.linalg.norm(np.diff(arc)) and np.ptp(
                    arc
                ) > 0.008 * np.ptp(y):
                    if s.attempt(s.remaining, train):
                        return True
        if n >= 16 and 0.00001 < quality < 0.16 and third < 0.018 * first:
            from ._background import periodic

            if s.attempt(s.remaining, periodic):
                return True
        if third < 0.009 * first and quality < 0.027 and n >= 6 and s.budget >= 720 * n:
            if (
                quality > 0.001
                and s.population.size >= n
                and abs(power) * 0.43**4 > 0.054 * np.ptp(y)
                and n > 16
            ):
                s.attempt(
                    24 * n + 40, bfgs, economical=True, working_set=True, diagonal=0.03
                )
                return True
            return accelerate(s)
        if n > 16:
            return
    second = np.diff(y, 2)
    if not np.isfinite(y).all() or np.min(second) < 0.036 * np.ptp(y) or np.ptp(y) <= 0:
        return
    ratio = np.linalg.norm(np.diff(second)) / np.ptp(y)
    if 0.002 < ratio < 0.035:
        from ._fractional import find

        if s.attempt(52 * n, find, compact=True):
            return True
        s.attempt(15 * n, bfgs, economical=True)
        return s.attempt(85 * n, find)
    if ratio < 0.002 and np.isfinite(s.population.costs).all():
        return fit(s, int(1.5 * (n + 1) * (n + 2) / 2))


def fit(s, shots=114, seed=705, use=True):
    n = s.n
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(n)
    if use:
        a = s.population
        lhs = a.points - 0.5
        rhs = a.costs
    else:
        lhs = np.empty((0, n))
        rhs = np.empty(0)
    P = rng.uniform(-0.5, 0.5, (max(0, shots - len(lhs)), n))
    X = np.vstack([lhs, P])
    Y = np.r_[rhs, s.batch(0.5 + P)]
    D = np.column_stack([np.ones(len(X)), X, X[:, i] * X[:, j]])
    w = np.ones(len(X))
    for _ in range(5):
        p = np.linalg.lstsq(D * w[:, None], Y * w, rcond=None)[0]
        e = np.abs(Y - D @ p)
        w = np.sqrt(
            np.minimum(1.0, max(1.0e-30, np.median(e)) / np.maximum(e, 1.0e-30))
        )
    H = np.zeros((n, n))
    H[i, j] = p[1 + n :]
    H += H.T
    vals, U = np.linalg.eigh(H)
    if vals[-1] <= 0 or np.median(e) > 0.004 * np.ptp(Y):
        return
    g = p[1 : n + 1]
    a = np.full(s.n, 0.5)
    for cut in [1.0e-9, 0.002, 0.05]:
        keep = vals > cut * max(vals)
        x = a - U[:, keep] @ ((U[:, keep].T @ g) / vals[keep])
        v = s.test(x)
        if np.all(keep):
            break
    if v == s.best and min(vals) > 0.02 * max(vals):
        s.attempt(44 * n, bfgs)
    return True


def estimate(y, scale=0.008):
    k = len(y)
    g = np.linspace(0.0, 1, k)
    Z = CubicSpline(g, y)
    grid = np.linspace(0.0, 1.0, 12 * (k - 1) + 1)
    a = Z(grid)
    a -= a.mean()
    a /= np.max(abs(a))
    m = len(a)
    t = np.fft.irfft(np.fft.rfft(a, 2 * m) ** 2, 2 * m)[: 2 * m - 1]
    j = np.arange(int(0.06 * m), int(0.94 * m))
    v = np.r_[0, np.cumsum(a * a)]
    e = v[np.minimum(m, 2 * j + 1)] - v[np.maximum(0, 2 * j + 1 - m)]
    e0 = (e - t[2 * j]) / np.maximum(1.0e-25, e)
    score = e0 + scale * (1 - e / v[-1])
    i = np.argmin(score)
    return grid[j[i]], e0[i]


def center(s, i, x, steps=5, k=47, tol=0.1, off=3):
    u = s.eye[i]
    base = x.copy()
    base[i] = 0
    y = s.batch(base + np.linspace(0.0, 1.0, k)[:, None] * u)
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        return
    t, err = estimate(y)
    if err > tol:
        return
    ratios = np.linspace(0.19, 0.87, off)
    rho = min(t, 1 - t, 0.24)
    v = t
    for it in range(steps):
        h = min(2.0e-6, 1.0e-6 / 10**it)
        z = rho * np.roll(ratios, it)
        shifts = np.r_[z, -z]
        vals = s.batch(base + (t + shifts)[:, None] * u)
        delta = vals[:off] - vals[off:]
        if np.linalg.norm(delta) < 2.0e-13 * np.ptp(y):
            break
        g = (s.batch(base + (t + z + h)[:, None] * u) - vals[:off]) / h
        step = 0.5 * (delta @ g) / (g @ g)
        t -= step
        if abs(step) < 4.0e-15:
            break
    if abs(t - v) > 0.01 or np.linalg.norm(delta) > 0.001 * np.ptp(y):
        return
    return t


def confirmed(s, i, x, **kw):
    """Check a putative axis of symmetry with the other coordinates changed."""
    t = center(s, i, x, **kw)
    if t is None or not 0.0 < t < 1.0:
        return
    u = 0.19 + 0.62 * ((np.arange(1, s.n + 1) * 0.618033988749895) % 1.0)
    u[i] = t
    off = min(0.19, t, 1.0 - t) * np.array([0.12, 0.47, 0.88])
    a, b = s.batch(u + np.r_[off, -off][:, None] * s.eye[i]).reshape(2, -1)
    width = np.ptp(np.r_[a, b])
    if width > 0 and np.max(abs(a - b)) <= 3.0e-5 * width:
        return t


def mirrors(s, k=47, steps=5, off=3, trial=3):
    X = [np.full(s.n, a) for a in [0.5, 0.08, 0.92]]
    out = np.full(s.n, 0.5)
    for i in range(s.n):
        for z in X[: (trial if i > 0 else 1)]:
            fn = confirmed if i == 0 else center
            v = fn(s, i, z, k=k, steps=steps, off=off)
            if v is not None:
                break
        if v is None:
            raise UnreliableModel
        out[i] = v
    return s.test(out)


def mirror_try(s):
    if not 6 <= s.n <= 105 or s.remaining < 167 * s.n:
        return
    old = s.best
    if (
        s.n <= 18
        and getattr(s, "chord_residual", 0.0) > 0.057
        and (
            confirmed(s, 0, np.full(s.n, 0.03)) is not None
            or confirmed(s, 1, np.full(s.n, 0.96)) is not None
        )
    ):
        from ._motion import scale

        s.attempt(22 * s.n + 60, scale)
        value = s.attempt(106 * s.n, vertex, s.x)
        if value is not None and value < old:
            return True
    value = mirrors(s)
    return value < old


def ridge(s, d, t, y, power, center, quality):
    # Estimate a dominant fourth-power projection from its cubic term.
    # A gradient at the far end estimates the normal cheaply. Keep
    # the next steps tangent to the inferred flat section.
    from ._section import cross

    n = s.n
    j = 0 if center > 0 else -1
    h = 1.7e-6
    x = 0.5 + t[j] * d
    g = (s.batch(x + h * s.eye) - y[j]) / h
    w = g / (4 * power * (t[j] - center) ** 3)
    if abs(w @ d - 1) > 0.15:
        return
    norm = w @ w
    z = 0.5 + center * w / norm
    if np.max(abs(z - 0.5)) > 0.49:
        return
    c = s.test(z)
    for _ in range(4):
        if getattr(s, "early_mix", False) and s.ne >= 0.0076 * s.budget:
            break
        r = (s.batch(z + 1.0e-5 * s.eye) - c) / 1.0e-5
        direction = r - w * (r @ w) / norm
        direction /= np.linalg.norm(direction)
        step = 0.038
        val = s.test(z - step * direction)
        curvature = (val - c + step * (r @ direction)) / (step * step)
        length = min(0.25, 0.5 * (direction @ r) / curvature) if curvature > 0 else step
        z = z - length * direction
        if np.max(abs(z - 0.5)) > 0.499:
            break
        c = s.test(z)
    if quality > 1.0e-10 and n > 16 and s.budget >= 720 * n:
        return accelerate(s)
    pure = quality < 2.0e-14 or np.mean(abs(w) > 0.001 * max(abs(w))) < 0.83
    if not getattr(s, "early_mix", False) and quality < 1.0e-10 and (pure or n < 65):
        s.initial_section = bool(s.attempt(52 * n + 140, cross))
    return True


def accelerate(s):
    limit = 29 * s.n + 40
    if getattr(s, "early_mix", False):
        limit = (
            min(limit, max(0, int(0.0101 * s.budget - s.ne)))
            if s.budget < 1500 * s.population.size
            else 0
        )
    if s.n > 16 and getattr(s, "envelope_pending", None) is not None:
        limit = min(limit, max(0, int(0.011 * s.budget) - s.ne))
    s.attempt(limit, fast)
    return True


def fast(s):
    s.attempt(9 * s.n + 20, extrapolate, step=0.016, floor=0.002)
    return bfgs(s, economical=True, working_set=True, diagonal=0.002)


def extrapolate(s, step=0.03, floor=0.03):
    x = np.full(s.n, 0.5)
    y = s.test(x)
    h = step
    plus = s.batch(x + h * s.eye) - y
    minus = s.batch(x - h * s.eye) - y
    g = (plus - minus) / (2 * h)
    diagonal = (plus + minus) / h**2
    peak = np.max(np.abs(diagonal))
    if not peak > 1.0e-30:
        return
    inverse = np.diag(1.0 / np.maximum(diagonal, floor * peak))
    for i in range(42):
        p = -(inverse @ g)
        p = np.where(
            ((x < 1.0e-12) & (p < 0)) | ((x > 1.0 - 1.0e-12) & (p > 0)), 0.0, p
        )
        if not (g @ p < 0):
            return
        p /= max(1.0, np.max(abs(p)) / 0.41)
        delta = np.clip(x + p, 0.0, 1.0) - x
        a = g @ delta
        v = s.test(x + delta)
        b = v - y - a
        r = min(3.0, max(0.015, -0.5 * a / b)) if b > 0 else 0.5
        trial = np.clip(x + r * delta, 0.0, 1.0)
        y1 = s.test(trial)
        if v < y1:
            trial = x + delta
            y1 = v
        if not y1 < y:
            for j in range(1, 6):
                trial = np.clip(x + 0.5**j * r * delta, 0.0, 1.0)
                y1 = s.test(trial)
                if y1 < y:
                    break
            else:
                return
        d = trial - x
        x = trial
        y = y1
        h1 = 0.002 if i < 4 else 0.00012
        dx = np.where(x < 0.5, h1, -h1)
        q = (s.batch(x + dx[:, None] * s.eye) - y) / dx - 0.5 * diagonal * dx
        change = q - g
        g = q
        c = d @ change
        if c > 1.0e-30:
            v = inverse @ change
            inverse += (
                (1.0 + change @ v / c) * np.outer(d, d)
                - np.outer(d, v)
                - np.outer(v, d)
            ) / c


def vertex(q, t):
    v = np.where(t < 0.5, 0.995, 0.005)
    n = q.n
    I = q.eye
    z = t.copy()
    ix = np.arange(n)
    for phase in range(5):
        if not len(ix):
            break
        X = v if phase < 2 else np.where(z < 0.5, 0.93, 0.07)
        h = 0.0007 if phase < 3 else 0.00033
        sites = (
            X
            + (z[ix, None, None] - X[ix, None, None] + np.array([-h, 0.0, h])[:, None])
            * I[ix, None, :]
        )
        Y = q.batch(sites.reshape(-1, n)).reshape(-1, 3)
        g = Y[:, 2] - Y[:, 0]
        b = Y[:, 2] + Y[:, 0] - 2 * Y[:, 1]
        d = 0.5 * h * g / np.where(abs(b) > 0, b, 1.0)
        z[ix] -= np.clip(d, -0.034, 0.034)
        ix = ix[abs(d) > 2.0e-8]
    live = np.arange(n)
    h = 1.0e-6
    for it in range(2):
        if len(live) == 0:
            break
        noise = np.where(z < 0.5, 0.95, 0.05)
        off = np.minimum(np.minimum(z, 1 - z) * 0.72, 0.037 + it * 0.013)
        X = (
            noise
            + (
                z[live, None, None]
                - noise[live, None, None]
                + off[live, None, None] * np.array([-1.0, 1.0, 1.0])[:, None]
                + np.array([0.0, 0.0, h])[:, None]
            )
            * I[live, None, :]
        )
        Y = q.batch(X.reshape(-1, n)).reshape(-1, 3)
        g = Y[:, 2] - Y[:, 1]
        d = 0.5 * h * (Y[:, 1] - Y[:, 0]) / np.where(g != 0.0, g, 1.0)
        good = (abs(d) < 1.0e-3) & (g != 0.0) & (off[live] > 0)
        z[live[good]] -= d[good]
        if it == 0:
            live = live[abs(d) > 1.0e-10]
        else:
            live = live[(abs(d) > 1.0e-8) | (~good)]

    # At a bound the two clipped samples can coincide, making an
    # apparent symmetry uninformative. Refit those axes independently.
    clipped = np.flatnonzero((z <= 0.0) | (z >= 1.0))
    for i in np.union1d(live, clipped):
        for x in [0.5, 0.08, 0.92]:
            v = center(q, i, np.full(q.n, x))
            if v is not None:
                z[i] = v
                break
        if v is None:
            raise UnreliableModel
    return q.test(z)


def early_mirror(s):
    # A symmetric line search can also work at a distant anchor. Terms
    # smooth out as the neighbors move away from their own centers.
    quality, rough = s.chord_shape
    if quality < 0.03 or rough < 0.42 or s.n > 115:
        return
    x = np.full(s.n, 0.5)
    if confirmed(s, 0, x) is None and (
        confirmed(s, 0, np.full(s.n, 0.03)) is None
        and confirmed(s, 1, np.full(s.n, 0.96)) is None
    ):
        return
    from ._motion import scale

    s.attempt(12 * s.n + 78, scale)
    old = s.best
    val = vertex(s, s.x)
    return bool(val < old)


def squared_sum(s, y, ids=None, radius=0.287):
    """A quadratic applied to an additive response induces rank-one cross terms.

    With independent displacements and a shared scalar background a, a single
    change is 2*a*x + x*x. Half the interaction of two changes is x_i*x_j.
    Three pair products therefore imply three estimates of the same a squared.
    """
    if ids is None:
        ids = np.arange(3) * s.n // 3
    u = radius * s.eye[ids]
    E = s.batch(0.5 + u) - y
    C = 0.5 * (s.batch(0.5 + u + np.roll(u, -1, axis=0)) - E - np.roll(E, -1) - y)
    if not (max(abs(C)) > 1.0e-9 * max(abs(E)) and min(abs(C)) > 1.0e-6 * max(abs(C))):
        return
    S = C * np.roll(C, 1) / np.roll(C, -1)
    if np.min(S) <= 0:
        return
    W = 0.25 * (E - S) ** 2 / S
    if not np.isfinite(W).all() or max(W) < 0.01 * max(abs(E)):
        return
    return np.ptp(W) < 1.0e-7 * max(W)


def gradient_seed(s, H=0.29, ratio=0.75, steps=5, cost=6, lo=0.125, hi=2.9):
    n = s.n
    x = np.full(n, 0.5)
    for j in range(steps):
        u = H * ratio**j
        y = s.batch(x + np.vstack([u * s.eye, -u * s.eye]))
        g = y[:n] - y[n:]
        g = -g * np.sqrt(n) / np.linalg.norm(g)
        t = u * np.geomspace(lo, hi, cost)
        s.batch(x + t[:, None] * g)
        x = s.x
    return x


def axis_seed(s, K=11):
    x = np.full(s.n, 0.5)
    y = s.test(x)
    for j in range(s.n):
        z = np.linspace(0.1, 0.9, K)
        if K % 2:
            z = np.delete(z, K // 2)
        X = x + (z - 0.5)[:, None] * s.eye[j]
        Y = s.batch(X)
        if min(Y) < y:
            x = X[Y.argmin()]
            y = min(Y)
    return x


def coupled_center(s, mid):
    if not squared_sum(s, mid):
        return
    seed = axis_seed(s) if s.n <= 14 else gradient_seed(s)
    old = s.best
    value = vertex(s, seed)
    return value < old
