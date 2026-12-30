"""Fit a sinusoid multiplied by a quadratic along each latent axis."""

import numpy as np
from scipy.linalg import eig
from scipy.optimize import minimize_scalar

from .._local import bfgs, curvature
from .._search import UnreliableModel


def basis(s, v=1.8e-5, high=True, seed=2350):
    rng = np.random.default_rng(seed)
    locations = rng.uniform(0.17, 0.83, (3, s.n))
    mats = np.stack([curvature(s, x, v)[0] for x in locations])
    if high:
        mats = (4 * mats - np.stack([curvature(s, x, 2 * v)[0] for x in locations])) / 3
    mats = mats / np.linalg.norm(mats, axis=(1, 2))[:, None, None]
    best = np.inf
    U = None
    for a, b in [(mats[i], mats[i - 1]) for i in range(3)] + [
        (mats[0] + mats[1], mats[1] - mats[2]),
        (mats[0] - mats[1], mats[1] + mats[2]),
    ]:
        vals, E = eig(a, b)
        if np.max(abs(vals.imag)) > 1.0e-7:
            continue
        E = E.real
        E /= np.linalg.norm(E, axis=0)
        frames = E.T @ mats @ E
        idx = np.arange(s.n)
        frames[:, idx, idx] = 0
        er = np.linalg.norm(frames)
        if er < best and np.linalg.cond(E) < 100:
            best = er
            U = E.T
    if U is None:
        raise UnreliableModel
    return U, best


def correct(s, D, detail=False, step=0.03, seed=3261):
    # A mixed difference vanishes in a true separated frame. Linearize
    # its change under off-diagonal movements of the measured directions.
    n = s.n
    x = np.random.default_rng(seed).uniform(0.33, 0.67, n)
    eye = D
    h = 1.5e-6
    center = s.test(x)
    grad = (s.batch(x + h * eye) - s.batch(x - h * eye)) / (2 * h)
    rows = []
    slopes = []
    samples = np.array([step, -0.79 * step])
    for a in samples:
        p = x + a * eye
        rows.append(s.batch(p) - center)
        slopes.append(
            ((s.batch(p + h * eye) - s.batch(p - h * eye)) / (2 * h) - grad) / a
        )
    S = np.array(slopes)
    i, j = np.triu_indices(n, 1)
    obs = []
    jac = []
    flexible = getattr(s, "quick_frame", False) and s.n >= 24
    idx = np.arange(len(i))
    fit = np.zeros((len(i), 2))
    for k, l in (
        [(0, 0), (1, 1), (1, 0), (0, 1)]
        if flexible
        else [(0, 0), (1, 0), (0, 1), (1, 1)]
    ):
        v = np.zeros(len(i))
        u = i[idx]
        w = j[idx]
        v[idx] = (
            s.batch(x + samples[k] * eye[u] + samples[l] * eye[w])
            - center
            - rows[k][u]
            - rows[l][w]
        ) / (samples[k] * samples[l])
        obs.append(v)
        jac.append([S[l, j], S[k, i]])
        if len(obs) < (2 if flexible else 4):
            continue
        J = np.array(jac).transpose(2, 0, 1)[idx]
        F = np.array(obs).T[idx]
        fit[idx] = (np.linalg.pinv(J) @ F[:, :, None]).squeeze(2)
        if len(obs) >= 3 and flexible:
            break
        if flexible:
            h = np.linalg.svd(J, compute_uv=False)
            idx = idx[
                (h[:, 1] < 0.025 * h[:, 0]) | (np.abs(fit[idx]).max(axis=1) > 1.0e-4)
            ]
            if not len(idx):
                break
    E = np.zeros((n, n))
    E[i, j] = fit[:, 0]
    E[j, i] = fit[:, 1]
    Y = np.linalg.solve(s.eye + E, D)
    return Y / np.linalg.norm(Y, axis=1)[:, None], np.max(abs(E))


def curve(s, u, w, grid=86, keep=6, debug=False, *, wide=False):
    # u translates only one inferred scalar coordinate, w is its dual.
    cap = 0.5 * np.sum(abs(w))
    inside = 0.49 / max(abs(u))
    center = np.full(s.n, 0.5)
    top = (
        min(0.95 * cap, 1.20 * np.linalg.norm(w))
        if wide
        else min(0.93 * cap, 0.80 * np.linalg.norm(w))
    )
    radius = min(top, inside)
    pieces = [(-radius, radius, center, 0.0)]
    for sign in [-1, 1]:
        L = radius
        while L + 1.0e-9 < top:
            c = (L + inside) / (cap + inside)
            R = min(top, 2 * cap * c - L)
            if R - L < 1.0e-8:
                raise UnreliableModel
            a, b = sorted([sign * L, sign * R])
            base = center + 0.5 * sign * c * np.sign(w) - sign * c * cap * u
            pieces.append((a, b, base, 0.0))
            L = R
    pieces.sort(key=lambda p: p[0])
    T = []
    Y = []
    shift = None
    for i, (l, r, x, _) in enumerate(pieces):
        t = np.linspace(l, r, max(3, round(grid * (r - l) / (2 * top)) + 1))
        y = s.batch(x + np.outer(t, u))
        off = 0 if shift is None else shift - y[0]
        y += off
        shift = y[-1]
        pieces[i] = (l, r, x, off)
        T.extend(t[:-1])
        Y.extend(y[:-1])
    T = np.array(T + [t[-1]])
    Y = np.array(Y + [y[-1]])
    if not np.isfinite(Y).all():
        raise UnreliableModel
    limits = np.array([p[1] for p in pieces])

    def trial(t):
        _, _, p, off = pieces[np.searchsorted(limits, t)]
        return s.test(p + u * t) + off

    loc = np.flatnonzero((Y[1:-1] <= Y[2:]) & (Y[1:-1] < Y[:-2])) + 1
    if not len(loc):
        return T[np.argmin(Y)]
    candidates = loc[np.argsort(Y[loc])]
    baseline = Y.min()
    best = baseline
    best_t = T[Y.argmin()]
    for i in candidates[:keep]:
        if Y[i] > baseline + 0.25 * np.ptp(Y):
            break
        result = minimize_scalar(
            trial,
            bounds=(T[i - 1], T[i + 1]),
            method="bounded",
            options={"xatol": 1.0e-9, "maxiter": 11},
        )
        if result.fun < best:
            best_t = result.x
            best = result.fun
    return best_t


def carrier(y, details=False):
    n = len(y)
    t = np.arange(n) - n // 2
    x = t / (n // 2)
    A = np.column_stack((np.ones(n), x, x * x))
    y = (y - y[n // 2]) / np.ptp(y)
    z = np.diff(y, n=3)
    if abs(z).max() < 1.0e-6:
        raise UnreliableModel
    # Repeated conjugate roots annihilate the sinusoid and its envelope.
    a, b, c, d, e, f, g = np.lib.stride_tricks.sliding_window_view(z, 7).T
    R = np.column_stack([a + g + 3 * (c + e), -3 * (b + f) - 6 * d, 3 * (c + e), -d])
    G = R.T @ R
    poly = np.bincount(
        np.add.outer(np.arange(4), np.arange(4)).ravel(), weights=G.ravel()
    )
    roots = np.roots((np.arange(1, 7) * poly[1:])[::-1])
    r = roots.real[abs(roots.imag) < 1.0e-6]
    r = r[abs(r) < 1.997]
    if not len(r):
        raise UnreliableModel

    def fit(w):
        W = np.column_stack((A, np.cos(w * t)[:, None] * A, np.sin(w * t)[:, None] * A))
        coef = np.linalg.lstsq(W, y, rcond=None)[0]
        return coef, W, W @ coef - y

    err = np.inf
    for alpha in r:
        w = np.arccos(alpha / 2)
        co, W, e = fit(w)
        if np.max(abs(e)) < err:
            err = np.max(abs(e))
            freq = w
    for _ in range(12):
        co, W, e = fit(freq)
        # Variable projection keeps the linear trends at their optimum.
        J = t * (-W[:, 6:] @ co[3:6] + W[:, 3:6] @ co[6:])
        d = J - W @ np.linalg.lstsq(W, J, rcond=None)[0]
        delta = d @ e / (d @ d)
        if abs(delta) < 1.0e-13:
            break
        freq -= np.clip(delta, -0.1, 0.1)
    co, W, e = fit(freq)
    root = -co[1] / (2 * co[2])
    return root, np.max(abs(e)), freq, co[2]


def stable(s):
    """Check a large initial second difference at half the same spacing."""
    if not hasattr(s, "bend_site"):
        return True
    x, step, y, curv = s.bend_site
    left, right = s.batch([x - 0.5 * step, x + 0.5 * step])
    return abs(4 * ((left - y) + (right - y)) - curv) < 0.04 * abs(curv)


def frame(s, *, quick=False):
    result = None
    for i, h in enumerate([1.2e-5, 7.5e-6, 4.8e-6]):
        pair = s.attempt(s.remaining, basis, h, False, 2350 + 1207 * i)
        if pair is not None and (result is None or pair[1] < result[1]):
            result = pair
            if result[1] < 1.0e-3:
                break
    if result is None or result[1] > 0.01:
        raise UnreliableModel
    D = result[0]
    D, k = correct(s, D)
    if k > (1.0e-3 if quick else 1.0e-5):
        D, k = correct(s, D, False, 0.041, 1169)
    if k > 1.0e-3:
        raise UnreliableModel
    # Validate additive coordinates with measurements outside the design.
    center = np.full(s.n, 0.5)
    y = s.test(center)
    v = np.random.default_rng(431).uniform(-0.048, 0.048, (2, s.n))
    for r in v:
        p = r[:, None] * D
        parts = s.batch(center + p) - y
        full = s.test(center + p.sum(axis=0)) - y
        if not np.isfinite(parts).all() or not np.isfinite(full):
            raise UnreliableModel
        if abs(full - parts.sum()) > (1.0e-3 if quick else 1.0e-4) * max(
            1.0e-25, np.max(abs(parts))
        ):
            raise UnreliableModel
    return D


def demod(s, D, check):
    center = np.full(s.n, 0.5)
    count = 15
    t = np.arange(-count, count + 1)
    shift = []
    for w in D:
        choice = []
        for h in (
            [0.00345, 0.0055, 0.0088] if (shift or not check) else [0.00345, 0.0055]
        ):
            y = s.batch(center + np.outer(h * t, w))
            if not np.isfinite(y).all() or np.ptp(y) <= 0:
                return
            try:
                root, e, freq, quad = carrier(y)
            except (UnreliableModel, FloatingPointError, np.linalg.LinAlgError):
                continue
            if quad <= 0 or not 0.35 < freq < 2.95:
                continue
            choice.append((e, root * h * count))
            if e < 1.0e-7:
                break
        if not choice:
            return
        e, d = min(choice)
        if e > 1.0e-4 or abs(d) > 1.5:
            return
        shift.append(d)
    loc = center + np.array(shift) @ D
    if min(loc) < -0.01 or max(loc) > 1.01:
        return
    s.test(loc)
    return True


def scan(s, D, *, wide=False):
    W = np.linalg.inv(D).T
    shifts = np.array(
        [curve(s, u, w, 97 if wide else 90, 10, wide=wide) for u, w in zip(D, W)]
    )
    s.test(0.5 + shifts @ D)
    return True


def compact(s, groups):
    """Recover additive directions using three one-sided stencils per group."""
    from ._scatter import modes, readout, advance
    from ._fold import segmented, finish

    n = s.n
    D = np.zeros((n, n))
    opts = np.zeros((n, 3))
    options = [None] * n
    mode = 0
    for ix in groups:
        q = s.section(ix, np.full(n, 0.5), s.remaining)
        U, _loss = modes(q, h=4.5e-7, strict=0.003)
        if mode != 2:
            vals = q.attempt(q.remaining, readout, U, 0.00355, 6, 0.0052, 0.003)
            if vals is not None and np.max(vals[:, 0]) < 0.018:
                mode = 1
                opts[ix] = vals
            elif mode == 1:
                return
            else:
                # Distinguish folded lines from unresolved oscillations.
                from ._sheet import bracket

                a = s.attempt(615, bracket)
                if a is None:
                    return
                b = s.attempt(615, bracket, 1337)
                if b is None:
                    return
                level = abs(a[2][1] - a[2][0])
                if abs(abs(b[2][1] - b[2][0]) - level) > 1.0e-6 * level:
                    return
                mode = 2
        if mode == 2:
            V = np.linalg.inv(U).T
            size, span = (89, 0.86) if n <= 36 else (99, 0.78)
            opts[ix, 1] = [
                segmented(q, u, w, size, span, options=options, index=j)
                for j, u, w in zip(ix, U, V)
            ]
        x = s.x.copy()
        x[ix] = 0.5 + opts[ix, 1] @ U
        s.test(x)
        D[np.ix_(ix, ix)] = U
    if mode == 1:
        advance(s, D, opts)
    else:
        # The raw frame can be a little worse than one of the partial
        # iterates. Refine the full frame with a separate incumbent.
        z = 0.5 + opts[:, 1] @ D
        q = s.section(np.arange(n), z, s.remaining)
        q.test(z)
        finish(q, D)
        s.alternatives = (D, options)
    return mode


def work(s, groups):
    if s.n >= 12:
        mark = s.attempt(min(0.805 * s.remaining, 209 * s.n + 1500), compact, groups)
        if mark == 2 and getattr(s, "alternatives", None) and s.remaining > 50 * s.n:
            from ._fold import improve

            D, options = s.alternatives
            s.attempt(min(s.remaining, 80 * s.n), improve, D, options)
        if mark is not None:
            return mark
    mode = 0
    for ix in groups:
        q = s.section(ix, s.x, s.remaining)
        D = frame(q)
        if mode != 2:
            if q.attempt(q.remaining, demod, D, mode == 0):
                mode = 1
                continue
            if mode == 1:
                return
        mode = 2
        scan(q, D)
    return mode


def regular(s):
    # One large second difference might have crossed a jump. Look for
    # stable curvature independently at a second position before fitting.
    base = 0.5 + 0.13 * np.cos(1.12 + 2.44 * np.arange(s.n))
    v = 0.000012 * np.sin(0.58 + 2.18 * np.arange(s.n))
    y = s.batch(base + np.arange(-2.0, 3.0)[:, None] * v)
    r = np.diff(y, 2)
    return np.isfinite(y).all() and np.ptp(r) < 0.04 * abs(r[1])


def explore(s, tasks):
    groups = sorted([g.indices for g in tasks], key=len)
    sizes = np.array(list(map(len, groups)))
    if len(groups) < 2 or min(sizes) < 2 or max(sizes) > 22:
        return
    strength = np.array([g.contrast for g in tasks])
    if min(strength) < 0.002 * max(strength) or not max(strength) > 0:
        return
    ratio = getattr(
        s, "initial_bend", 1.0e-6 * np.linalg.norm(strength)
    ) / np.linalg.norm(strength)
    if ratio <= 5.0e-5 and not getattr(s, "oscillatory", False):
        return
    if s.remaining < 160 * s.n:
        return
    begin = s.ne
    with s.stage("latent"), s.numerics():
        ok = True
        if ratio > 1.0e-3:
            ok = s.attempt(5, regular)
        elif ratio > 5.0e-5:
            ok = s.attempt(2, stable)
            if not ok:
                # A parent can lie on a seam. Retest away from the
                # discontinuity before abandoning the whole frame.
                ok = s.attempt(5, regular)
        if ok:
            outcome = s.attempt(0.978 * s.remaining, work, groups)
            if outcome == 1:
                s.attempt(21 * s.n, bfgs, economical=True, working_set=True)
        else:
            outcome = None
    s.latent_calls = s.ne - begin
    s.latent_fit = int(outcome or 0)
    if outcome:
        s.population.admit(s)
    return bool(outcome)
