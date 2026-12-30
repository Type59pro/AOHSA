"""Seek a second basin using spatial variation of directional finite differences."""

import numpy as np

from .._local import bfgs, curvature, polish, sweep, unit
from .._search import UnreliableModel
from .._structure import joint
from . import _valleys


def _texture(s, points, h):
    """Measure log fourth differences at independent points in the box."""
    directions = s.rng.uniform(-1.0, 1.0, points.shape)
    t = np.arange(-2, 3) * h
    trial = points[:, None] + t[None, :, None] * directions[:, None]
    y = s.batch(trial.reshape(-1, s.n)).reshape(-1, 5)
    if not np.isfinite(y).all():
        raise UnreliableModel
    value = abs(np.diff(y, n=4).ravel())
    return np.log(np.maximum(1.0e-25, value))


def _trend(x, y):
    """Downweight extreme stencil responses in five reweighted fits."""
    m = np.column_stack((x, np.ones(len(x))))
    weights = np.ones(len(x))
    for _ in range(5):
        a = m.T * weights
        b = np.linalg.solve(a @ m, a @ y)
        residual = y - m @ b
        weights = 1.0 / (1.0 + (residual / 2.0) ** 2)
    return unit(b[:-1]), np.std(residual) / max(np.std(y), 1.0e-20)


def _scout(s, z, w, a, noise):
    """Use the same stencils to look for a smoother, competing descent."""
    raw = [
        np.log(np.maximum(abs(np.diff(w, n=k)), 1.0e-25)).mean(1) for k in (1, 2, 3, 4)
    ]

    def tail(v, fraction):
        ids = v.argsort()[: max(1, int(len(v) * fraction))]
        return z[ids].mean(0) - z.mean(0)

    b, _ = _trend(z, raw[1])
    g, _ = _trend(z, raw[2] - raw[1])
    d, _ = _trend(z, raw[2] - raw[3])
    slope = tail(raw[1] - raw[0], 0.06)
    other = tail(raw[3] - raw[2], 0.16)
    dirs = np.stack(
        [
            slope,
            -b - 0.4 * noise,
            g - a * (g @ a),
            d - a * (d @ a),
            other - a * (other @ a),
            d - noise * 0.4,
            g - 0.4 * a,
        ]
    )
    norm = np.linalg.norm(dirs, axis=1)
    dirs = unit(dirs[norm > 1.0e-8], axis=1)
    grid = np.linspace(0.16, 0.5, 9)
    before = s.best
    s.batch((0.5 + dirs[:, None] * np.sqrt(s.n) * grid[None, :, None]).reshape(-1, s.n))
    if s.best < before:
        s.attempt(9 * s.n, bfgs)


def _preview(s, z, w, noise):
    """Seek low variation with both a ridge regression and low-tail means."""
    raw = [np.log(np.maximum(abs(np.diff(w, n=k)), 1.0e-25)).mean(1) for k in (2, 3, 4)]
    v = raw[2] - raw[1]
    centered = z - z.mean(0)
    u = np.linalg.solve(
        centered.T @ centered + 0.012 * len(z) * s.eye, centered.T @ (-v)
    )
    dirs = [unit(u) - 0.5 * noise]
    for values, fraction in [(v, 0.05), (v, 0.10), (v, 0.25), (raw[0], 0.02)]:
        ids = values.argsort()[: max(1, int(len(z) * fraction))]
        dirs.append(unit(centered[ids].mean(0)) - 0.5 * noise)
    a, _ = _trend(z, np.log(np.maximum(1.0e-25, abs(np.diff(w, n=4).ravel()))))
    g, _ = _trend(z, raw[1] - raw[0])
    d, _ = _trend(z, -v)
    dirs.extend((g - a, d - 0.75 * noise))
    grid = np.linspace(0.28, 1.06, 9)
    rays = unit(np.stack(dirs), axis=1)
    s.batch((0.5 + rays[:, None] * np.sqrt(s.n) * grid[None, :, None]).reshape(-1, s.n))


def _bearing(s, count, *, scout=False, room=0):
    n = s.n
    fine = max(n * 4, int(count * 0.16))
    x = s.rng.uniform(-0.42, 0.42, (fine, n))
    noise, r = _trend(x, _texture(s, 0.5 + x, 1e-5))
    if r > 0.80:
        return
    z = np.clip(
        s.rng.uniform(-0.42, 0.42, (count - fine, n)) - noise * 0.18 * np.sqrt(n),
        -0.47,
        0.47,
    )
    offsets = s.rng.uniform(-1.0, 1.0, z.shape)
    pts = (0.5 + z)[:, None] + (0.006 * np.arange(-2, 3))[None, :, None] * offsets[
        :, None
    ]
    # A short prefix can already expose a downhill ray. Reuse its values
    # and preserve the complete regression and the original random draws.
    part = round(7.5 * n)
    preview = (
        scout
        and room == 63
        and n >= 70
        and len(z) > part
        and s.population is not None
        and s.budget < 1500 * s.population.size
        and s.remaining >= 5 * len(z) + 189 + 170 * n + 97
    )
    if preview:
        start = s.batch(pts[:part].reshape(-1, n)).reshape(-1, 5)
        if not np.isfinite(start).all():
            raise UnreliableModel
        s.attempt(63, _preview, z[:part], start, noise)
        rest = s.batch(pts[part:].reshape(-1, n)).reshape(-1, 5)
        w = np.vstack((start, rest))
    else:
        w = s.batch(pts.reshape(-1, n)).reshape(-1, 5)
    if not np.isfinite(w).all():
        raise UnreliableModel
    a, r = _trend(z, np.log(np.maximum(1.0e-25, abs(np.diff(w, n=4).ravel()))))
    if r > 0.85:
        return
    if scout:
        s.attempt(min(room, s.remaining), _scout, z, w, a, noise)
    if preview:
        s.attempt(63, _preview, z, w, noise)
    return a


def _outer(s, a, *, mode="full"):
    n = s.n
    times = np.linspace(0.17, 0.355, 160 if mode == "full" else 96)
    ray = 0.5 + times[:, None] * np.sqrt(n) * a
    values = s.batch(ray)
    if not np.isfinite(values).all():
        return
    # A start beyond a barrier can be worse than the incumbent. Keep its
    # local trajectory private but charge the parent for every evaluation.
    q = s.section(np.arange(n), s.x, s.remaining)
    q.test(ray[values.argmin()])
    anchor = q.x
    if mode == "compact":
        if n >= 70 and q.remaining >= 170 * n:
            from . import _blocks

            # Sample curvature farther along the ray, away from the
            # boundary of the basin. Keep the private incumbent unchanged.
            site = 0.5 + 0.37 * np.sqrt(n) * a
            frame = q.attempt(
                min(55 * n, q.remaining - 125 * n),
                _blocks.local_frame,
                site,
                interior=True,
            )
            if frame is not None:
                s.revisit_frame = frame
                # Correct the coarse sweep before comparing well spacings.
                # A second check uses the newly accepted point.
                _valleys.wide(q, frame, single=True)
                q.attempt(4 * n + 12, polish, high=0.0001, directions=frame)
                _valleys.recheck_spacing(q, frame, check=True)
                q.attempt(6 * n, polish, high=0.0001, directions=frame)
                _valleys.recheck_spacing(q, frame)
                q.attempt(40 * n, polish, high=0.0001, directions=frame)
                q.attempt(35 * n, bfgs)
                return q.best
        frame = _valleys.compact(q, anchor, 2.0e-6)
        sweep(q, frame, grid=41, keep=1, steps=8, radius=0.18)
        sweep(q, frame, grid=19, keep=1, steps=6, radius=0.08)
        q.attempt(35 * n, polish, high=1.0e-4, directions=frame)
        q.attempt(35 * n, bfgs)
        return q.best
    if (
        mode == "revisit"
        and n >= 40
        and s.population is not None
        and s.budget < 1500 * s.population.size
    ):
        from . import _blocks

        site = 0.5 + 0.31 * np.sqrt(n) * a
        frame = q.attempt(q.remaining - 230 * n, _blocks.local_frame, site)
        if frame is not None:
            _valleys.wide(q, frame)
            s.revisit_frame = frame
            q.attempt(40 * n, polish, high=1.0e-4, directions=frame)
            q.attempt(35 * n, bfgs)
            return q.best
    matrices = [
        curvature(q, anchor + q.rng.normal(size=n) * 0.004, 1.0e-5)[0] for _ in range(3)
    ]
    frame = joint(np.stack(matrices), tolerance=0.10)
    if mode == "revisit":
        _valleys.revisit(q, frame)
        q.attempt(35 * n, polish, high=1.0e-4, directions=frame)
        q.attempt(35 * n, bfgs)
        return q.best
    for rad, grid, keep, steps in [
        (0.24, 91, 3, 14),
        (0.15, 51, 3, 14),
        (0.23, 81, 3, 13),
    ]:
        sweep(q, frame, grid=grid, keep=keep, steps=steps, radius=rad)
    q.attempt(90 * n, bfgs)
    q.attempt(50 * n, polish, high=3.0e-5)

    return q.best


def search(s):
    """Keep a complete first pass in reserve before acquiring directions."""
    n = s.n
    long = s.budget >= 1500 * s.population.size
    dense = 3 * (n * (n + 1) + 1)
    compact = not long and s.remaining < dense + 235 * n + 5 * max(30 * n, 960) + 160
    if compact:
        # Two triangular stencils use (n+1)*(n+2) calls in total.
        minimum = (n + 1) * (n + 2) + 74 * n + 160
        target = max(round(17.2 * n), 900)
        mode = "compact"
    else:
        minimum = dense + 145 * n + 160
        target = max(30 * n, 960)
        mode = "revisit"
    count = min(target, (s.remaining - minimum) // 5)
    if count < max(12 * n, 650):
        return
    room = 63 if compact else min(63 + 9 * n, s.remaining - minimum - 5 * count + 63)
    direction = _bearing(s, count, scout=True, room=room)
    if direction is None or s.remaining < minimum - 63:
        return
    before = s.best
    visits = 3 if long else 1
    best = None
    for j in range(visits):
        score = s.attempt(
            dense + 560 * n, _outer, direction, mode=mode if j == 0 else "full"
        )
        if j + 1 == visits:
            return
        # Two independent local trajectories agreeing on the improved
        # value release the third allowance back to the ordinary arms.
        if (
            score is not None
            and isinstance(score, (int, float, np.floating))
            and score < before
        ):
            if best is not None and abs(best - score) <= 1.0e-12 * abs(before - score):
                return
            best = score
        count = max(2500, 45 * n)
        if s.remaining < dense + 145 * n + 161 + 5 * count:
            return
        alt = _bearing(s, count)
        if alt is None:
            return
        direction = unit(direction * (j + 1) + alt)
