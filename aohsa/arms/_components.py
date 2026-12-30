"""Resolve response imbalances by fitting the dominant block first."""

import numpy as np

from .._search import UnreliableModel
from .._local import bfgs, curvature, polish
from .._structure import partition
from ._cusp import estimate, refine
from ._fractional import find
from ._harmonic import fit, screen
from ._latent import frame, scan
from ._polynomial import quadratic, quartic
from ._radial import locate
from ._section import cross


def simple(s, quick=False):
    if s.n == 1:
        return
    t = np.linspace(-0.43, 0.43, 7)
    y = s.batch(0.5 + t[:, None] * np.cos(1.94 * np.arange(s.n) + 0.2))
    if not np.isfinite(y).all() or np.ptp(y) == 0:
        return
    u = np.ptp(y)
    if np.max(abs(np.diff(y, n=3))) < 1.0e-8 * u:
        s.test_isotropic = quick and s.n >= 10
        if s.test_isotropic:
            s.degree_line = (np.cos(1.94 * np.arange(s.n) + 0.2), y)
        s.attempt(s.remaining, quadratic)
        return 1
    if np.max(abs(np.diff(y, n=5))) < 1.0e-8 * u:
        if s.n >= 2 and s.attempt(s.remaining, cross, quick):
            return 2
        s.reflections = True
        s.share_stencil = quick and 6 <= s.n <= 44
        if s.attempt(s.remaining, quartic):
            return 3
    return 0


# Recover phase-compatible candidates on a common lattice. Use short
# stencils to limit aliasing and explicitly compare whole-turn offsets.
def turn(s, D, step=0.0038, count=3, refine=4):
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
    if e > 0.0001 or min(u[2]) <= 0:
        raise UnreliableModel
    phase = np.arctan2(-u[4], -u[3])
    x = -u[1] / (2 * u[2])
    phase += 2 * np.pi * np.rint((x * w - phase) / (2 * np.pi))
    z = 0.5 + (phase * step / w) @ D
    residual = x * w - phase
    spread = np.ptp(abs(residual))
    amp = np.hypot(u[3], u[4])
    if (
        max(amp) <= 0
        or np.ptp(amp) > 0.002 * max(amp)
        or spread > 1.65
        or min(w) < 0.13
        or max(w) > 2.9
    ):
        raise UnreliableModel
    direction = np.sign(residual)
    stride = 2 * np.pi * step * (direction / w) @ D
    if max(abs(stride)) < 1e-6:
        raise UnreliableModel
    k = min(60, int(1.0 / max(abs(stride))))
    q = np.arange(-k, k + 1)
    Z = z + q[:, None] * stride
    Z = Z[np.max(abs(Z - 0.5), axis=1) < 0.5]
    if not len(Z):
        raise UnreliableModel
    L = s.batch(Z)
    z = Z[L.argmin()]

    val = min(L)
    if n >= 16:
        offsets = (2 * np.pi * step / w)[:, None] * D
        b = z + np.vstack([offsets, -offsets])
        used = np.max(abs(b - 0.5), axis=1) < 0.5
        v = np.full(2 * n, np.inf)
        v[used] = s.batch(b[used])
        c = np.argmin(v.reshape(2, n), axis=0)
        k = np.min(v.reshape(2, n), axis=0) < val
        if np.any(k):
            u = z + (1 - 2 * c[k]) @ offsets[k]
            if max(abs(u - 0.5)) < 0.5:
                e = s.test(u)
                if e < val:
                    z = u
                    val = e
    if n >= 20:
        curvature = (2 * u[2] + amp * w**2) / step**2
        if min(curvature) <= 0:
            raise UnreliableModel
        for i in range(6):
            d = 5e-06 * 0.7**i
            a = s.batch(z + d * D)
            delta = 0.5 * d - (a - val) / d / curvature
            z = z + delta @ D
            if max(abs(z - 0.5)) > 0.5 or not np.isfinite(z).all():
                raise UnreliableModel
            val = s.test(z)
            if max(abs(delta)) < 1.0e-9:
                return 4
        if max(abs(delta)) < 3.0e-8:
            return 4
    for i in range(refine):
        d = min(1.0e-4, 2.0e-4 * (0.15**i))
        a, b = s.batch(z + d * np.vstack((D, -D))).reshape(2, n)
        curvature = a + b - 2 * val
        if min(curvature) <= 0:
            raise UnreliableModel
        z = z - 0.5 * d * ((a - b) / curvature) @ D
        val = s.test(z)
    if (
        max(abs(z - 0.5)) > 0.5
        or not np.isfinite(val)
        or np.max(abs((a - b) / curvature)) * d > 5.0e-8
    ):
        raise UnreliableModel
    return 4


def partial_frame(s, t=1.7e-6, spread=0.16, seed=147):
    n = s.n
    P = 0.5 + np.random.default_rng(seed).uniform(-spread, spread, (3, n))
    from ._scatter import stencil, joint

    H = np.stack([stencil(s, x, t) for x in P[:2]])
    D = joint(H, tolerance=0.1)
    C = D @ H @ D.T
    U = np.diagonal(C, axis1=1, axis2=2)
    angles = U / np.linalg.norm(U, axis=0)
    g = abs(np.outer(angles[0], angles[1]) - np.outer(angles[1], angles[0]))
    return D, C, g, P[-1]


def third(s, D, C, g, p, limit=0.15, t=1.0e-6):
    n = s.n
    i, j = np.where(np.triu(g < limit, 1))
    x = t * D
    y = s.test(p)
    v = s.batch(p + x) - y
    a = (s.batch(p + 2 * x) - y - 2 * v) / t**2
    w = (s.batch(p + x[i] + x[j]) - y - v[i] - v[j]) / t**2
    # In the first two matrices the mixed terms are already zero.
    U = np.vstack([np.diagonal(C, axis1=1, axis2=2), a])
    M = np.stack([U[:, j].T, U[:, i].T], axis=2)
    z = np.linalg.pinv(M)[:, :, 2] * w[:, None]
    E = np.eye(n)
    E[i, j] = -z[:, 0]
    E[j, i] = -z[:, 1]
    W = E @ D
    W /= np.linalg.norm(W, axis=1)[:, None]
    return W


def lighter(s):
    from ._scatter import modes

    if s.n >= 20:
        D, C, g, p = partial_frame(s, 1e-06, 0.16)
        W = third(s, D, C, g, p, 0.04, t=1e-06)
        return turn(s, W, 0.004)
    D, er = modes(s, 3, 4.5e-07, 147, False, 0.0055)
    if er < 0.001:
        return turn(s, D, 0.004, refine=4)


def more(s, quick=False):
    if quick and s.n >= 5 and s.attempt(3 * s.n**2 + 25 * s.n, lighter):
        return 4
    if quick and s.n >= 14:
        from ._scatter import modes

        twin = s.attempt(s.remaining, modes, 3, 1.55e-6, 736, False, 0.0055)
        if (
            twin is not None
            and twin[1] < 0.001
            and s.attempt(s.remaining, turn, twin[0], 0.006)
        ):
            return 4
    field = None
    u = np.random.default_rng(3419).uniform(-1.0, 1.0, s.n)
    z = s.batch(0.5 + np.arange(-18, 19)[:, None] * 0.004 * u)
    if np.ptp(z) == 0 or not np.isfinite(z).all():
        return
    high = np.linalg.norm(np.diff(z, 4)) > 0.60 * np.linalg.norm(np.diff(z, 3))
    pars = [(0.0055, 0.044), (0.020, 0.22), (0.006, 0.024)]
    if not high:
        pars[0], pars[1] = pars[1], pars[0]
    for i, (h, width) in enumerate(pars):
        field = s.attempt(s.remaining, fit, h, 1731 + i, width, compact=True)
        if field is not None:
            break
    if field is None:
        return 0
    center = field.center()
    phi = field.snap(center)
    s.test(center + 0.5)
    s.test(0.5 + phi)
    residual = (phi - center) @ field.W
    if abs(residual).max() < 0.0001:
        return 4
    if np.ptp(abs(residual)) < 0.18:
        # The carrier phases are displaced by a common angle from a local
        # smooth minimum. Explore complete turns in their inferred signs.
        stride = np.linalg.solve(field.W.T, 2 * np.pi * np.sign(residual))
        steps = 1 + int(min(60, 0.9 / max(abs(stride))))
        for k in range(1, steps):
            for sign in (+1, -1):
                point = 0.5 + phi + k * sign * stride
                if min(point) >= 0 and max(point) <= 1:
                    s.test(point)
        # A phase estimate can still be biased by weak non-periodic terms.
        # Refit the local displacement in the fitted directions.
        if s.n >= 14 and s.remaining > 4 * s.n + 4:
            U = np.linalg.inv(field.W)
            U /= np.linalg.norm(U, axis=1)[:, None]
            for h in (2.0e-5, 2.0e-6):
                x = s.x.copy()
                y = s.best
                a, b = s.batch(x + h * np.vstack([U, -U])).reshape(2, s.n)
                den = a + b - 2 * y
                if not np.all(den > 0):
                    break
                step = 0.5 * h * (a - b) / den
                if np.max(abs(step)) > 4 * h:
                    break
                s.test(x - step @ U)
        return 5
    return 6


def even(s, quick=False):
    """Refine an approximate quadratic vertex using opposite probes.

    A weaker even component can bias a quadratic fit. At the common
    center all odd differences vanish, even for very long displacements.
    Probe in the measured principal frame to limit cancellation.
    """
    h = 0.24
    x = np.full(s.n, 0.5)
    if quick and hasattr(s, "even_stencil"):
        H, g = s.even_stencil
        H, g = H / 0.04, g / 0.04
    else:
        H, g, x, _ = curvature(s, x, h)
    p = x - np.linalg.solve(H, g)
    U, D = np.linalg.eigh(H)
    if U[0] <= 0 or max(abs(p - 0.5)) > 0.5:
        return
    for k in range(56):
        near = np.minimum(1 - p, p)
        h = np.minimum(0.34, 0.98 / np.max(abs(D) / near[:, None], axis=0))
        P = D.T * h[:, None]
        pos = s.batch(p + P)
        neg = s.batch(p - P)
        a = (pos - neg) / (2 * h)
        move = -D @ (a / U)
        p += move
        s.test(p)
        if np.linalg.norm(move) < (
            7e-09 if getattr(s, "even_early", False) else 3.0e-14
        ):
            return True
    return np.linalg.norm(move) < 1.0e-7


def masked(s, tasks):
    # Rounding can mimic an affine patch when slopes differ widely.
    # Check for the quadratic scaling law on the dominant coordinates.
    x = np.full(s.n, 0.5)
    v = np.zeros(s.n)
    ids = tasks[0].indices
    v[ids] = 0.002 * np.cos(1.43 * ids)
    y = s.batch(x + np.arange(-2.0, 3.0)[:, None] * v)
    z = np.diff(y, 2)
    return np.min(z) > 1.0e-9 * np.ptp(y) and np.ptp(z) < 1.0e-4 * np.max(z)


def radial(s, quick=False):
    s.short_radial = quick
    if quick and s.attempt(s.remaining, locate, compact=True):
        s.attempt(48 * s.n, polish, high=2.0e-7, low=1.0e-14, cycles=4)
        return True
    if s.attempt(s.remaining, locate) or (
        s.remaining > 275 * s.n and s.attempt(s.remaining, locate, compact=True)
    ):
        s.attempt(98 * s.n, polish, high=2.0e-7, low=1.0e-14, cycles=4)
        return True


def neighbors(q):
    # At a cusp, adjacent floating-point coordinates may straddle
    # the best representable level.
    t = np.arange(-6, 7)
    offsets = np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)
    q.batch(q.x + offsets * np.spacing(q.x))
    x = q.x
    h = 1.0e-7
    e = q.batch(x + h * q.eye) - q.best
    j = np.argmax(abs(e))
    if abs(e[j]) < 1.0e-12:
        return
    a, b = q.batch(x + h * np.array([[1.0, 1.0], [1.0, -1.0]])) - q.best
    slope = (a * a - b * b) / (2 * e[j] ** 2)
    t = np.r_[np.arange(-22, 23), np.linspace(-400, 400, 29)]
    grid = np.tile(x, (len(t), 1))
    grid[:, 1 - j] += t * np.spacing(x[1 - j])
    grid[:, j] -= slope * (grid[:, 1 - j] - x[1 - j])
    d = np.arange(-3, 4)[:, None] * q.eye[j] * np.spacing(x[j])
    q.batch((grid[:, None, :] + d).reshape(-1, 2))


def folded(q, th=16):
    from ._scatter import modes
    from ._profile import match

    D, e = modes(q, 3, 2.5e-6)
    if e < 0.001:
        if q.n >= th:
            from ._latent import correct

            q.quick_frame = True
            D, _ = correct(q, D)
        if q.attempt(q.remaining, match, D, 19 if th > 16 and q.n <= 15 else 14):
            return True
        if th > 16 and q.n <= 15:
            from ._fold import segmented, finish

            U = np.linalg.inv(D).T
            v = np.array([segmented(q, d, w, 89, 0.86) for d, w in zip(D, U)])
            q.test(0.5 + v @ D)
            finish(q, D)
            return True


def coupled(s, weak):
    """Solve independent high-contrast blocks before a weak radial graph."""
    from ._reflection import mirror

    quick = getattr(s, "rapid_groups", False)
    for ids in weak[:-1]:
        if getattr(s, "folded", None) == set(ids):
            continue
        q = s.section(ids, s.x, s.remaining)
        root = q.attempt(q.remaining, find, short=quick)
        if not root and q.n <= 8:
            root = q.attempt(900, estimate)
        if root:
            if quick and root == 2 and q.n > 7:
                continue
            q.attempt(q.remaining, refine)
            if q.n <= 4:
                q.attempt(1000, estimate)
                q.attempt(q.remaining, refine)
            if q.n == 2:
                q.attempt(q.remaining, neighbors)
        else:
            if quick and q.n >= 6 and q.attempt(q.remaining, folded):
                continue
            D = frame(q, quick=True) if q.n > 1 else q.eye
            scan(q, D, wide=True)
    q = s.section(weak[-1], s.x, s.remaining)
    q.test(s.x[weak[-1]])
    if q.attempt(q.remaining, mirror, compact=quick):
        if 4 <= q.n <= 13 and q.remaining > 250 * q.n:
            x = q.x.copy()
            h = min(0.013, 0.5 * np.min(np.minimum(x, 1.0 - x)))
            if h > 1.0e-7:
                V = h * np.random.default_rng(762).uniform(-1.0, 1.0, (8, q.n))
                y = q.batch(x + np.vstack([V, -V])).reshape(2, -1)
                if np.linalg.norm(y[0] - y[1]) > 1.0e-4 * np.ptp(y):
                    q.attempt(q.remaining, mirror, verify=True)
        return 12


def resolve(s, groups):
    quick = getattr(s, "rapid_groups", False)
    from ._groups import _describe

    if (
        not quick
        and 4 <= len(groups) <= 6
        and s.n >= 24
        and len(groups[1].indices) >= 5
        and s.remaining > 160 * s.n
    ):
        from ._fold import early

        ids = groups[1].indices
        s.attempt(3 * len(ids) ** 2 + 138 * len(ids) + 1450, early, ids)
    status = []
    first = groups[0].indices
    if (
        quick
        and getattr(s, "mixed_wave", False)
        and s.n >= 36
        and s.budget < 1500 * s.population.size
        and len(first) >= 7
        and groups[0].contrast > 5.0 * groups[1].contrast
        and s.ne < 0.10 * s.budget
    ):
        t = s.section(
            first, s.x, min((16 if len(first) > 21 else 12) * len(first), s.remaining)
        )
        t.test(s.x[first])
        t.attempt(t.remaining, bfgs, economical=True, working_set=True, diagonal=0.03)
        if (
            4 <= len(groups) <= 6
            and len(groups[1].indices) >= 6
            and groups[1].contrast > 1.75 * groups[2].contrast
        ):
            ids = groups[1].indices
            v = s.section(ids, s.x, s.remaining)
            before = s.best
            v.test(s.x[ids])
            if len(ids) > 21:
                v.attempt(
                    12 * v.n, bfgs, economical=True, working_set=True, diagonal=0.003
                )
            if (
                v.attempt(v.remaining, folded, 22)
                and before - s.best > 0.25 * groups[1].contrast
            ):
                s.folded = set(ids)
    q = s.section(first, s.x, s.remaining)
    v = q.attempt(q.remaining, simple, quick)
    if len(groups) >= 4 and (not v or v == 1):
        from ._chain import probe

        off = int(v == 1)
        ids = groups[off].indices
        if 2 <= len(ids) <= 32:
            t = s.section(ids, s.x, s.remaining)
            if t.attempt(17, probe):
                from ._cascade import cascade

                if off and s.n >= 30 and len(ids) >= 3:
                    q = s.section(ids, s.x, min(s.remaining, 49 * len(ids)))
                    q.test(s.x[ids])
                    q.attempt(
                        q.remaining,
                        bfgs,
                        economical=True,
                        working_set=True,
                        diagonal=0.03,
                    )
                return cascade(s, ids, groups[off + 1 :])
    hidden = groups[-1].contrast < 1.0e-14 * groups[0].contrast
    if hidden and quick and len(first) >= 16 and len(groups) > 8:
        q.even_early = True
    if hidden and (not v or v == 1) and q.attempt(q.remaining, even, quick):
        # Other probes can improve a neighboring block while q still
        # holds the original anchor. Recombine the independent optima.
        candidate = s.x.copy()
        candidate[first] = q.x
        s.test(candidate)
        v = 10
    if not v:
        return
    common = getattr(q, "common_eigenvalue", False)
    status.append(v)
    offset = 1
    if (
        len(groups) >= 5
        and groups[1].contrast > 1.0e4 * groups[2].contrast
        and len(groups[1].indices) >= 2
    ):
        q = s.section(groups[1].indices, s.x, s.remaining)
        v = q.attempt(q.remaining, simple, quick)
        if not v:
            return
        status.append(v)
        offset = 2
    rest = [g.indices for g in groups[offset:]]
    if (
        quick
        and common
        and v == 1
        and len(rest) == 3
        and min(map(len, rest)) >= 10
        and max(map(len, rest)) <= 44
        and s.remaining > 130 * s.n
    ):
        from ._nested import extra

        if s.attempt(s.remaining, extra, rest):
            return 4
    if quick and v == 10 and len(rest) > 2:
        visible = [g.indices for g in groups[offset:] if g.contrast > 0]
        if len(visible) == 2 and min(map(len, visible)) >= 2:
            rest = visible
    if (
        quick
        and v == 10
        and len(rest) == 2
        and min(map(len, rest)) >= 14
        and len(rest[0]) > len(rest[1])
        and s.remaining > 100 * s.n
    ):
        # An even block can mask a pair of much weaker components.
        # Test the stronger component for a common period first.
        from ._isotropic import single, estimate as radius

        z = s.section(rest[0], s.x, s.remaining)
        if z.attempt(z.remaining, single, fast=True):
            z = s.section(rest[1], s.x, s.remaining)
            if z.attempt(z.remaining, radius):
                return 10
            if z.attempt(z.remaining, radial, quick):
                return 10
    if (
        quick
        and common
        and len(rest) == 2
        and 12 <= len(rest[0]) <= 36
        and len(rest[0]) + 2 <= len(rest[1]) <= 52
        and s.remaining > 170 * s.n
    ):
        from ._nested import mixed

        b, d = rest
        q = s.section(b, s.x, 8)
        signal = q.batch(
            0.5 + np.linspace(-0.37, 0.37, 6)[:, None] * np.cos(2.491 * np.arange(q.n))
        )
        e = np.diff(signal, n=4)
        if np.ptp(e) < 1.0e-9 * np.ptp(signal) and abs(e[0]) > 1.0e-6 * np.ptp(signal):
            if s.attempt(s.remaining, mixed, b, d):
                return 4
    if v == 3 and len(rest) == 3:
        if 2 <= len(rest[1]) <= 30 and len(rest[2]) >= 3:
            from ._frame import combined

            if s.attempt(s.remaining, combined, rest):
                return 14
        return coupled(s, rest)
    if len(rest) > 2 and not (
        quick and len(rest) == 3 and min(map(len, rest)) >= 3 and len(status) == 2
    ):
        # The initial mixed differences may have been near the rounding
        # floor of the dominant group. Repeat with its optimum held fixed.
        ix = np.sort(np.concatenate(rest))
        t = s.section(ix, s.x, min(16 * len(ix), s.remaining))
        alt = t.attempt(t.remaining, partition)
        if not alt or len(alt) < 2:
            return
        measured = _describe(s, [ix[a] for a in alt], 1.56)
        rest = [
            p.indices for p in measured if p.contrast > 1.0e-12 * measured[0].contrast
        ]
        if len(rest) == 4 and status == [1]:
            weak = []
            curved = False
            for ids in rest:
                q = s.section(ids, s.x, s.remaining)
                model = q.attempt(q.remaining, simple, quick)
                if model == 2 and q.n == 2:
                    q.reflections = True
                    if q.attempt(q.remaining, quartic):
                        model = 3
                if model == 3:
                    curved = True
                elif not model:
                    weak.append(ids)
            if curved and len(weak) == 3:
                return coupled(s, weak)
            return
        if len(rest) > 3 or not rest:
            return
    weak = []
    for ids in rest:
        if len(ids) < 2:
            return
        q = s.section(ids, s.x, s.remaining)
        v = q.attempt(q.remaining, simple, quick)
        status.append(v)
        if not v:
            weak.append(ids)
    if len(weak) in (2, 3):
        parts = []
        for ids in weak:
            q = s.section(ids, s.x, s.remaining)
            is_cycle = q.attempt(q.remaining, screen, np.arange(q.n))
            parts.append((bool(is_cycle), ids))
        if sum(t for t, _ in parts) != 1:
            return
        # Suppress the periodic background before measuring a weak cusp.
        isotropic = (
            quick
            and len(weak) == 3
            and status.count(1) == 2
            and min(map(len, weak)) >= 16
            and s.remaining > 150 * s.n
        )
        if isotropic:
            from ._isotropic import estimate as radius, single
        outcomes = []
        for cyc, ids in sorted(parts, key=lambda p: -int(p[0])):
            q = s.section(ids, s.x, s.remaining)
            if cyc:
                if isotropic and q.attempt(q.remaining, single, fast=True):
                    continue
                if not q.attempt(q.remaining, more, quick):
                    return
                if not quick:
                    q.attempt(16 * q.n, bfgs, economical=True, working_set=True)
            else:
                if 10 in status:
                    if not q.attempt(q.remaining, radial, quick):
                        return
                    outcomes.append(10)
                    continue
                q.isotropic = isotropic
                root = q.attempt(q.remaining, find, short=quick)
                if not root and q.n <= 8:
                    root = q.attempt(q.remaining, estimate)
                if root:
                    if not quick or root != 2 or q.n <= 7:
                        q.attempt(q.remaining, refine)
                    if q.n <= 4:
                        q.attempt(1000, estimate)
                        q.attempt(q.remaining, refine)
                    if q.n == 2:
                        neighbors(q)
                    outcomes.append(8)
                    continue
                if len(weak) > 2 and status.count(1) == 2:
                    if isotropic and q.attempt(q.remaining, radius):
                        outcomes.append(11)
                        continue
                    if not q.attempt(q.remaining, radial, quick):
                        return
                    outcomes.append(11)
                    continue
                D = frame(q)
                if not scan(q, D):
                    return
                outcomes.append(9)
        return max(outcomes)
    if len(weak) != 1:
        return
    ids = weak[0]
    q = s.section(ids, s.x, s.remaining)
    if status.count(1) == 2:
        if quick and q.n >= 8:
            from ._scatter import modes
            from ._profile import match

            trial = q.attempt(q.remaining, modes, 3, 2.5e-06)
            if trial is not None and trial[1] < 0.001 and q.n >= 16:
                from ._latent import correct

                refine_frame = q.attempt(q.remaining, correct, trial[0])
                if refine_frame is not None:
                    trial = refine_frame[0], trial[1]
            if (
                trial is not None
                and trial[1] < 0.001
                and q.attempt(65 * q.n + 380, match, trial[0])
            ):
                return 7
        D = frame(q)
        if quick:
            from ._profile import match

            if q.attempt(64 * q.n + 380, match, D):
                return 7
        if scan(q, D):
            return 7
        return
    return more(q, quick)


def expand(s, tasks):
    from ._groups import _describe
    from .._structure import partition
    from ._chain import probe

    a, b = (g.indices for g in tasks)
    if len(a) < 2 or len(a) > 8 or len(b) < 6 or len(b) > 24:
        return
    q = s.section(a, s.x, 23)
    if not q.attempt(17, probe):
        return
    q = s.section(b, s.x, s.remaining)
    split = q.attempt(24 * len(b), partition, local=True)
    if split and len(split) >= 3:
        return _describe(s, [a] + [b[idx] for idx in split], 1.56)


def explore(s, tasks):
    if (
        len(tasks) == 2
        and tasks[0].contrast > 2.0e3 * tasks[1].contrast
        and s.remaining > 200 * s.n
    ):
        with s.stage("components"), s.numerics():
            tasks = s.attempt(32 * s.n, expand, tasks) or tasks
    if len(tasks) == 2:
        from ._projected import explore as projected

        return projected(s, tasks)

    if len(tasks) < 3 or s.remaining < 150 * s.n:
        return
    if len(tasks[0].indices) < 2 or max(len(t.indices) for t in tasks) > 60:
        return
    intensity = 1.0e3 if 4 <= len(tasks) <= 6 else 1.0e4
    if tasks[0].contrast < intensity * tasks[-1].contrast or tasks[0].contrast <= 0:
        return
    if (
        len(tasks) > 6
        and tasks[0].contrast < 1.0e4 * tasks[1].contrast
        and tasks[1].contrast < 1.0e4 * tasks[2].contrast
    ):
        return
    at = s.ne
    with s.stage("components"), s.numerics():
        result = s.attempt(
            min(
                (0.982 if len(tasks) >= 4 else 0.87) * s.remaining,
                max(15000 if len(tasks) == 4 else 0, 10 * s.n * s.n + 250 * s.n),
            ),
            resolve,
            tasks,
        )
        if result:
            s.attempt(24 * s.n, bfgs, economical=True, working_set=True)
    s.sub_calls = s.ne - at
    s.sub_fit = int(result or 0)
    if result:
        s.population.admit(s)
    return bool(result)
