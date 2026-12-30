"""Estimate sparse high-order directions under a limited evaluation budget."""

import numpy as np

from .._local import bfgs, segment, unit
from .._search import UnreliableModel
from .._structure import joint
from . import _blocks, _chords


def _pivots(s, direction, h=0.06):
    """Find the support of strong projections using one row per block."""
    u = h * s.eye
    nodes = np.cos(np.arange(7) * np.pi / 6)
    weights = (-1.0) ** np.arange(7)
    weights[[0, -1]] *= 0.5
    sites = (0.5 - h) * (1 + nodes[:, None] * direction)
    offsets = np.vstack([np.zeros(s.n), u])
    full = s.batch((sites[:, None] + offsets).reshape(-1, s.n)).reshape(7, -1)
    if not np.isfinite(full).all():
        raise UnreliableModel
    y = weights @ full
    dx = y[1:] - y[0]
    left = np.arange(s.n)

    gs = []
    while len(left):
        i = left[np.argmax(abs(dx[left]))]
        # Screen weak pairs at one endpoint before buying the other six nodes.
        pairs = u[i] + u[left]
        first = s.batch(sites[0] + pairs)
        if not np.isfinite(first).all():
            raise UnreliableModel
        cross = abs((first - full[0, 1 + i]) - (full[0, 1 + left] - full[0, 0]))
        keep = cross > 0.001 * cross.max()
        # The pivot is always retained. Large problems can skip its six
        # additional diagonal samples while screening the rest of the block.
        keep[left == i] = s.n < 70
        rest = s.batch((sites[1:, None] + pairs[keep]).reshape(-1, s.n)).reshape(6, -1)
        vals = weights[0] * first[keep] + weights[1:] @ rest
        if not np.isfinite(vals).all():
            raise UnreliableModel
        mixed = np.zeros(len(left))
        mixed[keep] = abs((vals - y[1 + i]) - dx[left[keep]])
        threshold = max(
            2e-06 * mixed.max(),
            35 * np.median(mixed) if len(left) > 36 else 0,
            1.0e-6 * abs(y).max() * 0.03,
        )
        mask = mixed > threshold
        mask[left == i] = True
        gs.append(left[mask])
        left = left[~mask]
    if len(gs) > 2 * np.sqrt(s.n):
        raise UnreliableModel
    # A weak link may leave tiny fragments. Verify them on a second chord.
    if min(map(len, gs)) <= 2:
        from scipy.sparse.csgraph import connected_components

        h = 0.07
        groups = np.stack([s.eye[g].sum(axis=0) for g in gs])
        ii, jj = np.triu_indices(len(gs), 1)
        offsets = np.vstack([np.zeros(s.n), groups, groups[ii] + groups[jj]])
        y = _blocks._modes(s, np.sign(np.cos(2.17 * np.arange(s.n))), h * offsets, h)
        e = y[1 : 1 + len(gs)] - y[0]
        cross = abs((y[1 + len(gs) :] - y[0] - e[ii]) - e[jj])
        linked = np.zeros((len(gs), len(gs)), bool)
        linked[ii, jj] = cross > max(30 * np.median(cross), 1.0e-8 * np.max(abs(y)))
        cnt, labels = connected_components(linked, directed=False)
        gs = [
            np.sort(np.concatenate([gs[i] for i in np.flatnonzero(labels == j)]))
            for j in range(cnt)
        ]
        if min(map(len, gs)) <= 2:
            raise UnreliableModel
    return gs


def _center(s, dual, *, coefficients=False):
    """Estimate the center and relative scale of each leading direction."""
    nodes = np.cos(np.arange(9) * np.pi / 8)
    weights = np.linalg.inv(np.vstack([nodes**i for i in range(9)]))[:, 7:]
    radius = 0.49 / abs(dual).max(axis=1)
    pts = 0.5 + nodes[None, :, None] * dual[:, None] * radius[:, None, None]
    y = s.batch(pts.reshape(-1, s.n)).reshape(s.n, -1)
    c7, c8 = (y @ weights).T
    if not np.isfinite(y).all() or np.min(c8) <= 1.0e-12 * np.max(abs(y)):
        raise UnreliableModel
    return _terms(dual, c7, c8, radius, coefficients=coefficients)


def _terms(dual, c7, c8, radius, *, coefficients=True):
    if not (np.isfinite(c7).all() and np.isfinite(c8).all() and c8.min() > 0):
        raise UnreliableModel
    center = 0.5 - (c7 * radius / (8 * c8)) @ dual
    frame = dual * (radius / (c8 / np.median(c8)) ** 0.125)[:, None]
    frame /= np.median(np.linalg.norm(frame, axis=1))
    if not coefficients:
        return center, frame
    alpha = (
        c7
        * (np.linalg.norm(frame, axis=1) / np.linalg.norm(dual, axis=1) / radius) ** 7
    )
    return center, frame, alpha


def _predict(s, rows, terms=None):
    """Compare single reversals against a shared line and test the result."""
    if np.linalg.cond(rows) > 30:
        raise UnreliableModel
    if terms is None:
        terms = _center(s, np.linalg.inv(rows).T, coefficients=True)
    center, frame, alpha = terms
    s.test(center)
    # Subtract the pure seventh power of each axis from its reversal.
    # The remaining mixed terms suggest which way to move along that axis.
    nodes = np.cos(np.arange(8) * np.pi / 7)
    weights = (-1.0) ** np.arange(8)
    weights[[0, -1]] *= 0.5
    opts = s.rng.choice([-1.0, 1.0], (128, s.n))
    seed = opts[abs(opts @ frame).max(axis=1).argmin()]
    lines = np.vstack([seed @ frame, seed @ frame - 2 * seed[:, None] * frame])
    scale = 0.49 / abs(lines).max(axis=1)
    z = nodes[None, :, None] * lines[:, None] * scale[:, None, None]
    y = s.batch((0.5 + z).reshape(-1, s.n)).reshape(s.n + 1, 8)
    c = y @ weights / scale**7 * (64 / 7)
    est = (c[0] - c[1:]) * seed * 0.5 - alpha
    direction = -np.sign(est) @ frame
    lo, hi = segment(center, direction)
    if hi > lo:
        t = np.linspace(lo, hi, 161)
        y = s.batch(center + t[:, None] * direction)
        pix = t[np.argmin(y)]
        h = t[1] - t[0]
        for _ in range(5):
            a, b, c = s.batch(
                center + (pix + h * np.arange(-1, 2))[:, None] * direction
            )
            pix += (
                0.5 * h * np.clip((a - c) / max(1.0e-30, (a - b) + (c - b)), -1.0, 1.0)
            )
            h *= 0.25
        value = s.test(center + pix * direction)
        point = center + pix * direction
        step = 2 * pix * np.sign(est)[:, None] * frame
        for i in np.argsort(abs(est)):
            cost = s.test(point + step[i])
            if cost < value:
                value = cost
                point = point + step[i]


def _refine(s, rows, groups, h=0.045):
    """Refine a row only inside its proposed block using eight cosine nodes."""
    dual = np.linalg.inv(rows).T
    base = dual * ((0.5 - h) / abs(dual).max(axis=1))[:, None]
    out = rows.copy()
    # The translated difference has degree at most seven. Share its zero node.
    nodes = np.delete(np.cos(np.arange(9) * np.pi / 8), 3)
    nodes[3] = 0
    weights = np.linalg.inv(np.vander(nodes, increasing=True))[-1]
    axis = s.batch(0.5 + h * np.vstack([s.eye, np.zeros(s.n)]))
    nodes = np.delete(nodes, 3)
    for g in groups:
        x = 0.5 + nodes[:, None, None] * base[g]
        v = np.vstack((s.eye[g], np.zeros(s.n)))
        y = s.batch((x[:, :, None] + h * v).reshape(-1, s.n)).reshape(7, len(g), -1)
        out[np.ix_(g, g)] = np.tensordot(
            np.delete(weights, 3), y[:, :, :-1] - y[:, :, -1:], axes=1
        ) + weights[3] * (axis[g] - axis[-1])
    return unit(out, axis=1)


def _transfer(s, fixed, groups, mix, p7, p8, d6, h):
    """Transfer the measured seventh and eighth powers to the refined frame."""
    dual = np.linalg.inv(fixed).T
    top = np.linalg.solve(mix**8, p8)
    low = np.linalg.solve(mix**7, p7)
    # Remove the quadratic offset term of the eighth power before using
    # the translated sixth coefficients as derivatives of degree seven.
    grad = (d6 - 28 * h * ((mix**6 * top) @ fixed**2)) @ dual.T
    for g in groups:
        ix = np.ix_(g, g)
        u = mix[ix]
        size = len(g)
        eye = np.eye(size)
        # Differentiate sum(B[p,q] * x[p]**6 * x[q]) at each measured row.
        matrix = np.einsum("ip,jq->ijpq", u**6, eye) + 6 * np.einsum(
            "ij,iq,jp->ijpq", u**5, u, eye
        )
        b = np.linalg.solve(matrix.reshape(size**2, -1), grad[ix].ravel()).reshape(
            size, size
        )
        np.fill_diagonal(b, 0.0)
        low[g] = np.linalg.solve(u**7, p7[g] - np.sum(u**6 * (u @ b.T), axis=1))
    radius = 0.49 / abs(dual).max(axis=1)
    return _terms(dual, low * radius**7, top * radius**8, radius)


def _demix(_s, base, measured, rows):
    """Separate the seventh powers in a translated eighth-order fit."""
    mix = base @ rows.T
    diag = np.diag(mix)
    if (
        min(abs(diag)) < 1e-10
        or np.max(abs(mix / diag[:, None] - np.eye(len(rows)))) > 0.72
    ):
        raise UnreliableModel
    # Each row contains a weighted sum of all other rows. Recompute
    # those weights from the previous estimate and normalize out gain.
    for _ in range(8):
        updated = unit(np.linalg.solve(mix**7, measured), axis=1)
        if np.max(abs(updated - rows)) < 1e-9:
            if np.linalg.cond(updated) > 10:
                raise UnreliableModel
            return updated
        rows = updated
        mix = base @ rows.T
    raise UnreliableModel


def _shared_fit(s, rows, groups, h=0.06):
    """Use each unshifted sample in both an early trial and the final fit."""
    dual = np.linalg.inv(rows).T
    radius = (0.5 - h) / abs(dual).max(axis=1)
    base = dual * radius[:, None]
    nodes = np.cos(np.arange(9) * np.pi / 8)
    nodes[4] = 0
    weights = np.linalg.inv(np.vander(nodes, increasing=True))[-2:]
    # A translated difference needs eight nodes. Reuse its central sample.
    keep = np.delete(np.arange(9), 3)
    reduced = np.linalg.inv(np.vander(nodes[keep], increasing=True))[-2:]
    shifted = np.delete(keep, 3)
    axis = s.batch(0.5 + h * np.vstack([s.eye, np.zeros(s.n)]))
    raw = np.empty((s.n, 9))
    raw[:, 4] = axis[-1]
    outer = np.delete(np.arange(9), 4)
    points = 0.5 + nodes[outer, None] * base[:, None]
    raw[:, outer] = s.batch(points.reshape(-1, s.n)).reshape(s.n, -1)
    if not (np.isfinite(raw).all() and np.isfinite(axis).all()):
        raise UnreliableModel
    p7, p8 = weights @ raw.T
    if np.min(p8) > 1e-12 * np.max(abs(raw)):
        center, frame = _terms(dual, p7, p8, radius, coefficients=False)
        s.test(center)
        # Try each signed direction around the latest accepted point.
        # The directional fit needs no extra unshifted samples.
        for w in frame:
            s.batch(s.x + np.array([-0.021, 0.021])[:, None] * w)
        s.attempt(4 * (s.n + 9), _descend, 1e-4)

    d6 = np.zeros_like(dual)
    d7 = np.zeros_like(dual)
    for g in groups:
        x = 0.5 + nodes[shifted, None, None] * base[g]
        offsets = x[:, :, None] + h * s.eye[g]
        y = s.batch(offsets.reshape(-1, s.n)).reshape(7, len(g), -1)
        diff = y - raw[g][:, shifted].T[:, :, None]
        coef = np.tensordot(np.delete(reduced, 3, axis=1), diff, axes=1) + reduced[
            :, 3, None, None
        ] * (axis[g] - axis[-1])
        d6[np.ix_(g, g)] = coef[0] / h
        d7[np.ix_(g, g)] = coef[1] / h
    # Keep the initial rows for any block that fails the algebraic check.
    # Only those blocks need new samples after the first prediction.
    fixed = unit(d7, axis=1)
    weak = []
    for g in groups:
        ix = np.ix_(g, g)
        trial = s.attempt(s.remaining, _demix, base[ix], d7[ix], fixed[ix])
        if trial is None:
            weak.append(g)
        else:
            fixed[ix] = trial
    mix = base @ fixed.T
    terms = s.attempt(s.remaining, _transfer, fixed, groups, mix, p7, p8, d6, h)
    return fixed, terms, weak


def _reserve(n, pairs):
    """Reserve 7 nonzero nodes per pair, the prediction and one spare sweep."""
    return 7 * pairs + 20 * n + 187


def _axes(s, groups, k, step=0.003):
    """Jointly diagonalize inexpensive one-sided curvature estimates."""
    offsets = step * s.eye
    vs = []
    mats = []
    ij = np.concatenate([g[np.array(np.triu_indices(len(g)))] for g in groups], axis=1)
    for i in range(k):
        if i == 0:
            v = s.rng.choice([-1.0, 1.0], s.n)
        else:
            v = _blocks._diverse(s, groups, np.stack(vs))
        vs.append(v)
        left, right = ij
        probes = np.vstack([np.zeros(s.n), offsets, offsets[left] + offsets[right]])
        y = s.batch(0.5 + (0.5 - 2 * step) * v + probes)
        if not np.isfinite(y).all():
            raise UnreliableModel
        u = y[1 : 1 + s.n]
        z = np.zeros((s.n, s.n))
        z[left, right] = z[right, left] = (y[s.n + 1 :] - u[left]) - (u[right] - y[0])
        mats.append(z)
    m = np.stack(mats)
    F = np.eye(s.n)
    reserve = _reserve(s.n, sum(len(g) * (len(g) + 1) for g in groups))
    for g in groups:
        width = len(g)
        if width < 2:
            continue
        a, b = np.triu_indices(width)
        tables = m[:, g][:, :, g]
        best = None
        # Local samples have zeros outside this block. Keep them local so
        # a subsequent block never tries to normalize an all-zero vector.
        history = list(vs)
        for attempt in range(7):
            try:
                frame = joint(tables[::-1] if attempt else tables, tolerance=5.0)
                if best is None or np.linalg.cond(frame) < np.linalg.cond(best):
                    best = frame
                if np.linalg.cond(best) < 2.2:
                    break
            except (UnreliableModel, np.linalg.LinAlgError):
                pass
            price = 1 + width * (width + 3) // 2
            if price > s.remaining - reserve or attempt == 6:
                break
            vec = _blocks._diverse(s, [g], np.stack(history))
            history.append(vec)
            probes = np.vstack(
                [np.zeros(s.n), offsets[g], offsets[g[a]] + offsets[g[b]]]
            )
            y = s.batch(0.5 + (0.5 - 2 * step) * vec + probes)
            if not np.isfinite(y).all():
                break
            u = y[1 : 1 + width]
            z = np.zeros((width, width))
            z[a, b] = z[b, a] = (y[1 + width :] - u[a]) - (u[b] - y[0])
            tables = np.concatenate([tables, z[None]])
        if best is None:
            raise UnreliableModel
        F[np.ix_(g, g)] = best
    return unit(np.linalg.inv(F).T, axis=1)


def _descend(s, h=0.012):
    """Use spare evaluations to improve the incumbent before the full fit."""
    x = s.x
    n = s.n
    y = s.best
    inverse = s.eye.copy()
    prev = old = None
    scale = np.asarray([1.0, 0.6, 0.39, 0.22, 0.13, 0.075, 0.032, 0.014, 0.005])
    while s.remaining >= n + len(scale):
        e = np.where(x > 0.5, -h, h)
        grad = (s.batch(x + s.eye * e) - y) / e
        if prev is not None:
            move = x - prev
            diff = grad - old
            r = diff @ move
            if r > 0:
                d = inverse @ diff
                inverse += (1 + diff @ d / r) * np.outer(move, move) / r - (
                    np.outer(move, d) + np.outer(d, move)
                ) / r
        else:
            inverse /= max(np.linalg.norm(grad), 1e-50)
        direction = unit(-inverse @ grad)
        prev = x
        old = grad
        s.batch(x + direction * scale[:, None])
        if s.best >= y:
            break
        x = s.x
        y = s.best


def search(s):
    """Budget the fit after checking the leading mode, sparsity and block sizes."""
    residuals = []
    if not (
        s.attempt(
            26, _chords._evidence, residuals, center=getattr(s, "central_cost", None)
        )
        == 8
        and len(residuals) == 2
        and max(residuals) <= 0.003 * 0.06**2
    ):
        return
    if not _blocks.sparse_leading(s):
        return

    gs = s.attempt(
        int(0.23 * s.remaining), _pivots, np.sign(np.sin(np.arange(s.n) + 1.0))
    )
    if not gs:
        return
    if max(map(len, gs)) > s.n * 0.5:
        return
    before = s.best

    # Allow for the shared zero node, the center, sign probes and final line.
    pairs = sum(len(g) * (len(g) + 1) for g in gs)
    cost = s.n + 1 + pairs // 2
    room = s.remaining - _reserve(s.n, pairs)
    count = min(13 if s.n < 70 else 8, (room - 6 * s.n) // cost)
    if count < (9 if s.n < 70 else 8):
        return

    spare = room - count * cost - 6 * s.n
    s.attempt(min(10 * s.n, spare), _descend, 0.021)
    rows = _axes(s, gs, count)
    # The transfer solves a system of width len(g)**2. Limit that cost
    # and keep the original direct fit for small dimensions or large blocks.
    if s.n >= 70 and max(map(len, gs)) <= 20:
        fixed, terms, weak = _shared_fit(s, rows, gs)
        s.attempt(19 * s.n + 186, _predict, fixed, terms)
        # Allow for the translated fit, direct center, signs and final polish.
        price = 7 * sum(len(g) * (len(g) + 1) for g in weak) + 25 * s.n + 199
        if weak and s.remaining >= price:
            fixed = _refine(s, fixed, weak)
            _predict(s, fixed)
    else:
        fixed = _refine(s, rows, gs)
        _predict(s, fixed)
    if s.best < before:
        from .._local import polish

        s.attempt(
            6 * s.n + 12,
            polish,
            high=1.0e-5,
            directions=unit(np.linalg.inv(fixed).T, axis=1),
        )
        s.attempt(min(80 * s.n, s.n * s.n), bfgs)
