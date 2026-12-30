"""Estimate sparse curvature frames from charged samples in a unit box."""

import numpy as np
from scipy.sparse.csgraph import connected_components

from .._local import unit
from .._search import UnreliableModel
from .._structure import joint


def _groups(s, anchor, h=4.0e-5):
    """Screen one member against the remaining axes of each proposed block."""
    x = np.clip(anchor, h, 1 - 2 * h)
    base = s.test(x)
    dx = s.batch(x + h * s.eye) - base
    if not np.isfinite(dx).all():
        raise UnreliableModel
    pending = np.arange(s.n)
    groups = []
    while len(pending):
        i = pending[0]
        y = s.batch(x + h * (s.eye[i] + s.eye[pending]))
        cross = abs((y - base - dx[i]) - dx[pending])
        if not np.isfinite(cross).all():
            raise UnreliableModel
        mask = cross > 2.0e-5 * max(cross.max(), 1.0e-24)
        mask[0] = True
        groups.append(pending[mask])
        pending = pending[~mask]
    return groups


def _measure(s, anchor, groups, h=1.0e-5, scatter=0.004):
    """Estimate central differences on selected blocks at a common site."""
    x = np.clip(anchor + s.rng.normal(size=s.n) * scatter, 2 * h, 1 - 2 * h)
    base = s.test(x)
    ids = np.sort(np.concatenate(groups))
    diag = np.zeros(s.n)
    offsets = h * s.eye[ids]
    diag[ids] = (s.batch(x + offsets) - base) + (s.batch(x - offsets) - base)
    for g in groups:
        i, j = np.triu_indices(len(g), 1)
        a, b = g[i], g[j]
        v = h * (s.eye[a] + s.eye[b])
        y = (s.batch(x + v) - base) + (s.batch(x - v) - base)
        m = np.diag(diag[g])
        m[i, j] = m[j, i] = (y - diag[a] - diag[b]) * 0.5
        if not np.isfinite(m).all():
            raise UnreliableModel
        yield m


def local_frame(s, anchor, *, interior=False):
    """Reject a dense partition before acquiring three symmetric stencils."""
    # Clipping a perturbed exterior point repeatedly measures the same face.
    # Move the sampling site first. The incumbent remains at its actual point.
    if interior:
        anchor = np.clip(anchor, 0.05, 0.95)

    def measure(selected):
        if interior:
            return _measure(s, anchor, selected, h=6e-6, scatter=0.008)
        return _measure(s, anchor, selected)

    groups = _groups(s, anchor)

    def cost_of(parts):
        return 1 + sum(len(g) * (len(g) + 1) for g in parts)

    cost = cost_of(groups)
    # A weak interaction at one site can isolate a small fragment. Reserve
    # all original stencils while verifying the partition at another site.
    if interior and min(map(len, groups)) <= 2:
        alternate = 0.5 + 0.9 * (anchor - 0.5)
        second = s.attempt(s.remaining - 3 * cost, _groups, alternate)
        if (
            second
            and min(map(len, second)) > min(map(len, groups))
            and 3 * cost_of(second) <= s.remaining
        ):
            groups = second
            cost = cost_of(groups)
    if 3 * cost > s.remaining:
        raise UnreliableModel
    tables = [list(measure(groups)) for _ in range(3)]
    frame = np.eye(s.n)
    for g, items in zip(groups, zip(*tables)):
        if len(g) == 1:
            continue
        block = np.stack(items)
        try:
            directions = joint(block, tolerance=0.0001)
        except (UnreliableModel, np.linalg.LinAlgError):
            # Keep every reliable block. Only pay for a replacement if it fits.
            charge = 3 * (1 + len(g) * (len(g) + 1))
            if charge <= s.remaining:
                fresh = np.stack([next(measure([g])) for _ in range(3)])
                try:
                    directions = joint(fresh, tolerance=0.10)
                except (UnreliableModel, np.linalg.LinAlgError):
                    directions = joint(block, tolerance=0.10)
            else:
                directions = joint(block, tolerance=0.10)
        frame[np.ix_(g, g)] = directions
    return frame


def _modes(s, direction, offsets, h):
    """Sixth Chebyshev mode at each translated chord, including the origin."""
    nodes = np.cos(np.arange(7) * np.pi / 6)
    weights = (-1.0) ** np.arange(7)
    weights[[0, -1]] *= 0.5
    x = (0.5 - h) * direction
    pts = (0.5 - h) + nodes[:, None, None] * x + offsets
    values = s.batch(pts.reshape(-1, s.n)).reshape(7, -1)
    if not np.isfinite(values).all():
        raise UnreliableModel
    return weights @ values


def sparse_leading(s, h=0.06):
    """Check a five by five cross section before building a full matrix."""
    ids = np.linspace(0, s.n - 1, 10, dtype=int)
    i, j = ids[::2], ids[1::2]
    u = h * s.eye
    pairs = (u[i, None] + u[None, j]).reshape(-1, s.n)
    offsets = np.vstack([np.zeros(s.n), u[ids], pairs])
    direction = np.sign(np.sin(np.arange(s.n) + 1.0))
    y = _modes(s, direction, offsets, h)
    cross = abs((y[11:].reshape(5, 5) - y[1:11:2, None]) - (y[None, 2:11:2] - y[0]))
    return np.median(cross) < 1.0e-6 * np.max(abs(y))


def _matrix(s, direction, ij, h=0.06):
    """Mixed differences remove orders seven and eight in the chord variable."""
    i, j = ij
    u = h * s.eye
    offsets = np.vstack([np.zeros(s.n), u, u[i] + u[j]])
    y = _modes(s, direction, offsets, h)
    dx = y[1 : 1 + s.n]
    m = np.zeros((s.n, s.n))
    m[i, j] = m[j, i] = (y[1 + s.n :] - dx[i]) - (dx[j] - y[0])
    return m


def _diverse(s, groups, history):
    """Choose the least aligned available projection within each block."""
    options = s.rng.choice([-1.0, 1.0], (32, s.n)) * s.rng.uniform(0.58, 1.0, (32, s.n))
    chosen = np.zeros(s.n)
    for g in groups:
        x = unit(options[:, g], axis=1)
        y = unit(history[:, g], axis=1)
        scores = abs(x @ y.T).max(axis=1)
        chosen[g] = options[scores.argmin(), g]
    return chosen


def leading_frame(s):
    """Spend the compact fit allowance on independent, restricted projections."""
    direction = s.rng.choice([-1.0, 1.0], s.n)
    first = _matrix(s, direction, np.triu_indices(s.n))
    cutoff = max(28 * np.median(abs(first)), np.max(abs(first)) * 5e-7)
    k, labels = connected_components(abs(first) > cutoff, directed=False)
    groups = [np.flatnonzero(labels == j) for j in range(k)]
    ij = np.where(np.triu(labels[:, None] == labels[None, :]))
    count = min(6, 1 + s.remaining // (7 * (1 + s.n + len(ij[0]))))
    if count < 4:
        raise UnreliableModel
    seq = [direction]
    matrices = [first]
    for _ in range(count - 1):
        vec = _diverse(s, groups, np.stack(seq))
        seq.append(vec)
        matrices.append(_matrix(s, vec, ij))
    m = np.stack(matrices)
    frame = np.eye(s.n)
    for g in groups:
        if len(g) > 1:
            block = m[:, g][:, :, g]
            frame[np.ix_(g, g)] = joint(block, tolerance=0.15)
    return unit(np.linalg.inv(frame).T, axis=1)
