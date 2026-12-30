"""Estimate a shared descent direction from high-order variation on long chords."""

import numpy as np

from .._local import bfgs, segment, unit
from .._search import UnreliableModel


def _evidence(s, residuals=None, *, center=None):
    """Require a common positive sixth or eighth mode with a small higher-order tail."""
    nodes = np.cos(np.arange(13) * np.pi / 12)
    design = np.polynomial.chebyshev.chebvander(nodes, 12)
    common = None
    for frequency in (1.56, 2.77):
        delta = 0.47 * np.sin((np.arange(s.n) + 0.23) * frequency)
        if center is None:
            y = s.batch(0.5 + nodes[:, None] * delta)
        else:
            # The middle Chebyshev node is the already sampled box center.
            y = np.insert(
                s.batch(0.5 + np.delete(nodes, 6)[:, None] * delta), 6, center
            )
        if not np.isfinite(y).all():
            return False
        terms = np.linalg.solve(design, y - y[6])
        floor = 2048 * np.finfo(float).eps * np.max(abs(y))
        degree = next(
            (
                k
                for k in (8, 6)
                if terms[k]
                > max(floor, 1.0e-6 * np.ptp(y), 100 * max(abs(terms[k + 1 :])))
            ),
            None,
        )
        if not degree or (common is not None and degree != common):
            return False
        if residuals is not None and degree == 8:
            residuals.append(max(abs(terms[9:])) / terms[8])
        common = degree
    return common


def _center(s, rows, power):
    """Translate the leading even term of each fitted dual line to its center."""
    dual = np.linalg.inv(rows).T
    top = np.stack([_chord(s, v, power, dual)[0] for v in dual])
    rows = unit(top @ rows, axis=1)
    dual = np.linalg.inv(rows).T
    if np.linalg.cond(rows) > 30:
        raise UnreliableModel
    nodes = np.cos(np.arange(13) * np.pi / 12)
    w = np.linalg.pinv(np.polynomial.polynomial.polyvander(nodes, power))[-2:].T
    radius = 0.49 / np.max(abs(dual), axis=1)
    pts = 0.5 + nodes[None, :, None] * dual[:, None] * radius[:, None, None]
    values = s.batch(pts.reshape(-1, s.n)).reshape(s.n, -1)
    if not np.isfinite(values).all():
        raise UnreliableModel
    low, top = (values @ w).T
    if not np.isfinite(top).all() or np.min(top) <= 1.0e-12 * np.max(abs(values)):
        raise UnreliableModel
    s.test(0.5 - (low * radius / (power * top)) @ dual)


def _chord(s, v, count, probes=None):
    """Use the leading two cosine coefficients of a gradient on a box chord."""
    v = v * (0.49 / np.max(abs(v)))
    a = np.cos(np.arange(count) * np.pi / (count - 1))
    weights = (-1.0) ** np.arange(count)
    weights[[0, -1]] *= 0.5
    if probes is None:
        probes = s.eye
    offsets = np.vstack((probes, np.zeros(s.n)))
    if np.max(abs(offsets)) > 3:
        raise UnreliableModel
    points = 0.5 + a[:, None, None] * v + 0.003 * offsets
    y = s.batch(points.reshape(-1, s.n)).reshape(count, -1)
    if not np.isfinite(y).all():
        raise UnreliableModel
    values = y[:, :-1] - y[:, -1:]
    return weights @ values, (weights * a) @ values


def _axes(s, count):
    """Deflate already measured directions, then refine along the dual frame."""
    rows = []
    projection = s.eye.copy()
    for _ in range(s.n):
        candidates = s.rng.normal(size=(4, s.n)) @ projection
        candidates *= 0.488 / abs(candidates).max(axis=1, keepdims=True)
        spread = s.batch(0.5 + candidates) + s.batch(0.5 - candidates)
        if not np.isfinite(spread).all():
            raise UnreliableModel
        v = candidates[spread.argmax()]
        for _ in range(3):
            u = unit(_chord(s, v, count)[0])
            v = projection @ u
        if v @ v < 1.0e-8:
            raise UnreliableModel
        rows.append(u)
        projection -= np.outer(v, v) / (v @ v)
        projection = 0.5 * (projection + projection.T)
    rows = np.stack(rows)
    for _ in range(2):
        if np.linalg.cond(rows) > 200:
            raise UnreliableModel
        rows = np.stack([unit(_chord(s, v, count)[0]) for v in np.linalg.inv(rows).T])
    return rows


def _predict(s, rows):
    """Estimate an affine center and the signed contributions of coupled axes."""
    dual = np.linalg.inv(rows).T
    top, lower = map(np.stack, zip(*[_chord(s, v, 8, dual) for v in dual]))
    # Express the lower mode in the corrected frame before suppressing self terms.
    updated = unit(top @ rows, axis=1)
    if np.linalg.cond(updated) > 30:
        raise UnreliableModel
    basis = np.linalg.inv(updated).T
    coupling = lower @ rows @ basis.T
    np.fill_diagonal(coupling, 0.0)
    # On each dual line, removing the seventh power translates its leading
    # even term to its center. The eighth power supplies relative scales.
    nodes = np.cos(np.arange(9) * np.pi / 8)
    weights = np.linalg.inv(np.vstack([nodes**i for i in range(9)]))[:, 7:]
    radius = 0.49 / abs(basis).max(axis=1)
    pts = 0.5 + nodes[None, :, None] * basis[:, None] * radius[:, None, None]
    y = s.batch(pts.reshape(-1, s.n)).reshape(s.n, -1)
    if not np.isfinite(y).all():
        raise UnreliableModel
    c7, c8 = (y @ weights).T
    if np.min(c8) <= 1.0e-12 * np.max(abs(y)):
        raise UnreliableModel
    center = 0.5 - (c7 * radius / (8 * c8)) @ basis
    if not np.isfinite(center).all():
        raise UnreliableModel
    s.test(center)
    frame = basis * (radius / (c8 / np.median(c8)) ** 0.125)[:, None]
    frame /= np.median(np.linalg.norm(frame, axis=1))
    dominant = coupling[abs(coupling).argmax(axis=0), np.arange(s.n)]
    direction = np.sign(-dominant) @ frame
    lo, hi = segment(center, direction)
    if hi > lo:
        s.batch(center + np.linspace(lo, hi, 411)[:, None] * direction)


def cost(n, count):
    """Exact upper bound including two screening chords and the final line."""
    return 26 + (5 * count + 8) * n * (n + 1) + 17 * n + 412


def _attempt(s, count, power, allow_blocks=False):
    before = s.best
    # Test for sparse leading curvature only if the extra tile fits in
    # the optional local-search allowance. Dense cases retain the old fit.
    tile = 7 * (1 + 10 + 25)
    if (
        allow_blocks
        and power == 8
        and count == 2
        and s.n >= 10
        and s.population is not None
        and s.budget < 1500 * s.population.size
        and s.remaining >= cost(s.n, count) - 26 + tile
    ):
        from . import _blocks

        if _blocks.sparse_leading(s):
            rows = s.attempt(
                10 * s.n * (s.n + 1) + 8 * s.n - tile, _blocks.leading_frame
            )
            if rows is None:
                return
        else:
            rows = _axes(s, count)
    else:
        rows = _axes(s, count)
    if power == 8:
        _predict(s, rows)
    else:
        _center(s, rows, power)
    if s.best < before:
        s.attempt(120 * s.n, bfgs)


def search(s, grant):
    if grant < cost(s.n, 2):
        return
    # Keep the ordinary hunt's curvature reserve even on a successful prediction.
    limit = s.remaining - 2 * s.n * (s.n + 1)
    with s.stage("chords"), s.allowance(limit):
        residuals = []
        power = s.attempt(26, _evidence, residuals)
        # Differencing divides by the squared step. Require evidence for
        # three digits of headroom before trying the sparse curvature fit.
        allow_blocks = len(residuals) == 2 and max(residuals) <= 0.001 * 0.06**2
        if not power:
            return
        at = s.ne
        # Precede expensive model fitting with one small local search only
        # when it still leaves the complete compact fit and its reserve.
        if (
            power == 8
            and s.budget < 1500 * s.population.size
            and grant >= cost(s.n, 2) + 30 * s.n
        ):
            s.attempt(30 * s.n, bfgs)
        for count in (2, 8):
            charge = cost(s.n, count) - 26
            if min(s.remaining, grant - 26 - (s.ne - at)) < charge:
                return
            s.attempt(charge + 120 * s.n, _attempt, count, power, allow_blocks)
