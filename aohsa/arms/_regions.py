"""Search for regions whose downhill direction is not explained by earlier probes."""

import numpy as np

from .._local import line, unit
from .._search import UnreliableModel


def _direction(s, x, frame, mixtures):
    """Measure axis curvature and test predictions along independent combinations."""
    n, h = s.n, 4e-5
    offsets = np.vstack([frame, mixtures @ frame]) * h
    value = s.test(x)
    plus, minus = s.batch(x + offsets), s.batch(x - offsets)
    gradient = (plus[:n] - minus[:n]) / (2 * h)
    bend = ((plus - value) + (minus - value)) / h**2
    diagonal = bend[:n]
    # The common frame was found only after allowing an unknown scalar
    # transformation. Estimate its local contribution from mixed directions.
    residual = bend[n:] - (mixtures**2) @ diagonal
    outer = (mixtures @ gradient) ** 2 - (mixtures**2) @ (gradient**2)
    scale = (outer @ residual) / max(outer @ outer, 1e-40)
    shape = abs(diagonal - scale * gradient**2)
    peak = shape.max()
    if not peak > 1e-12:
        raise UnreliableModel
    error = np.linalg.norm(residual - outer * scale) / (
        np.linalg.norm(bend[n:]) + 1e-90
    )
    step = (gradient / np.maximum(shape, 0.00001 * peak)) @ frame
    return value, unit(step), error, shape / peak


def _known(s, x, frame, mixtures, memory):
    """Compare a cheap gradient projection with those of local quadratic models."""
    directions = mixtures[:3]
    step = (directions @ frame) * 2e-5
    measured = unit(s.batch(x + step) - s.batch(x - step))
    models = np.asarray(memory)
    shifts = x @ frame.T - models[:, 0]
    predicted = unit((shifts * models[:, 1]) @ directions.T, axis=1)
    return np.max(np.sum(measured * predicted, axis=1)) > 0.9996


def _explore(s, hunt):
    frame, memory = hunt.basis, hunt.memory
    mixtures = s.rng.choice([-1.0, 1.0], (7, s.n)) / np.sqrt(s.n)
    x = s.rng.uniform(0.02, 0.98, s.n)
    if memory and _known(s, x, frame, mixtures, memory):
        hunt.counters.skipped += 1
        return
    hunt.counters.probes += 1
    start, direction, error, metric = _direction(s, x, frame, mixtures)
    if error > 0.15:
        return
    old = s.best
    point, value = line(s, x, start, direction, grid=15, keep=1, steps=11)
    if value < start and error < 0.1 and len(memory) < 150:
        center = point @ frame.T
        if all(np.linalg.norm(center - other) > 0.04 for other, _ in memory):
            memory.append((center, metric))
    if value >= old:
        return
    for _ in range(2):
        start, direction, _, _ = _direction(s, point, frame, mixtures)
        point, current = line(s, point, start, direction, grid=11, keep=1, steps=18)
        if current >= value:
            return
        value = current


def regions(s, hunt):
    """Share the frame across visits. Only the current arm pays for its trials."""
    while s.remaining:
        before = s.ne
        s.attempt(s.remaining, _explore, hunt)
        if s.ne == before:
            return
