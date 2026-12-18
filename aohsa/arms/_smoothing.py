"""Estimate directions using symmetric perturbations at changing radii."""

import numpy as np

from .._local import unit


def _ranks(values):
    """Use average ranks so equal responses cannot bias a paired direction."""
    ordered = np.sort(values)
    lo = ordered.searchsorted(values, side="left")
    hi = ordered.searchsorted(values, side="right")
    return (lo + hi - 1) * 0.5


def _sequence(s, hunt):
    n = s.n
    points = hunt.operators[0].points
    spread = (
        0.02
        if points is None
        else np.sqrt(np.mean(np.square(points - np.mean(points, axis=0))))
    )
    low = np.clip(0.04 * spread, 1e-10, 0.01)
    high = np.clip(12.0 * spread, 0.06, 0.31)
    radius = 10.0 ** s.rng.uniform(np.log10(low), np.log10(high))
    steps = np.geomspace(0.17, 2.8, 6)
    prior = s.best
    point = s.x
    for i in range(8):
        samples = s.rng.normal(size=(n, n))
        directions = np.linalg.qr(samples)[0] if not i else unit(samples, axis=1)
        delta = directions * radius * np.sqrt(n)
        values = s.batch(point + np.vstack([delta, -delta]))
        ranks = _ranks(values)
        slopes = ranks[:n] - ranks[n:]
        heading = unit(slopes @ directions)
        trials = point - steps[:, None] * (radius * np.sqrt(n)) * heading
        scores = s.batch(trials)
        # Briefly allow uphill moves on this private path. Its endpoint
        # need not improve upon the global incumbent kept by the ledger.
        point = np.clip(trials[scores.argmin()], 0.0, 1.0)
        if i % 3 == 2:
            radius *= 1.21 if s.best < prior else 0.32
            prior = s.best


def smooth(s, hunt):
    """Keep any improvement, including those on a discarded measurement."""
    while s.remaining:
        start = s.ne
        s.attempt(s.remaining, _sequence, hunt)
        if start == s.ne:
            return
