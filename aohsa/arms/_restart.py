"""Budgeted covariance restarts for persistent fine-scale variation."""

import numpy as np

from ._covariance import Covariance
from ._multiscale import _descent, explore, rough


def _visit(s, counters, allowance, sigma, damping, *, accelerate=True):
    """Start at the incumbent, retaining the configured population size."""
    if s.population is None or min(s.remaining, allowance) < s.population.size:
        return
    start, old = s.ne, s.best
    arm = Covariance()
    arm._initialize(s)
    if getattr(s, "spread_restarts", False) and np.all(s.x == 0.5):
        arm.center = s.rng.uniform(0.08, 0.92, s.n)
    arm.sigma = sigma
    arm.damping *= damping
    if accelerate and s.n >= 24 and s.budget >= 1500 * s.population.size:
        arm.accelerate(6.5)
    try:
        with s.stage("population"):
            s.attempt(allowance, arm, None)
    finally:
        calls = s.ne - start
        if calls:
            s.starts.append(calls)
            s.arm_counts[1] += calls
            counters.visits[1] += 1
            counters.gains[1] += int(s.best < old)
            counters.resets[1] += 1


def retry(s, counters, batches):
    """Use short, contracting visits when global roughness fades locally."""
    from .._local import bfgs

    size = s.population.size
    for i in range(40):
        if s.remaining < 20 * size:
            break
        _visit(s, counters, batches * size, 0.032, 0.45, accelerate=False)
        if i % 2:
            s.attempt(20 * s.n, bfgs)


def irregular(matrices, gradients, step):
    """Require large curvature relative to the slope at two independent sites."""
    a = np.linalg.norm(matrices, axis=(1, 2)) * step
    b = np.linalg.norm(gradients, axis=1)
    return bool(np.count_nonzero(a > 0.05 * np.maximum(b, 1e-60)) >= 2)


def _compact(s, counters):
    size = s.population.size
    for i in range(24):
        if s.remaining < 10 * size:
            break
        _visit(s, counters, 105 * size, 0.15, 0.78)
        if i % 2:
            s.attempt(30 * s.n, _descent, 0.0015)


def after_fit(hunt):
    """Verify evidence from existing orientation probes before spending more."""
    s = hunt.s
    if not hunt.irregular or s.remaining < 100 * s.n:
        return
    with s.stage("roughness"), s.numerics():
        s.rough_search = bool(s.attempt(15, rough))
    if s.rough_search:
        with s.stage("model"), s.numerics():
            s.attempt(0.90 * s.remaining, _compact, hunt.counters)
        s.population.admit(s)


def _short(s, counters):
    """Keep the rest of this visit for the multiscale search."""
    # Split only if each restart has enough full batches for its dimension.
    size = int(0.6 * s.remaining)
    turns = max(1, round(size / (s.population.size * (65 + 2.2 * s.n))))
    for i in range(turns):
        _visit(s, counters, size // turns, 0.12 / (1 + i), 0.75)
    s.attempt(s.remaining, explore)


def launch(s, counters):
    """Leave a reserve for the existing arms and the final local search."""
    if getattr(s, "curved_well", False):
        from . import _terrain

        with s.stage("terrain"):
            s.attempt(0.945 * s.remaining, _terrain.search)
            if getattr(s, "revisit_frame", None) is not None:
                from .._local import polish
                from . import _valleys

                s.attempt(
                    0.985 * s.remaining, _valleys.recheck_spacing, s.revisit_frame
                )
                s.attempt(
                    0.985 * s.remaining, polish, high=1e-6, directions=s.revisit_frame
                )
    tilted = getattr(s, "tilted_probe", False) and s.remaining >= 250 * s.n
    if (
        getattr(s, "spread_restarts", False)
        and np.all(s.x == 0.5)
        and (
            s.budget < 1500 * s.population.size
            or getattr(s, "radial_probe", False)
            or tilted
        )
    ):
        from ._escape import _shells, _tilted, disperse

        if getattr(s, "radial_probe", False):
            s.attempt(0.90 * s.remaining, _shells)
        elif tilted:
            s.attempt(0.90 * s.remaining, _tilted)
        s.attempt(0.88 * s.remaining, disperse, counters)
        return
    if s.budget < 1500 * s.population.size:
        s.attempt(0.94 * s.remaining, _short, counters)
    else:
        s.attempt(0.90 * s.remaining, _long, counters)


def _long(s, counters):
    """Alternate population restarts with short smoothed descents."""
    size = s.population.size
    block = int(size * (50 + 1.6 * s.n) * 2.5)
    limit = s.remaining
    for i in range(24):
        if s.remaining < 8 * size:
            break
        sigma = 0.13 if s.remaining > 0.35 * limit else (0.024, 0.015, 0.008)[i % 3]
        _visit(s, counters, block, sigma, 0.78)
        s.attempt(25 * s.n, _descent, 0.002)
