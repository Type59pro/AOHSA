"""Find a common descent target from gradients and curvature at distinct points."""

from dataclasses import dataclass

import numpy as np

from .._local import gradient, line, segment, unit
from ._orientation import normalized, samples


@dataclass
class Alignment:
    error: float
    center: np.ndarray
    tangent: np.ndarray | None = None
    response: np.ndarray | None = None


def _center(points, matrices, gradients, s=None, radius=0.3, iterations=2):
    """Seek y such that H_i (y - x_i) is parallel to each local gradient.

    Projecting out that gradient avoids dividing by small individual
    eigenvalues. The condition is invariant under a smooth, strictly
    increasing scalar change with nonzero derivative at the samples.
    """
    size = points.shape[1]
    hessians = normalized(matrices)
    normal = unit(gradients, axis=1)[:, :, None]
    projected = hessians - normal @ (normal.transpose(0, 2, 1) @ hessians)
    system = projected.reshape(-1, size)
    target = (projected @ points[:, :, None]).ravel()
    center = np.linalg.lstsq(system, target, rcond=1e-10)[0]
    residual = np.linalg.norm(system @ center - target)
    if s is None:
        scale = np.linalg.norm(target - system @ points.mean(axis=0))
        return Alignment(residual / max(scale, 1e-22), center)

    # Estimate a correction by observing how gradients turn toward the
    # current centre. All finite differences go through the same ledger.
    scale = np.linalg.norm(points - points.mean(axis=0))
    magnitude = np.linalg.norm(matrices, axis=(1, 2))[:, None]
    squared = np.linalg.norm(gradients, axis=1) ** 2
    ratio = 0.36
    for _ in range(iterations):
        probes = (1 - ratio) * points + ratio * center
        if np.max(abs(probes - 0.5)) > 0.499999:
            break
        moved = np.stack([gradient(s, x, 2.8e-5 * radius) for x in probes])
        parallel = np.sum(gradients * moved, axis=1) / squared
        if parallel.min() < 1e-4:
            break
        change = (moved / parallel[:, None] - gradients) * ((1 - ratio) / ratio)
        delta = np.linalg.lstsq(system, (change / magnitude).ravel(), rcond=1e-10)[0]
        if np.linalg.norm(delta) > 0.25:
            break
        center = center - delta
        s.test(center)
    return Alignment(residual / (1e-19 + scale), center)


def _valley(points, matrices, previous=None):
    """Look for one direction with a nearly constant curvature response."""
    n = points.shape[1]
    difference = (matrices[1:] - matrices[0]).reshape(-1, n)
    _, values, basis = np.linalg.svd(difference, full_matrices=False)
    if previous is None:
        axis = basis[-1]
        response = unit(matrices.mean(axis=0) @ axis)
    else:
        axis, response = previous.tangent, previous.response

    # Remove the common response and anchor the otherwise free direction
    # near the samples to obtain one point on the estimated valley.
    projected = (np.eye(n) - response[:, None] * response) @ matrices
    weight = np.linalg.norm(projected)
    system = np.vstack([projected.reshape(-1, n), axis * weight])
    offsets = (projected @ points[:, :, None]).ravel()
    target = np.r_[offsets, (axis @ points.mean(axis=0)) * weight]
    center = np.linalg.lstsq(system, target, rcond=1e-10)[0]
    scale = max(np.linalg.norm(target - system @ points.mean(axis=0)), 1e-22)
    loss = np.linalg.norm(system @ center - target) / scale
    if np.max(abs(center - 0.5)) > 0.5:
        lo, hi = segment(center, axis)
        if lo <= hi:
            center += axis * 0.5 * (lo + hi)
    quality = max(loss, values[-1] / (values[-2] + 1e-22))
    return Alignment(quality, center, axis, response)


def agreement(s, points, matrices, gradients):
    """Reserve a longer visit only for a sufficiently consistent estimate."""
    radial = _center(points, matrices, gradients)
    valley = _valley(points, matrices)
    result = min((radial, valley), key=lambda item: item.error)
    if result.error >= 0.004:
        return None
    if result.tangent is None:
        # The projection can strongly amplify cancellation in the small
        # differences. Repeat with a longer step before committing the arm.
        matrices, gradients, points, _ = samples(s, points, 1.6e-4)
        result = _center(points, matrices, gradients, s, iterations=3)
    return result if np.max(abs(result.center - 0.5)) <= 0.5 else None


def follow(s, estimate):
    """Reduce the scale, rejecting directions that cease to agree."""
    radius = 0.3
    for k in range(6):
        if estimate.error > 0.4 or np.max(abs(estimate.center - 0.5)) > 0.5:
            return
        value = s.test(estimate.center)
        axis = estimate.tangent
        if axis is not None:
            if estimate.error > 0.06:
                return
            line(s, estimate.center, value, axis, grid=13, steps=42, keep=1)
        if k == 5:
            return
        if axis is None:
            radius *= (0.36, 0.043, 0.04)[min(k, 2)]
            pair = s.rng.uniform(-1.0, 1.0, (2, s.n))
            points = s.x + radius * np.concatenate((pair, -pair))
            h = 0.00068 * radius * 2.65 ** max(k - 1, 0)
        else:
            radius *= 0.006 if k else 0.08
            offsets = s.rng.uniform(-1.0, 1.0, (3, s.n))
            points = s.x + radius * (
                offsets + np.arange(-2.0, 3.0, 2.0)[:, None] * axis
            )
            h = min(0.12, 0.00075 * 6 ** max(k - 1, 0)) * radius
        matrices, gradients, points, _ = samples(s, points, h)
        if axis is None:
            estimate = _center(points, matrices, gradients, s, radius)
        else:
            estimate = _valley(points, matrices, estimate if k else None)
