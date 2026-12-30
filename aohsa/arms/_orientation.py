"""Shared search directions from a small set of local derivatives."""

import numpy as np

from .._local import curvature, polish, sweep
from .._search import UnreliableModel
from .._structure import joint


def samples(s, points, h):
    """Central differences at each point. Return the actual clipped centres."""
    entries = [curvature(s, x, h) for x in points]
    return tuple(map(np.stack, zip(*entries)))


def normalized(matrices):
    scales = np.linalg.norm(matrices, axis=(1, 2), keepdims=True)
    if not np.all(np.isfinite(scales) & (scales > 1e-55)):
        raise UnreliableModel
    return matrices / scales


def _rotations(matrices):
    """Simultaneously reduce the off-diagonal entries by orthogonal changes of basis."""
    count, n, _ = matrices.shape
    mix = np.cos(np.arange(count) * 3.5)
    basis = np.linalg.eigh(np.sum(matrices * mix[:, None, None], axis=0))[1].T
    loss, best = np.inf, None
    eye = np.eye(n)
    ids = np.arange(n)
    for _ in range(12):
        residual = basis @ matrices @ basis.T
        diagonal = np.diagonal(residual, axis1=1, axis2=2).copy()
        residual[:, ids, ids] = 0.0
        norm = np.linalg.norm(residual)
        if norm < loss:
            loss, best = norm, basis
        if norm < 1e-10:
            break
        # Solve the linearized pairwise equations and apply a damped Cayley step.
        diff = diagonal[:, :, None] - diagonal[:, None, :]
        step = np.sum(residual * diff, axis=0) / (np.sum(diff * diff, axis=0) + 1e-22)
        peak = np.max(np.linalg.norm(step, axis=1))
        if peak < 1e-8:
            break
        step *= 0.5 / max(1.0, 2 * peak)
        basis = np.linalg.solve(eye - step, eye + step) @ basis
    return loss, best


def _correct(matrices, gradients):
    """Remove a possible scalar transformation of the objective.

    Its second derivative adds a rank-one multiple of gg' to each local
    Hessian. Seek one scalar per measurement so the corrected matrices
    commute. Project out the product of the two unknown scalars first.
    """
    outer = normalized(gradients[:, :, None] * gradients[:, None, :])
    count = len(matrices)
    i, j = np.triu_indices(count, k=1)
    eye = np.eye(count)

    def commutator(a, b):
        matrix = a[i] @ b[j]
        return (matrix - matrix.transpose(0, 2, 1)).reshape(len(i), -1)

    constant = commutator(matrices, matrices)
    linear = (
        commutator(outer, matrices)[:, :, None] * eye[i, None, :]
        + commutator(matrices, outer)[:, :, None] * eye[j, None, :]
    )
    cross = commutator(outer, outer)

    def project(values):
        coeff = np.einsum("ij,ijk->ik", cross, values) / (
            (cross**2).sum(axis=1)[:, None] + 1e-20
        )
        return values - cross[:, :, None] * coeff[:, None, :]

    def solve(a, b):
        return np.linalg.lstsq(a.reshape(-1, count), -b.ravel(), rcond=5e-5)[0]

    shifts = solve(project(linear), project(constant[:, :, None]))
    for _ in range(5):
        residual = constant + linear @ shifts + (shifts[i] * shifts[j])[:, None] * cross
        gradient = eye[i] * shifts[j, None] + eye[j] * shifts[i, None]
        delta = solve(linear + cross[:, :, None] * gradient[:, None, :], residual)
        shifts += delta
        if np.max(abs(delta)) < 1e-7:
            break
    return normalized(matrices + shifts[:, None, None] * outer)


def _orthogonal(s, matrices, gradients, hunt):
    """Only accept the extra correction when it markedly improves consistency."""
    array = normalized(matrices)
    loss, frame = _rotations(array)
    if loss <= 0.00045:
        return frame
    if np.all(np.linalg.norm(gradients, axis=1) >= 1e-25):
        corrected, new = _rotations(_correct(array, gradients))
        if corrected < min(0.1 * loss, 0.004):
            hunt.corrected = True
            return new
    return frame if loss <= 0.002 else None


def _sweeps(s, frame):
    sweep(s, frame, grid=17, steps=20, keep=1, radius=0.9)
    polish(s, high=0.001, low=1e-12, directions=frame)
    sweep(s, frame, grid=13, steps=29, keep=1, radius=0.048)


def estimate(s, hunt):
    """Prepare a shared basis and at most one longer visit by the directional arm."""
    points = s.rng.uniform(0.2, 0.8, (3, s.n))
    step = 1.25e-5
    matrices, gradients, points, values = samples(s, points, step)
    if s.round_best is not None:
        if s.population is not None:
            from ._orbit import screen as exchange

            if s.attempt(s.remaining, exchange, matrices, gradients, points):
                hunt.exchange = matrices
        if s.population is not None and s.n >= 6:
            from ._fractional import changing

            hunt.changing = s.attempt(s.remaining, changing, matrices)
        if s.population is not None and 6 <= s.n <= 20:
            from ._surface import screen

            hunt.subspace = s.attempt(
                s.remaining, screen, matrices, gradients, values, step
            )
        from ._envelope import observe

        observe(hunt, matrices, gradients, values, 1.25e-5)
        if (
            6 <= s.n < 24
            and s.population is not None
            and s.budget < 1500 * s.population.size
        ):
            from ._restart import irregular

            hunt.irregular = irregular(matrices, gradients, 1.25e-5)
    # A few pairs can cross a jump even when every axis is flat.
    quiet = np.count_nonzero(gradients, axis=1) <= 1
    sparse = np.count_nonzero(matrices, axis=(1, 2)) <= 4 * s.n
    if s.n >= 4 and np.sum(quiet & sparse) >= 2 and values.min() != values.max():
        hunt.plateau = True
        return None
    if s.n >= 5:
        from ._consensus import agreement

        hunt.alignment = s.attempt(s.remaining, agreement, points, matrices, gradients)
    frame = s.attempt(s.remaining, _orthogonal, matrices, gradients, hunt)
    if frame is not None:
        s.attempt(min(210 * s.n, 0.63 * s.remaining), _sweeps, frame)
    else:
        frame = joint(matrices, tolerance=0.01)
    return frame, np.linalg.inv(frame)
