"""Low-degree models built from metered samples in the unit box."""

import numpy as np
from scipy.optimize import minimize

from .._search import UnreliableModel


def _slice(s):
    """Test the degree on a line through the box before buying a full model."""
    direction = np.cos(1.9 * np.arange(s.n))
    y = s.batch(0.5 + np.linspace(-0.42, 0.42, 7)[:, None] * direction)
    if not np.isfinite(y).all() or np.ptp(y) <= 0:
        raise UnreliableModel
    return direction, y


def _stencil(s, x):
    """Curvature and slope scaled by the squared probe spacing.

    Use just one corner per coordinate pair. The bias in mixed entries is
    affine in x for quartics and cancels in the second difference below.
    """
    h = 0.2
    value = s.test(x)
    plus = s.batch(x + h * s.eye)
    minus = s.batch(x - h * s.eye)
    matrix = np.diag(plus + minus - 2 * value)
    for j in range(1, s.n):
        pair = s.batch(x + h * (s.eye[:j] + s.eye[j]))
        matrix[j, :j] = matrix[:j, j] = pair - plus[j] - plus[:j] + value
    if not np.isfinite(matrix).all():
        raise UnreliableModel
    return matrix, (plus - minus) * 0.5 * h


def quadratic(s):
    """Offer a minimum on the resolved positive subspace of a short group."""
    _, y = _slice(s)
    if np.max(abs(np.diff(y, n=3))) > 1e-5 * np.ptp(y):
        return
    center = np.full(s.n, 0.5)
    matrix, slope = _stencil(s, center)
    values, frame = np.linalg.eigh(matrix)
    if values[-1] <= 0 or values[0] < -1e-4 * values[-1]:
        return
    keep = values > 1e-9 * values[-1]
    step = frame[:, keep] @ ((frame[:, keep].T @ slope) / values[keep])
    s.test(center - step)


def _frame(s, x, direction):
    """Jointly diagonalize two contractions of the fourth derivative."""
    origin = _stencil(s, x)[0]

    def change(offset):
        return _stencil(s, x + offset)[0] + _stencil(s, x - offset)[0] - 2 * origin

    left = change(0.28 * direction)
    right = change(0.27 * np.sin(2.39 * (np.arange(s.n) + 1)))
    values, basis = np.linalg.eigh(left + right)
    if values[-1] <= 0 or values[0] < -1e-8 * values[-1]:
        raise UnreliableModel

    # Whiten only directions with measurable fourth-order variation.
    keep = values > 1e-9 * values[-1]
    white = basis[:, keep] / np.sqrt(values[keep])
    _, rotation = np.linalg.eigh(white.T @ left @ white)
    columns = white @ rotation
    basis[:, keep] = columns / np.linalg.norm(columns, axis=0)
    return basis


def _coefficients(s, center, value, basis):
    """Fit linear, quadratic, pairwise cubic and diagonal quartic terms."""
    pos, neg, far, rev = (s.batch(center + t * basis) - value for t in (1, -1, 2, -2))
    even = (pos + neg) / 2
    odd = (pos - neg) / 2
    fourth = ((far + rev) / 2 - 4 * even) / 12
    diagonal = ((far - rev) / 2 - 2 * odd) / 6
    linear = odd - diagonal
    square = np.diag(even - fourth)
    cubic = np.diag(diagonal)
    for j in range(1, s.n):
        pp = s.batch(center + basis[j] + basis[:j]) - value - pos[j] - pos[:j]
        mp = s.batch(center - basis[j] + basis[:j]) - value - neg[j] - pos[:j]
        pm = s.batch(center + basis[j] - basis[:j]) - value - pos[j] - neg[:j]
        cubic[j, :j] = (pp + mp) / 2
        cubic[:j, j] = (pp + pm) / 2
        square[j, :j] = square[:j, j] = -(mp + pm) / 4
    return linear, square, cubic, fourth


def quartic(s):
    """Try a rotated polynomial valley, checking the fitted values off-axis."""
    direction, y = _slice(s)
    fourth_diff = np.diff(y, n=4)
    spread = np.ptp(y)
    if (
        np.max(abs(np.diff(fourth_diff))) > 1e-10 * spread
        or abs(fourth_diff[0]) < 1e-6 * spread
    ):
        return False
    x = np.full(s.n, 0.5)
    frame = _frame(s, x, direction)
    inverse = np.linalg.inv(frame)
    # Two steps along any normalized direction stay inside the box.
    h = 0.22
    basis = h * frame.T
    linear, square, cubic, fourth = _coefficients(s, x, y[3], basis)

    def model(z):
        u = z * z
        return linear @ z + z @ square @ z + u @ (cubic @ z + fourth * u)

    def gradient(z):
        u = z * z
        return (
            linear + 2 * square @ z + 2 * z * (cubic @ z + 2 * fourth * u) + cubic.T @ u
        )

    def hessian(z):
        mixed = z[:, None] * cubic
        return 2 * (square + mixed + mixed.T + np.diag(cubic @ z + 6 * fourth * z * z))

    check = 0.33 * np.sin(1.37 * (np.arange(s.n) + 1))
    for delta, value in ((0.42 * direction, y[-1]), (check, s.test(x + check))):
        residual = model(inverse @ delta / h) - (value - y[3])
        if not np.isfinite(residual) or abs(residual) > 1e-7 * spread:
            return False

    # Remove the pure cubic terms by translation for an independent start.
    center = np.divide(
        -np.diag(cubic),
        4 * fourth,
        out=np.zeros(s.n),
        where=fourth > 1e-6 * np.max(abs(fourth)),
    )
    for start in (center, inverse @ (s.x - x) / h):
        try:
            result = minimize(
                model,
                start,
                method="trust-exact",
                jac=gradient,
                hess=hessian,
                options={"gtol": 1e-9, "maxiter": 8 * s.n + 20},
            )
        except ValueError as error:
            raise UnreliableModel from error
        # Only a true function call may improve the incumbent.
        s.test(x + result.x @ basis)
    return True
