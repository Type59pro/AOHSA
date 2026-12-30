"""Detect groups related by translations of a system of exchangeable points."""

import numpy as np
from scipy.optimize import minimize_scalar

from .._search import UnreliableModel


def radial(h, g, p):
    hz = (h @ (p - 0.5)[:, :, None]).squeeze(2)
    if not np.isfinite(hz).all():
        return False
    q = np.sum(g * hz, axis=1)
    norm = np.linalg.norm(hz, axis=1) * np.linalg.norm(g, axis=1)
    return bool(np.sum((q < -0.85 * norm) & (q < -2 * np.sum(g * g, axis=1))) >= 2)


def recover(h, n):
    # A translation of each of k directions common to m interchangeable
    # sites leaves a rank k projector with disjoint constant magnitudes.
    _, sv, v = np.linalg.svd(h, full_matrices=False)
    if sv[0] <= 0:
        return
    for r in range(3, min(n // 3, 8) + 1):
        if n % r or sv[-r] >= 0.2 * sv[-r - 1]:
            continue
        m = n // r
        W = (v[-r:].T @ v[-r:]) * m
        K = np.rint(W)
        if abs(K - W).max() > 0.42 or np.max(abs(K)) > 1 or not np.all(K @ K == m * K):
            continue
        todo = np.ones(n, bool)
        blocks = []
        while todo.any():
            j = np.flatnonzero(todo)[0]
            idx = np.flatnonzero(K[j])
            if len(idx) != m or not np.all(todo[idx]) or j not in idx:
                break
            todo[idx] = False
            blocks.append(idx)
        if not todo.any() and len(blocks) == r:
            ix = np.array(blocks)
            return ix, K[ix[:, [0]], ix]


def orthogonal(s, h, gen):
    if h is not None:
        norms = np.linalg.norm(h, axis=(1, 2))
        if np.min(norms) > 0:
            data = recover((h / norms[:, None, None]).reshape(-1, s.n), s.n)
            if data is not None:
                return data
    # Refit poorly resolved null directions from independent derivatives.
    gs = []
    for i in range(3 * s.n):
        p = gen.uniform(0.21, 0.79, s.n)
        g = s.batch(p + 1.0e-6 * s.eye) - s.batch(p - 1.0e-6 * s.eye)
        norm = np.linalg.norm(g)
        if not np.isfinite(norm) or norm <= 0:
            return
        gs.append(g / norm)
        if i + 1 in (s.n + 8, 2 * s.n, 3 * s.n):
            data = recover(np.array(gs), s.n)
            if data is not None:
                return data


def align(s, idx, sgn, gen):
    # Assign sites by matching the response to transverse increments
    # of the same length. Use two different longitudinal axes.
    r, m = idx.shape
    order = np.zeros_like(idx)

    def permutation(perp):
        steps = gen.uniform(0.65, 1.45, m)
        steps = np.cumsum(steps)
        x = np.full(s.n, 0.5)
        x[idx[perp]] += sgn[perp] * 0.6 * (steps - steps.mean()) / np.ptp(steps)
        a = np.delete(np.arange(r), perp)
        values = s.batch(x + 0.05 * s.eye[idx[a].ravel()]).reshape(len(a), m)
        ids = np.argsort(values, axis=1)
        sorted_y = np.take_along_axis(values, ids, axis=1)
        if not np.isfinite(sorted_y).all():
            return
        scale = max(np.ptp(sorted_y), 1.0e-25)
        if (
            np.max(np.ptp(sorted_y, axis=0)) > 1.0e-8 * scale
            or np.min(np.diff(sorted_y)) < 1.0e-12 * scale
        ):
            return
        return ids

    first = permutation(0)
    second = permutation(1)
    if first is None or second is None:
        return
    order[1:] = first
    order[0] = second[0, np.argsort(second[1])[first[1]]]
    return np.take_along_axis(idx, order, axis=1).T, np.take_along_axis(
        sgn, order, axis=1
    ).T


def spread(P):
    # Minimize logarithmic repulsion on a unit sphere.
    m = len(P)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    for _ in range(800):
        dif = P[:, None, :] - P[None, :, :]
        R = np.sum(dif * dif, axis=-1) + np.eye(m)
        step = np.sum(dif / R[:, :, None], axis=1)
        step -= P * np.sum(step * P, axis=1, keepdims=True)
        if np.max(abs(step)) < 1.0e-11:
            break
        P += step / m
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    return P - P.mean(axis=0)


def apply(s, axis, sign, gen):
    m, r = axis.shape
    W = spread(gen.normal(size=(m, r)))
    ray = np.zeros(s.n)
    ray[axis] = W * sign
    ray /= abs(ray).max()

    def line(a):
        return s.test(0.5 + ray * a)

    # Scale the configuration on the true objective.
    grid = 0.5 * 0.77 ** np.arange(21)
    costs = s.batch(0.5 + grid[:, None] * ray)
    ix = np.argmin(costs)
    lo = 0 if ix == len(grid) - 1 else grid[ix + 1]
    hi = 0.5 if ix == 0 else grid[ix - 1]
    minimize_scalar(line, method="bounded", bounds=(lo, hi), options={"xatol": 1.0e-14})


def hunt(s, h, seed=577):
    gen = np.random.default_rng(seed)
    data = orthogonal(s, h, gen)
    if data is None:
        return 1
    idx, sgn = data
    pt = gen.uniform(0.2, 0.8, s.n)
    other = pt.copy()
    other[idx] += gen.uniform(-0.13, 0.13, (len(idx), 1)) * sgn
    base = s.test(pt)
    if not np.isfinite(base) or abs(base - s.test(other)) > 1.0e-10 * max(
        1.0e-28, abs(base)
    ):
        return 2
    aligned = align(s, idx, sgn, gen)
    if aligned is None:
        return 3
    axis, sign = aligned
    apply(s, axis, sign, gen)
    return 0


def screen(s, matrices, gradients, points):
    if (
        not 9 <= s.n <= 96
        or getattr(s, "section_fit", False)
        or s.remaining < 7 * s.n * s.n
    ):
        return False
    if not np.isfinite(matrices).all() or not np.isfinite(gradients).all():
        return False
    if radial(matrices, gradients, points):
        return True
    norms = np.linalg.norm(matrices, axis=(1, 2))
    if np.min(norms) <= 0:
        return False
    return recover((matrices / norms[:, None, None]).reshape(-1, s.n), s.n) is not None


def rotate(s, h):
    before = s.ne
    with s.numerics(), s.stage("exchange"):
        s.shell_fit = (
            s.attempt(min(s.remaining // 3, 7 * s.n * s.n + 200), hunt, h) == 0
        )
    s.shell_calls = s.ne - before
    if s.shell_fit:
        s.population.admit(s)


def split(s, y, near, step=0.2):
    x = np.full(s.n, 0.5)
    if not np.isfinite(y) or y <= near:
        raise UnreliableModel
    a = s.test(x + step * s.eye[0])
    # m co-located objects contribute m(m-1)/2 identical terms.
    # Moving one removes m-1. A second may move that same object
    # or re-create one coincident pair by matching the displacement.
    if not np.isfinite(a) or y - a < 0.001 * (y - near):
        raise UnreliableModel
    m = round(2 * (y - near) / (y - a))
    if m < 4 or m > s.n // 3 or s.n % m:
        raise UnreliableModel
    unit = (y - a) / (m - 1)
    r = s.n // m
    pending = np.arange(s.n)
    labels = []
    signs = []
    same = np.array([0])
    for i in range(r):
        j = same[i]
        ids = pending[pending != j]
        trial = x + step * s.eye[j] + np.vstack([step * s.eye[ids], -step * s.eye[ids]])
        diff = (s.batch(trial).reshape(2, -1) - a) / unit + m - 2
        if not np.isfinite(diff).all():
            raise UnreliableModel
        vals = np.rint(diff)
        if max(abs(diff - vals).ravel()) > 0.05:
            raise UnreliableModel
        mid = np.max(vals, axis=0)
        if i == 0:
            same = np.r_[j, ids[mid == m - 2]]
            if len(same) != r:
                raise UnreliableModel
        tie = mid == 1
        if np.sum(tie) != m - 1 or np.any(np.abs(vals[0, tie] - vals[1, tie]) != 1):
            raise UnreliableModel
        labels.append(np.r_[j, ids[tie]])
        signs.append(np.r_[1.0, vals[0, tie] - vals[1, tie]])
        pending = ids[~tie]
    gen = np.random.default_rng(577)
    result = align(s, np.array(labels), np.array(signs), gen)
    if result is None:
        raise UnreliableModel
    axes, sign = result
    apply(s, axes, sign, gen)
    return True
