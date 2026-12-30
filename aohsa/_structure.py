"""Learn interactions and local regularity from charged function probes."""

import numpy as np
from scipy.linalg import eig

from ._local import unit
from ._search import UnreliableModel


def partition(s, *, center=None, local=False):
    """Recursively bisect blocks whose mixed differences indicate interaction."""
    n = s.n
    rng = np.random.default_rng(1438) if local else s.rng
    x = rng.uniform(0.08, 0.92, n)
    # Recheck interactions across an opposite pair when a center is supplied.
    y = (
        rng.uniform(0.08, 0.92, n)
        if center is None
        else np.clip(2 * center - x, 0.0, 1.0)
    )
    if local:
        x, y = (0.5 + 0.11 * (a - 0.5) for a in (x, y))
    check = (
        center is None
        and s.population is not None
        and n >= 40
        and s.budget < 1500 * s.population.size
    )
    # Reuse singleton interaction measurements from the first partition pivot.
    ratios = []
    pairs = [] if center is None and s.population is not None and n >= 5 else None
    cache = {}

    def value(ids):
        key = tuple(sorted(ids))
        if key not in cache:
            point = x.copy()
            if ids:
                point[ids] = y[ids]
            cache[key] = s.test(point)
        return cache[key]

    base = value([])

    def linked(block, other, changed):
        if not other:
            return []
        single = value(other)
        both = value(block + other)
        if pairs is not None and len(block) == 1 and block[0] == 0:
            pairs.append((single, both))
        size = abs(single) + abs(both) + abs(changed) + abs(base)
        if check and len(other) == 1 and len(block) == 1 and block[0] == 0:
            ratios.append(
                abs((both - single) - (changed - base))
                / max(abs(single - base), size * 1.0e-14, 1e-60)
            )
        if abs((both - single) - (changed - base)) <= 1e-14 * size:
            return []
        if len(other) == 1:
            return other
        mid = len(other) // 2
        return linked(block, other[:mid], changed) + linked(block, other[mid:], changed)

    pending, groups = list(range(n)), []
    while pending:
        block = [pending.pop(0)]
        while pending:
            neighbors = linked(block, pending, value(block))
            if not neighbors:
                break
            taken = set(neighbors)
            pending = [i for i in pending if i not in taken]
            block.extend(neighbors)
        groups.append(np.array(sorted(block)))
    if len(groups) == 1 and len(ratios) >= n // 2:
        low, high = np.quantile(ratios, [0.05, 0.9])
        s.uneven_links = bool(high > 2000.0 * low)
        s.sparse_links = bool(high > 300.0 * low)
    if pairs and len(groups) == 1 and not local:
        # A distinct, repeated mixed difference across unrelated perturbations
        # suggests that an active piece changed between the two pivot samples.
        # Recheck near the midpoint to avoid incorrectly merging those blocks.
        u = np.asarray([v - w for w, v in pairs])
        if np.isfinite(u).all():
            a = np.sort(u)
            tol = 5.0e-13 * max(abs(v) for v in cache.values())
            if np.sum(np.diff(a) < tol) >= max(3, len(a) // 6):
                revised = s.attempt(min(15 * n, s.remaining), partition, local=True)
                if revised and len(revised) > 1:
                    return revised
    if pairs and len(groups) == 1 and not local:
        from .arms._section import dominant

        s.dominant = s.attempt(s.remaining, dominant, pairs)
        if not s.dominant and len(pairs) >= 8 and np.isfinite(pairs).all():
            # Genuine mixed curvature should recur beyond a single outlier.
            data = np.asarray(pairs)
            span = np.ptp(data)
            delta = data[:, 1] - data[:, 0]
            s.vibrant = bool(
                span > 0
                and np.ptp(delta) > 0.026 * span
                and np.quantile(abs(delta - np.median(delta)), 0.92) > 0.00003 * span
                and np.std(np.diff(data.ravel())) > 0.072 * span
            )
        # Estimate the sparsity of third mixed differences without buying
        # samples outside those taken by the recursive interaction test.
        if n >= 24 and not s.dominant:
            from .arms._compressed import screened

            if s.attempt(s.remaining, screened, cache):
                s.promising = (x, y, base, cache[tuple(range(n))])
    return groups


def _diagonalize(matrices, first, second):
    # Generalized eigenvectors give an initial basis even when the first
    # Hessian is indefinite. Take real pairs for conjugate eigenvectors.
    values, vectors = eig(first, second)
    w = vectors.real.T.copy()
    w[values.imag < 0] = vectors.imag.T[values.imag < 0]
    w = unit(w, axis=1)
    for _ in range(15):
        sections = w @ matrices @ w.T
        diagonal = np.diagonal(sections, axis1=1, axis2=2)
        gram = diagonal.T @ diagonal
        cross = np.einsum("aij,aj->ij", sections, diagonal)
        # Linearized least squares for each pair of off-diagonal entries.
        norms = gram.diagonal()
        denom = np.maximum(np.outer(norms, norms) - gram**2, 1e-12)
        change = (cross.T * gram - cross * norms[:, None]) / denom
        np.fill_diagonal(change, 0.0)
        peak = abs(change).max()
        if peak < 1e-10:
            break
        w = unit(w + change @ w / max(1.0, 4 * peak), axis=1)
    return w


def joint(matrices, *, tolerance=0.002):
    """Look for a well-conditioned common set of latent search directions."""
    matrices = np.asarray(matrices)
    norms = np.linalg.norm(matrices, axis=(1, 2), keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise UnreliableModel
    matrices = matrices / norms
    best, loss = None, np.inf
    for j in range(min(5, len(matrices))):
        try:
            w = _diagonalize(matrices, matrices[j], matrices[(j + 1) % len(matrices)])
        except (np.linalg.LinAlgError, UnreliableModel):
            continue
        if np.linalg.cond(w) > 30:
            continue
        residual = w @ matrices @ w.T
        ids = np.arange(len(w))
        residual[:, ids, ids] = 0.0
        error = np.linalg.norm(residual)
        if error < loss:
            best, loss = w, error
        if loss < 1e-5:
            break
    if best is None or loss > tolerance:
        raise UnreliableModel
    return best
