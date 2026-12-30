"""Learn a rotated quartic with small blocks of interacting fourth powers."""

import numpy as np

from .._search import UnreliableModel


def split(s, cols, g, vals, gen, gap=0.00125):
    """Disambiguate close eigenvalues with one independent contraction.

    The columns are orthonormal in the metric of the first two
    contractions, so the extra fit only needs an orthogonal rotation.
    """
    clusters = np.split(np.arange(len(vals)), 1 + np.flatnonzero(np.diff(vals) > gap))
    for ids in clusters:
        m = len(ids)
        cost = 3 * (1 + 2 * m + m * (m - 1) // 2)
        if m < 2 or cost > min(0.25 * s.remaining, 3 * s.n):
            continue
        U = cols[:, ids]
        scale = np.linalg.norm(U, axis=0)
        V = np.zeros((m, s.n))
        V[:, g] = 0.105 * (U / scale).T
        i, j = np.triu_indices(m, 1)
        pattern = np.vstack([np.zeros(s.n), V, -V, V[i] + V[j]])
        x = gen.uniform(-0.275, 0.275, s.n)
        base, plus, minus = s.batch(
            (0.5 + np.array([np.zeros(s.n), x, -x])[:, None, :] + pattern).reshape(
                -1, s.n
            )
        ).reshape(3, -1)
        t = plus + minus - 2 * base
        w = t[1 : m + 1] - t[0]
        M = np.diag(w + t[m + 1 : 2 * m + 1] - t[0])
        M[i, j] = M[j, i] = t[2 * m + 1 :] - t[0] - w[i] - w[j]
        cols[:, ids] = U @ np.linalg.eigh(M * np.outer(scale, scale))[1]


def blocks(s, samples=None):
    def sample(x):
        values = s.batch(x)
        if samples is not None:
            samples.append((x - 0.5, values))
        return values

    n = s.n
    gen = np.random.default_rng(98417)
    delta = gen.uniform(-0.31, 0.31, (2, n))
    h = 0.17
    # Two centered second differences isolate quadratic forms whose
    # curvature contains only terms of degree four. Reuse the center.
    offsets = np.vstack([np.zeros(n), delta, -delta])
    v = np.vstack([np.zeros(n), -h * s.eye, h * s.eye])
    starts = sample((0.5 + offsets[:, None, :] + v[None, :, :]).reshape(-1, n)).reshape(
        5, -1
    )

    def contraction(cost):
        return cost[1:3] + cost[3:5] - 2 * cost[0]

    ref = contraction(starts)
    first, last = ref[:, 1 : n + 1], ref[:, n + 1 :]
    diag = first + last - 2 * ref[:, [0]]
    scale = abs(diag).max()
    noise = 512 * np.finfo(float).eps * np.max(abs(starts))
    if not scale > noise:
        raise UnreliableModel
    idx = np.arange(n)
    groups = []
    # Detect a clique using one pivot. Incomplete cliques are caught by
    # off-axis probes that were not used in learning the basis.
    parts = np.zeros((2, n, n))
    parts[:, idx, idx] = diag
    mask = np.ones(n, dtype=bool)
    while np.any(mask):
        j = np.flatnonzero(mask)[0]
        mask[j] = False
        other = np.flatnonzero(mask)
        if not len(other):
            groups.append(np.array([j]))
            break
        p = 0.5 + h * (s.eye[j] + s.eye[other])
        result = sample(
            (p[None, :, :] + offsets[[0, 1, 3], None, :]).reshape(-1, n)
        ).reshape(3, -1)
        entry = (
            result[1]
            + result[2]
            - 2 * result[0]
            - last[0, j]
            - last[0, other]
            + ref[0, 0]
        )
        member = abs(entry) > max(noise, 1.0e-10 * scale)
        group = other[member]
        if len(group):
            alt = sample(
                (p[member][None, :, :] + offsets[[2, 4], None, :]).reshape(-1, n)
            ).reshape(2, -1)
            m = (
                alt[0]
                + alt[1]
                - 2 * result[0, member]
                - last[1, j]
                - last[1, group]
                + ref[1, 0]
            )
            parts[:, j, group] = parts[:, group, j] = np.stack((entry[member], m))
            mask[group] = False
        groups.append(np.r_[j, group])
    ix = [np.triu_indices(len(g) - 1, 1) for g in groups]
    a, b = [np.concatenate([g[1:][v[k]] for g, v in zip(groups, ix)]) for k in (0, 1)]
    p = 0.5 + h * (s.eye[a] + s.eye[b])
    if len(p):
        cost = sample((p[None, :, :] + offsets[:, None, :]).reshape(-1, n)).reshape(
            5, -1
        )
        parts[:, a, b] = parts[:, b, a] = (
            contraction(cost) - last[:, a] - last[:, b] + ref[:, [0]]
        )
    basis = np.zeros((n, n))
    for g in groups:
        left, right = parts[:, g[:, None], g]
        w, K = np.linalg.eigh(left + right)
        if w.min() < -1.0e-7 * scale:
            raise UnreliableModel
        mask = w > 1.0e-9 * scale
        white = K[:, mask] / np.sqrt(w[mask])
        vals, rotation = np.linalg.eigh(white.T @ left @ white)
        columns = white @ rotation
        if len(vals) >= 3:
            split(s, columns, g, vals, gen)
        K[:, mask] = columns / np.linalg.norm(columns, axis=0)
        basis[np.ix_(g, g)] = K
    return basis, starts[0, 0]


def pooled(s):
    """Reconstruct the lower-order terms of a small rotated quartic.

    The directional contractions already used for the fourth-order frame
    and the original parents constrain the same physical polynomial.
    """
    from ._polynomial import offer

    n = s.n
    samples = [(s.population.points - 0.5, s.population.costs)]
    frame, origin = blocks(s, samples)
    if np.linalg.cond(frame) > 40:
        raise UnreliableModel
    gen = np.random.default_rng(34669)
    h = 0.33
    extra = gen.uniform(-0.44, 0.44, (12, n))
    samples.append((extra, s.batch(0.5 + extra)))
    Z = np.linalg.solve(frame, np.vstack([x for x, y in samples]).T).T / h
    values = np.concatenate([y for x, y in samples]) - origin
    i, j = np.triu_indices(n)
    basis = np.column_stack(
        (
            Z,
            Z**4,
            Z[:, i] * Z[:, j],
            (Z[:, :, None] ** 2 * Z[:, None, :]).reshape(len(Z), -1),
        )
    )
    if not np.isfinite(values).all() or len(values) < basis.shape[1]:
        raise UnreliableModel
    coef, _, rank, _ = np.linalg.lstsq(basis, values, rcond=1.0e-10)
    if rank != len(coef) or np.max(abs(basis @ coef - values)) > 1.0e-8 * np.ptp(
        values
    ):
        raise UnreliableModel
    Q = np.zeros((n, n))
    Q[i, j] = 0.5 * coef[2 * n : 2 * n + len(i)]
    Q += Q.T.copy()
    coeff = coef[:n], Q, coef[-n * n :].reshape(n, n), coef[n : 2 * n]
    probes = gen.uniform(-0.36, 0.36, (3, n))
    costs = s.batch(0.5 + probes)
    return offer(s, frame, origin, h, coeff, np.ptp(values), zip(probes, costs))


def sparse(s, z0, U, gen, count=5):
    n = s.n
    center = np.full(n, 0.5)

    def test(z):
        points = 0.5 + z @ U
        if abs(points - 0.5).max() > 0.5:
            raise UnreliableModel
        return s.batch(points) - z0

    A, B, D, E = (s.batch(center + t * U) - z0 for t in [1, -1, 2, -2])
    even = (A + B) / 2
    odd = (A - B) / 2
    fourth = ((D + E) / 2 - 4 * even) / 12.0
    cubic = ((D - E) / 2 - 2 * odd) / 6.0
    diag = even - fourth
    linear = odd - cubic
    X = gen.uniform(-1.0, 1.0, (count, n))
    X *= np.minimum(1, 0.29 / np.max(abs(X @ U), axis=1))[:, None]

    def value(z):
        return test(z) - np.sum(
            z * (linear + z * (diag + z * (cubic + z * fourth))), axis=-1
        )

    p = np.stack([value(w + s.eye) for w in X])
    m = np.stack([value(w - s.eye) for w in X])
    Y = (p + m) * 0.5 - value(X)[:, None]
    Z = (p - m) * 0.5 - 2 * X * Y
    # Cross cubic residuals are a set of n linear measurements.
    C = np.zeros((n, n))
    scales = np.sum(X * X, axis=0)
    eps = 3.0e-7 * max(abs(Y).max(), abs(fourth).max(), 1.0e-24)
    unresolved = []
    for i, r in enumerate(Y.T):
        if abs(r).max() <= eps:
            continue
        coef = X.T @ r / scales
        err = abs(X * coef - r[:, None]).max(axis=0)
        err[i] = np.inf
        j = err.argmin()
        if err[j] < eps:
            C[i, j] = coef[j]
        else:
            unresolved.append(i)
    if unresolved:
        for i in unresolved:
            ids = np.delete(np.arange(n), i)
            C[i, ids] = 0.5 * (
                value(s.eye[ids] + s.eye[i]) + value(s.eye[ids] - s.eye[i])
            )
    Z -= X**2 @ C
    Z *= 0.5
    # Try the support identified by the cubic terms for a shared quadratic.
    bad = []
    Q = np.zeros((n, n))
    graph = (C != 0) | (C.T != 0)
    for i, r in enumerate(Z.T):
        ids = np.flatnonzero(graph[i])
        if len(ids) >= count:
            bad.append(i)
            continue
        a = X[:, ids]
        weight = np.linalg.lstsq(a, r, rcond=None)[0]
        Q[i, ids] = weight
        if np.max(abs(a @ weight - r)) > eps:
            bad.append(i)
    # Directly observe unresolved pairs and all their adjacent edges.
    if bad:
        graph[np.ix_(bad, bad)] = True
        np.fill_diagonal(graph, False)
    i, j = np.nonzero(np.triu(graph, 1))
    if len(i):
        Q[i, j] = Q[j, i] = 0.5 * (value(s.eye[i] + s.eye[j]) - C[i, j] - C[j, i])
    if np.max(abs(X @ Q - Z)) > 2.0e-6 * max(abs(Z).max(), 1.0e-25):
        raise UnreliableModel
    np.fill_diagonal(Q, diag)
    np.fill_diagonal(C, cubic)
    return linear, Q, C, fourth


def estimate(s):
    from ._polynomial import offer

    frame, origin = blocks(s)
    if np.linalg.cond(frame) > 1.0e3:
        return
    h = 0.19
    gen = np.random.default_rng(2792)
    coeff = s.attempt(s.remaining, sparse, origin, h * frame.T, gen, 3)
    if coeff is None and s.remaining > 16 * s.n:
        coeff = sparse(s, origin, h * frame.T, gen)
    if coeff is None:
        return
    probes = gen.uniform(-0.41, 0.41, (3, s.n))
    costs = s.batch(0.5 + probes)
    scale = max(abs(costs - origin))
    if not np.isfinite(costs).all() or scale <= 0:
        return
    return offer(s, frame, origin, h, coeff, scale, zip(probes, costs))


def screened(s, cache):
    if tuple(range(s.n)) not in cache:
        return False
    delta = {}
    offset = cache[(0,)] - cache[()]
    for ids, y in cache.items():
        if not ids or ids[0] == 0:
            continue
        other = (0,) + ids
        if other in cache:
            delta[ids] = cache[other] - y - offset
    size = max(abs(y) for y in cache.values())
    if not size > 0 or not np.isfinite(size):
        return False
    residual = []
    for ids, r in delta.items():
        h = len(ids) // 2
        a, b = ids[:h], ids[h:]
        if h and a in delta and b in delta:
            residual.append(abs(r - delta[a] - delta[b]) / size)
    if len(residual) < 5:
        return False
    zero = sum(z < 1.0e-12 for z in residual)
    return (
        zero >= max(2, 0.08 * len(residual))
        and len(residual) - zero >= 2
        and max(residual) > 1.0e-7
    )


def try_blocks(s):
    args = s.promising
    s.promising = None
    n = s.n
    budget = min(int(s.remaining * 0.76), round(n * n + 46 * n))
    if budget < 28 * n or n > 300:
        return

    def validate(s, x, y, l, r):
        t = np.arange(1, 5) / 5.0
        v = np.r_[l, s.batch(x + t[:, None] * (y - x)), r]
        if not np.isfinite(v).all():
            return False
        diff = np.diff(v, n=4)
        if abs(diff[1] - diff[0]) > 1.0e-10 * np.ptp(v) or diff[0] < 1.0e-6 * np.ptp(v):
            return False
        return estimate(s)

    start = s.ne
    with s.stage("compressed"), s.numerics():
        s.sparse_fit = bool(s.attempt(budget, validate, *args))
    s.sparse_calls = s.ne - start
    s.population.admit(s)
