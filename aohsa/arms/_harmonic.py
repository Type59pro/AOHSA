"""Estimate harmonic directions from differences of symmetric stencils."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig

from .._search import UnreliableModel


@dataclass
class Fields:
    g: np.ndarray
    Q: np.ndarray
    W: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def val(self, U):
        phase = U @ self.W
        return (
            U @ self.g
            + 0.5 * np.sum((U @ self.Q) * U, axis=-1)
            + (np.cos(phase) - 1) @ self.a
            + np.sin(phase) @ self.b
        )

    def center(self):
        return -np.linalg.solve(self.Q, self.g)

    def snap(self, x):
        phase = np.arctan2(-self.b, -self.a)
        phase += 2 * np.pi * np.rint((x @ self.W - phase) / (2 * np.pi))
        return np.linalg.solve(self.W.T, phase)


def fit(s, h, seed, width, *, compact=False):
    n = s.n
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-width, width, (3, n))
    V = np.concatenate([h * s.eye, -h * s.eye])
    i, j = np.triu_indices(2 * n, 0)
    keep = (j - i) != n
    i = i[keep]
    j = j[keep]
    pattern = np.vstack([np.zeros(n), V, V[i] + V[j]])
    pts = centers[:, None, :] + pattern[None, :, :]
    y = s.batch(0.5 + pts.reshape(-1, n)).reshape(3, -1)
    scale = np.ptp(y)
    if not np.isfinite(y).all() or not scale > 0:
        raise UnreliableModel
    values = (y - y[0, 0]) / scale
    M = np.zeros((3, 2 * n, 2 * n))
    M[:, i, j] = M[:, j, i] = values[:, 1 + 2 * n :]
    g = values[:, 1 : 1 + 2 * n]
    diag = np.arange(n)
    M[:, diag, diag + n] = M[:, diag + n, diag] = values[:, [0]]
    M += values[:, 0, None, None] - g[:, :, None] - g[:, None, :]
    A = M[1] - M[0]
    B = M[2] - M[0]
    # A and B have factorizations Z D Z^T, with the same complex Z.
    w, E = eig(A, B)
    sel = w.imag > 1.0e-9
    if sel.sum() != n:
        return
    Z = A @ E[:, sel]
    if not np.all(np.isfinite(Z)):
        return
    # Scale each eigenvector pair using |1+z|=1. Dividing individual
    # entries would amplify noise for nearly orthogonal coordinates.
    C = 0.5 * (Z[:n] + Z[n:])
    S = (Z[:n] - Z[n:]) / (2j)
    scale0 = (
        -0.5 * np.sum(C.conj() * (C * C + S * S), axis=0) / np.sum(abs(C) ** 2, axis=0)
    )
    W = np.arctan2((S / scale0).real, 1 + (C / scale0).real) / h
    if not np.isfinite(W).all():
        return
    if compact:
        # Compute amplitudes from differences alone, removing all unknown
        # quadratic terms before applying the small least squares problem.
        Z = np.exp(1j * (V @ W)) - 1.0
        phase = np.exp(1j * (centers @ W))
        contrast = phase[1:] - phase[:1]
        row, col = np.triu_indices(2 * n)
        P = Z[row] * Z[col]
        G = (contrast[:, None, :] * P[None, :, :]).reshape(-1, n)
        rhs = (M[1:, row, col] - M[0, row, col]).ravel()
        c, _, rank, _ = np.linalg.lstsq(
            np.column_stack([G.real, G.imag]), rhs, rcond=1.0e-9
        )
        if rank != 2 * n:
            return
        weights = c[:n] - 1j * c[n:]
        T = phase * weights
        m = M - np.stack([((Z * a) @ Z.T).real for a in T])
        H = (m[:, :n, :n] + m[:, n:, n:] - m[:, :n, n:] - m[:, n:, :n]).mean(axis=0) / (
            4 * h * h
        )
        H = (H + H.T) / 2
        grad = g - (T @ Z.T).real
        lin = ((grad[:, :n] - grad[:, n:]) / (2 * h) - centers @ H).mean(axis=0)
        np.linalg.cholesky(H)
        field = Fields(scale * lin, scale * H, W, scale * c[:n], scale * c[n:])
        radius = min(0.46, 1.5 * width)
        U = rng.uniform(-radius, radius, (5, n))
        pred = field.val(U) - field.val(centers[0])
        true = s.batch(0.5 + U) - y[0, 0]
        res = np.median(abs(pred - true)) / scale

        if res < 2.0e-4 and np.max(abs(field.center())) < 1.0:
            return field
        return
    x = pts.reshape(-1, n)
    phi = x @ W
    l, r = np.triu_indices(n)
    basis = np.column_stack(
        (np.ones(len(x)), x, x[:, l] * x[:, r], np.cos(phi), np.sin(phi))
    )
    coeff, _, rank, _ = np.linalg.lstsq(basis, values.ravel(), rcond=1.0e-12)
    if rank != len(coeff):
        return
    res = np.max(abs(basis @ coeff - values.ravel()))
    if res > 5.0e-4:
        return
    if res > 1.0e-8:
        # Resolve poorly separated eigenvalues using the original samples.
        from scipy.linalg import lstsq

        for _ in range(2):
            shifted = np.cos(phi) * coeff[-n:] - np.sin(phi) * coeff[-2 * n : -n]
            J = np.column_stack(
                (basis, (x[:, :, None] * shifted[:, None, :]).reshape(len(x), -1))
            )
            step = lstsq(J, values.ravel() - basis @ coeff, lapack_driver="gelsy")[0]
            W = W + step[len(coeff) :].reshape(n, n)
            coeff += step[: len(coeff)]
            phi = x @ W
            basis[:, -2 * n :] = np.column_stack([np.cos(phi), np.sin(phi)])
            if np.max(abs(basis @ coeff - values.ravel())) < 1.0e-10:
                break
        if np.max(abs(basis @ coeff - values.ravel())) > 1.0e-8:
            return
    H = np.zeros((n, n))
    H[l, r] = coeff[1 + n : -2 * n]
    H += H.T.copy()
    np.linalg.cholesky(H)

    a = coeff[-2 * n : -n]
    b = coeff[-n:]
    field = Fields(coeff[1 : 1 + n] * scale, H * scale, W, a * scale, b * scale)
    radius = min(0.46, 1.5 * width)
    U = rng.uniform(-radius, radius, (4, n))
    pred = coeff[0] + a.sum() + field.val(U) / scale
    true = (s.batch(0.5 + U) - y[0, 0]) / scale
    residual = abs(pred - true)
    if np.median(residual) < 5.0e-6 and np.max(abs(field.center())) < 1.0:
        return field


def inquire(s, M):
    # Probe for a second active piece after removing a harmonic background.
    g, Q = M.g, M.Q
    u = M.center()
    v = M.snap(u)
    orig = s.test(np.full(s.n, 0.5))

    def residual(U):
        return s.batch(0.5 + U) - orig - M.val(U)

    values = s.batch(0.5 + np.stack([u, v]))
    scale = max(abs(values - orig).max(), np.linalg.norm(Q), np.max(abs(g)))
    n = s.n
    if max(abs(u - v)) < 1.0e-5:
        return 1
    rng = np.random.default_rng(8793)
    sign = np.sign(u)
    ordered = np.argsort(abs(u))
    directions = []
    for val in [0.26, 0.46]:
        for frac in np.linspace(0, 1, 12, endpoint=False):
            a = val * sign
            a[ordered[: int(n * frac)]] = 0
            directions.append(a)
    directions += list(rng.uniform(-0.46, 0.46, (32, n)))
    U = np.array(directions)
    r = residual(U)
    if min(r) > -1.0e-6 * scale:
        for k in range(6):
            radius = 0.16 + 0.035 * (k % 3)
            direction = rng.choice([-1.0, 1.0], (80, n))
            U = np.clip(u + radius * direction, -0.46, 0.46)
            r = residual(U)
            if min(r) < -1.0e-6 * scale:
                break
        else:
            return 2
    j = np.argmin(r)
    x = U[j]
    val = r[j]
    # Move away from the switch where one-sided data can be ambiguous.
    c = 0.003
    left = residual(x - c * s.eye) - val
    right = residual(x + c * s.eye) - val
    step = np.where(left < right, left, -right)
    size = max(abs(step))
    if size > 0:
        U = np.clip(
            x + np.array([0.05, 0.15, 0.28])[:, None] * step / size, -0.46, 0.46
        )
        cost = residual(U)
        if min(cost) < val:
            x = U[np.argmin(cost)]
            val = min(cost)
    for h in [0.026, 0.01, 0.002]:
        a = residual(x + h * s.eye) - val
        b = residual(x - h * s.eye) - val
        diag = (a + b) / h**2
        grad = (a - b) / (2 * h)
        slope = grad - diag * x
        mat = Q + np.diag(diag)
        if np.min(np.linalg.eigvalsh(mat)) <= 0:
            continue
        candidate = -np.linalg.solve(mat, g + slope)
        actual = M.snap(candidate)
        if np.max(abs(candidate - actual)) > 0.005 or np.max(abs(actual)) > 0.5:
            continue
        s.test(0.5 + actual)
        return 3
    return 4


"""Use the same scale only after confirming two independent sections."""


def screen(s, ids):
    n = len(ids)
    t = np.linspace(-0.46, 0.46, 4 * n + 9)
    v = np.random.default_rng(384).choice([-1.0, 1.0], n)
    x = np.full((len(t), s.n), 0.5)
    x[:, ids] += t[:, None] * v
    y = s.batch(x)
    if not np.isfinite(y).all():
        return False
    span = np.ptp(y)
    if span <= 1.0e-14 * max(abs(y)):
        return False
    z = np.diff(y, n=3) / span
    if np.max(abs(z)) < 1.0e-3:
        return False
    s.oscillatory = True
    # The third differences of an n-term trigonometric sum satisfy a
    # symmetric linear recurrence of order 2n.
    L = np.lib.stride_tricks.sliding_window_view(z, 2 * n + 1)
    L = L[:, : n + 1] + L[:, ::-1][:, : n + 1]
    sv = np.linalg.svd(L, compute_uv=False)
    return sv[-1] < 1.0e-8 * sv[0]


def detect(s, groups):
    for g in groups[:2]:
        if not screen(s, g):
            return
    if s.n >= 24:
        from ._scatter import blocks

        outcome = s.attempt(min(0.65 * s.remaining, 90 * s.n + 650), blocks, groups)
        if outcome is not None:
            return outcome
    anchor = np.full(s.n, 0.5)
    n = s.n
    M = Fields(
        np.zeros(n), np.zeros((n, n)), np.zeros((n, n)), np.zeros(n), np.zeros(n)
    )
    scales = [(0.02, 0.23), (0.005, 0.045)]
    for i, ix in enumerate(groups):
        sec = s.section(ix, anchor, s.remaining)
        sol = None
        for j, (h, r) in enumerate(scales):
            if i and j >= 1:
                break
            sol = sec.attempt(sec.remaining, fit, h, 2738, r)
            if sol is not None:
                if not i:
                    scales = [(h, r)]
                break
        if sol is None:
            h, r = scales[0]
            sol = sec.attempt(sec.remaining, fit, 0.93 * h, 3773, 0.78 * r)
        if sol is None:
            return
        M.g[ix] = sol.g
        M.Q[np.ix_(ix, ix)] = sol.Q
        M.W[np.ix_(ix, ix)] = sol.W
        M.a[ix] = sol.a
        M.b[ix] = sol.b
    return inquire(s, M)


def explore(s, tasks):
    groups = sorted([g.indices for g in tasks], key=len)
    sizes = np.array(list(map(len, groups)))
    if len(groups) < 2 or min(sizes) < 2 or max(sizes) > 22:
        return
    strength = np.array([g.contrast for g in tasks])
    if min(strength) < 0.002 * max(strength):
        return
    if getattr(s, "initial_bend", 0) > 5.0e-5 * np.linalg.norm(strength):
        return
    required = 6 * sum(sizes * sizes + sizes) + 10 * len(groups) + 100
    if required > 0.55 * s.remaining:
        return
    begin = s.ne
    with s.stage("periodic"), s.numerics():
        outcome = s.attempt(
            min(0.70 * s.remaining, 2 * required + 1000), detect, groups
        )
    s.period_calls = s.ne - begin
    s.period_fit = int(outcome or 0)
    if outcome:
        s.population.admit(s)
    return bool(outcome)
