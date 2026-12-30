"""Fit a quadratic trend under a possible square-root cusp from sampled line values."""

import numpy as np


def axis(s, x, d, scale, samples=16):
    # y(t) = q(t) + sqrt(|p(t)|). On a single side of p=0,
    # y^2 - 2 q y has degree at most four in t.
    if s.remaining < samples:
        return
    z = np.cos((np.arange(samples) + 0.5) * np.pi / samples)
    offsets = z * scale
    values = s.batch(x + offsets[:, None] * d)
    if not np.isfinite(values).all():
        return
    center = np.mean(values)
    span = np.ptp(values)
    if span < max(abs(center) * 1.0e-12, 1.0e-25):
        return
    y = (values - center) / span
    mat = np.polynomial.chebyshev.chebvander(z, 4)
    data = np.hstack([2 * y[:, None] * mat[:, :3], mat])
    sol, _, rank, _ = np.linalg.lstsq(data, y * y, rcond=1.0e-12)
    err = max(abs(data @ sol - y * y))
    if rank < 8 or err > 1.0e-9:
        return
    a, b, c = sol[:3]
    return np.array(
        [(a - c) * span + center, b * span / scale, 2 * c * span / scale**2]
    )


def estimate(s, *, samples=16):
    """Fit a positive quadratic trend and verify its vertex on the objective."""
    n = s.n
    # Recover cross terms by polarizing the quadratic parts of line fits.
    if n < 2 or s.remaining < 8 * n * (n + 1) + 34:
        return False
    patterns = np.vstack(
        [s.eye, np.array([s.eye[i] + s.eye[j] for i in range(n) for j in range(i)])]
    )
    for k in range(3):
        x = (
            np.full(n, 0.5)
            if k == 0
            else 0.5 + 0.09 * np.sin(1.71 * np.arange(n) + 2.5 * k)
        )
        terms = []
        for j, d in enumerate(patterns):
            if s.remaining < 16 * (len(patterns) - j) + 34:
                return False
            h = 0.46 if not k else 0.385
            q = axis(s, x, d, h, samples)
            if q is None or q[2] <= 0:
                q = axis(s, x, d, 0.47 * h, samples)
            if q is None or q[2] <= 0:
                q = axis(s, x, d, 0.19 * h, samples)
            if q is None or q[2] <= 0:
                break
            terms.append(q)
        if len(terms) != len(patterns):
            continue
        a, b, c = np.array(terms).T
        if np.ptp(a) > 0.0001 * max(abs(c)):
            continue
        grad = np.linalg.lstsq(patterns, b, rcond=1.0e-10)[0]
        if max(abs(patterns @ grad - b)) > 0.001 * max(abs(c)):
            continue
        mat = np.diag(c[:n])
        count = n
        for i in range(n):
            for j in range(i):
                mat[i, j] = mat[j, i] = (c[count] - c[i] - c[j]) / 2
                count += 1
        if np.min(np.linalg.eigvalsh(mat)) < 1.0e-6 * max(abs(c)):
            continue
        center = x - 0.5 * np.linalg.solve(mat, grad)
        if np.any((center < 0.0) | (center > 1.0)):
            continue
        old = s.best
        value = s.test(center)
        floor = np.median(a) + 0.5 * grad @ (center - x)
        if value - floor < 0 or value - floor > 0.05 * max(abs(c)):
            continue
        if value <= old + 0.04 * max(abs(c)):
            shrink(s, center, floor)
            return True
    return False


def shrink(s, q, floor):
    """Refine the model estimate by balancing the two sides of a cusp."""
    delta = min(1.0e-4, 0.4 * np.min(np.minimum(q, 1 - q)))
    if delta < 1.0e-10:
        return
    a = s.batch(q + delta * s.eye)
    b = s.batch(q - delta * s.eye)
    j = np.argmax(abs(a + b - 2 * floor))
    direction = s.eye[j]
    for k in range(14):
        if s.remaining < 3:
            return
        a, b = s.batch([q - delta * direction, q + delta * direction])
        l, r = (a - floor) ** 2, (b - floor) ** 2
        if l + r <= 0 or not np.isfinite(l + r):
            return
        shift = delta * np.clip((l - r) / (l + r), -0.98, 0.98)
        q = np.clip(q + shift * direction, 0.0, 1.0)
        s.test(q)
        if delta < 2.0e-16:
            return
        delta *= 0.7 if abs(shift) > 0.75 * delta else 0.10


def refine(s):
    # Project a short lattice along the local tangent to the sharp surface.
    x = s.x.copy()
    h = 2.0e-8
    y = s.best
    if s.remaining < 5 * s.n + 18:
        return
    v = s.batch(x + h * s.eye) - y
    j = np.argmax(abs(v))
    if v[j] <= 1.0e-15:
        return
    if not np.isfinite(v).all():
        return
    a = s.batch(x + h * (s.eye + s.eye[j])) - y
    b = s.batch(x + h * (s.eye - s.eye[j])) - y
    g = (a * a - b * b) / (2 * v[j] * v[j])
    g[j] = 1.0
    group = []
    for t in (1.0, 4.0, 16.0, 1000.0):
        for k in np.argsort(-abs(g)):
            if j == k:
                continue
            for z in (-2, -1, 1, 2):
                p = x.copy()
                p[k] += z * t * np.spacing(x[k])
                p[j] -= g[k] * (p[k] - x[k])
                group.extend(
                    p + np.arange(-2, 3)[:, None] * np.spacing(x[j]) * s.eye[j]
                )
    if group:
        s.batch(group[: min(len(group), s.remaining, 280)])
