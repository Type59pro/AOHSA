"""Whole-space refinement on observed piecewise affine objectives."""

import numpy as np


def detect(s):
    """Confirm a single observed patch with at most four symmetric pairs."""
    direction = np.cos(2.31 * np.arange(s.n) + 0.1)
    parents = s.population
    readings = []
    for k in np.argsort(-parents.costs)[:6]:
        if s.remaining < 2:
            return False
        x = parents.points[k]
        if np.any((x < 0.001) | (x > 0.999)):
            continue
        v = parents.costs[k]
        step = 0.00005 * direction
        low, high = s.batch([x - step, x + step])
        if not np.isfinite([v, low, high]).all():
            return False
        slope = high - low
        curvature = (high - v) + (low - v)
        eps = max(abs(v), abs(low), abs(high), 1.0e-20) * np.finfo(float).eps
        if abs(slope) < 32 * eps:
            continue
        if abs(curvature) > max(16 * eps, 1.0e-9 * abs(slope)):
            if abs(curvature) > 0.01 * abs(slope):
                continue
            return False
        if readings and abs(slope - readings[0]) > max(
            64 * eps, 1.0e-6 * max(abs(slope), abs(readings[0]))
        ):
            return True
        readings.append(slope)
    return False


def fit(s, hunt):
    """Use two independent planes to check each proposed common apex."""
    from ._affine import surface

    d = s.n
    # Fit common intersections from diverse affine patches. Two extra
    # patches must independently validate a full-rank solution.
    fails = 0
    for radius in (0.14, 0.018, 0.002, 0.0002):
        if s.remaining < (2 * d + 1) * (d + 3) + 1:
            return
        center = np.clip(s.x, 0.001, 0.999)
        q = center.copy()
        planes = []
        b = []
        rank = 0
        prior = 0
        offset = s.best
        h = radius * 0.0016
        validated = 0
        vt = s.eye
        level = 0.0
        for i in range(8 * d):
            direction = s.rng.uniform(-1.0, 1.0, d)
            if rank and rank < d:
                projected = vt[rank:].T @ (vt[rank:] @ direction)
                projected /= max(np.max(abs(projected)), 1.0e-15)
                margin = np.where(projected > 0, 1.0 - q, q)
                length = np.min(margin / np.maximum(abs(projected), 1.0e-18))
                length = min(0.88 * length, radius * (1.2 if i < d else 4.0))
                h = max(1.0e-7, radius * (0.0002 if i < d else 0.000025))
                direction = (
                    projected * (length / radius)
                    + (0.014 if i < d else 0.002) * direction
                )
            x = np.clip(q + radius * direction, 2 * h, 1.0 - 2 * h)
            area = surface(s, x, h)
            if area is None:
                continue
            v, g = area
            intercept = g @ (x - center) - (v - offset)
            if rank == d:
                if abs(g @ (q - center) - intercept - level) > max(
                    1.0e-9, 1.0e-7 * max(abs(v - offset), np.linalg.norm(g) * radius)
                ):
                    return
                validated += 1
                if validated < 2:
                    continue
                s.test(q)
                hunt.verified_apex = True
                break
            planes.append(g)
            b.append(intercept)
            if len(planes) < 2:
                continue
            a = np.asarray(planes)
            b0 = np.asarray(b)
            a -= a.mean(axis=0)
            b0 -= b0.mean()
            u, sv, vt = np.linalg.svd(a, full_matrices=len(a) < d)
            rank = int((sv > 1.0e-7 * max(sv[0], np.linalg.norm(g))).sum())
            if not rank:
                continue
            q = np.clip(
                center + vt[:rank].T @ ((u[:, :rank].T @ b0) / sv[:rank]), 0.0, 1.0
            )
            if rank == d:
                level = np.mean(np.asarray(planes) @ (q - center) - b)
            elif rank > prior:
                s.test(q)
            prior = rank
        if rank < d or validated < 2:
            return
        if s.best >= offset:
            fails += 1
        if fails >= 2:
            return


def observe(hunt, matrices, gradients, values, step):
    """Reuse the existing Hessian probes to recognize distinct affine pieces."""
    hunt.observed = True
    sig = np.max(np.abs(gradients), axis=1)
    curv = np.max(np.abs(matrices), axis=(1, 2)) * step**2
    tol = 64 * np.finfo(float).eps * np.maximum(np.abs(values), 1.0e-20)
    ok = (curv <= tol + 1.0e-10 * sig * step) & (sig * step > tol * 32.0)
    if np.any(ok):
        hunt.partials = True
    g = gradients[ok]
    if len(g) > 1 and np.max(np.ptp(g, axis=0)) > 1.0e-5 * np.max(sig):
        hunt.patches = True


def refine(hunt):
    """Use the available probe evidence to choose a whole-space fit."""
    s = hunt.s
    if s.ne < 0.01 * s.budget:
        return
    active = getattr(hunt, "patches", False) or s.joint_search
    large = s.n >= 24
    if large and min(0.52 * s.budget, 0.82 * s.remaining) < (s.n + 1) * (s.n + 3):
        return
    spent = s.ne
    if not active:
        if large and not getattr(hunt, "observed", False):
            # Wait for the line samples already scheduled by the forage arm.
            s.pending_slice = True
            return
        if getattr(hunt, "partials", False):
            with s.stage("newcheck"), s.numerics():
                active = s.attempt(8, detect)
    if not active:
        return
    if large:
        cap = min(int(0.52 * s.budget), int(0.82 * s.remaining))
        with s.stage("newfit"), s.numerics():
            s.attempt(cap, incremental)
        s.population.admit(s)
        return
    cap = min(int(0.08 * s.budget), int(0.15 * s.remaining)) - (s.ne - spent)
    if (2 * s.n + 1) * (s.n + 3) + 1 > cap:
        return
    with s.stage("newfit"), s.numerics():
        begin = s.ne
        share = min(0.85, max(0.45, 2.0 * (2 * s.n + 1) * (s.n + 3) / cap))
        hunt.verified_apex = False
        s.attempt(int(cap * share), fit, hunt)
        if not hunt.verified_apex:
            s.attempt(cap - (s.ne - begin), cut)
    s.population.admit(s)


def cut(s):
    """Minimize the maximum of local supporting planes and verify each proposal."""
    import warnings

    from scipy.optimize import OptimizeWarning, linprog

    d = s.n
    scale = None
    initial = s.best
    origin = s.x.copy()
    lower = -origin
    upper = 1.0 - origin
    q = s.x.copy()
    lines = []
    rhs = []
    obj = np.r_[np.zeros(d), 1.0]
    eps = 1.0e-5
    stalled = 0
    for i in range(12 * d):
        if s.remaining < d + 4:
            break
        # Probe an interior point on a single piece. A random linearity
        # check rejects steps that cross between pieces.
        x = np.clip(q + eps * 100 * s.rng.normal(size=d), eps * 2, 1 - eps * 2)
        v = s.test(x)
        diff = s.batch(x + eps * s.eye) - v
        m = s.rng.uniform(-1.0, 1.0, d)
        m /= np.linalg.norm(m)
        pred = m @ diff
        small, big = s.batch([x - eps * m, x + eps * m])
        noise = max(abs(v) * 2.0e-13, np.max(abs(diff)) * 1.0e-8, 1.0e-18)
        if max(abs(small - v + pred), abs(big - v - pred)) > noise:
            eps = max(eps * 0.5, 1.0e-8)
            continue
        g = diff / ((x + eps) - x)
        if not np.isfinite(g).all() or not np.any(g):
            break
        if scale is None:
            scale = np.max(abs(g)) * 0.01
        if not np.isfinite(scale) or scale <= 0:
            break
        g /= scale
        intercept = g @ (x - origin) - (v - initial) / scale
        if g @ (s.x - origin) - intercept > (s.best - initial) / scale + 1.0e-7:
            break
        lines.append(np.r_[g, -1.0])
        rhs.append(intercept)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected.*threads.*",
                category=OptimizeWarning,
            )
            res = linprog(
                obj,
                A_ub=np.asarray(lines),
                b_ub=np.asarray(rhs),
                bounds=[*zip(lower, upper), (None, None)],
                method="highs-ds",
                options={
                    "threads": 1,
                    "primal_feasibility_tolerance": 1.0e-10,
                    "dual_feasibility_tolerance": 1.0e-10,
                },
            )
        if not res.success:
            break
        q = np.clip(origin + res.x[:-1], 0.0, 1.0)
        old = s.best
        val = s.test(q)
        if val < old:
            stalled = 0
        else:
            stalled += 1
        gap = (val - initial) / scale - res.fun
        if gap < 2.0e-10 or stalled > 6 * d:
            break
        eps = max(2.0e-8, min(1.0e-5, gap * 0.00005))


def incremental(s):
    """Fit centered local planes and sample the least observed directions.

    Each sample needs one forward difference per coordinate and a symmetric
    check in an independent direction. Reuse the accepted gradients on
    successively shorter rays. Only the measured objective updates the best.
    """
    n = s.n
    origin = np.full(n, 0.5)
    offset = s.best
    planes = []
    rhs = []
    anchors = []
    q = origin.copy()
    vt = s.eye
    rank = 0
    stalls = 0
    for i in range(5 * n):
        if s.remaining < n + 5:
            return
        h = 2.0e-6 if i > n // 2 else 8.0e-6
        if rank and rank < n:
            # Compare a few cheap probes before paying for all d differences.
            # A point on a previously fitted plane has a small model residual.
            basis = vt[rank:]
            m = 4 if stalls < 2 else 10
            d = s.rng.uniform(-1.0, 1.0, (m, n))
            p = (d @ basis.T) @ basis
            p[0] = -basis.T @ (basis @ planes[-1])
            p /= np.maximum(np.max(abs(p), axis=1, keepdims=True), 1.0e-15)
            length = np.min(
                np.where(p > 0, 1.0 - q, q) / np.maximum(abs(p), 1.0e-18), axis=1
            )
            margin = 0.00055 if rank < 0.75 * n else 0.00006
            trial = q + np.clip(0.84 * length, 0.012, 0.42)[:, None] * p + margin * d
            trial = np.clip(trial, 2 * h, 1.0 - 2 * h)
            values = s.batch(trial)
            gap = (
                values
                - offset
                - np.max(
                    (trial - origin) @ np.asarray(planes).T - np.array(rhs), axis=1
                )
            )
            k = gap.argmax()
            x = trial[k]
            v = values[k]
        else:
            x = np.clip(q + 0.12 * s.rng.uniform(-1.0, 1.0, n), 2 * h, 1.0 - 2 * h)
            v = s.test(x)
        if not np.isfinite(v):
            return
        diff = s.batch(x + h * s.eye) - v
        t = s.rng.uniform(-1.0, 1.0, n)
        t /= np.linalg.norm(t)
        m, p = s.batch([x - h * t, x + h * t])
        err = max(abs(p - v - t @ diff), abs(m - v + t @ diff))
        if not np.isfinite(err) or err > max(
            3.0e-13 * abs(v), 1.0e-8 * max(abs(diff)), 1.0e-17
        ):
            continue
        g = diff / ((x + h) - x)
        planes.append(g)
        anchors.append(x)
        rhs.append(g @ (x - origin) - (v - offset))
        if len(planes) < 2:
            continue
        a = np.asarray(planes)
        b = np.asarray(rhs)
        a -= a.mean(axis=0)
        b -= b.mean()
        u, sv, vt = np.linalg.svd(a, full_matrices=len(a) < n)
        previous = rank
        rank = int((sv > 2.0e-7 * max(sv[0], np.linalg.norm(g))).sum())
        stalls = 0 if rank > previous else stalls + 1
        if not rank:
            continue
        q = origin + vt[:rank].T @ ((u[:, :rank].T @ b) / sv[:rank])
        # Restore feasibility without changing the measured projections.
        if rank < n:
            for _ in range(10):
                shift = np.clip(q, 0.07, 0.93) - q
                if max(abs(shift)) < 0.0002:
                    break
                q += vt[rank:].T @ (vt[rank:] @ shift)
        q = np.clip(q, 0.0, 1.0)
        if (rank == n or len(planes) > n + 8) and max(
            abs(a @ (q - origin) - b)
        ) > 1.0e-4 * max(np.max(abs(b)), 1.0e-15):
            # A common intersection is inconsistent. Retain the supporting
            # planes, adding one tangent at each successive minimizer.
            return supporting(s, origin, planes, rhs, offset, anchors)
        if i % 4 == 0 or rank == n:
            s.test(q)
        if rank == n:
            # Contract each ray about the estimated intersection. The same
            # gradients then supply a new centered right-hand side.
            center = q.copy()
            for factor in (0.01, 0.0001, 1.0e-6, 1.0e-8):
                if s.remaining <= len(anchors):
                    break
                delta = factor * (np.asarray(anchors) - center)
                values = s.batch(center + delta)
                residual = np.einsum("ij,ij->i", planes, delta) - (values - values[0])
                correction = vt.T @ (
                    (u[:, :n].T @ (residual - residual.mean())) / sv[:n]
                )
                proposal = np.clip(center + correction, 0.0, 1.0)
                old = s.best
                if s.test(proposal) <= old:
                    center = proposal
            return


def from_slice(s):
    """Fit only after linear stretches on an existing convex line scan."""
    if min(0.52 * s.budget, 0.97 * s.remaining) < (s.n + 1) * (s.n + 3):
        return
    with s.stage("newfit"), s.numerics():
        s.attempt(min(0.52 * s.budget, 0.97 * s.remaining), incremental)
    s.population.admit(s)


def supporting(s, origin, planes, rhs, offset, anchors):
    """Add validated supporting planes when there is no common apex."""
    import warnings

    from scipy.optimize import OptimizeWarning, linprog

    d = s.n
    scale = max(abs(np.asarray(planes)).max() * 0.02, 1.0e-16)
    eps = 2.0e-6
    while s.remaining > d + 5 and len(planes) < 12 * d:
        mat = np.array(planes) / scale
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected.*threads.*",
                category=OptimizeWarning,
            )
            res = linprog(
                np.r_[np.zeros(d), 1.0],
                A_ub=np.column_stack([mat, -np.ones(len(mat))]),
                b_ub=np.array(rhs) / scale,
                bounds=[(-0.5, 0.5)] * d + [(None, None)],
                method="highs-ds",
                options={
                    "threads": 1,
                    "primal_feasibility_tolerance": 1.0e-10,
                    "dual_feasibility_tolerance": 1.0e-10,
                },
            )
        if not res.success:
            return
        x = np.clip(origin + res.x[:-1], 0.0, 1.0)
        val = s.test(x)
        gap = (val - offset) - scale * res.fun
        if gap < 1.0e-6 * scale:
            return contract(s, x, planes, anchors, res)

        eps = max(1.0e-8, min(eps, gap / scale * 1.0e-4))
        for _ in range(3):
            if s.remaining < d + 3:
                return
            p = np.clip(x + s.rng.uniform(-4 * eps, 4 * eps, d), 2 * eps, 1.0 - 2 * eps)
            v = s.test(p)
            diff = s.batch(p + eps * s.eye) - v
            t = s.rng.normal(size=d)
            t /= np.linalg.norm(t)
            a, b = s.batch([p - eps * t, p + eps * t])
            if not np.isfinite(v + a + b) or not np.all(np.isfinite(diff)):
                return
            if max(abs(b - v - t @ diff), abs(a - v + t @ diff)) > max(
                3.0e-13 * abs(v), 1.0e-7 * max(abs(diff)), 1.0e-17
            ):
                eps = max(eps * 0.4, 1.0e-9)
                continue
            g = diff / ((p + eps) - p)
            planes.append(g)
            rhs.append(g @ (p - origin) - (v - offset))
            anchors.append(p)
            break
        else:
            return


def contract(s, x, planes, anchors, res):
    """Refine on the constraints that are nearly active at the current LP solution."""
    n = s.n
    ids = np.flatnonzero(res.slack < 1.0e-7)
    if len(ids) < n + 1:
        return
    a = np.asarray(anchors)[ids]
    g = np.asarray(planes)[ids]
    for factor in (0.002, 0.00001, 1.0e-7, 1.0e-9):
        if s.remaining <= len(a):
            return
        d = factor * (a - x)
        values = s.batch(x + d)
        b = np.einsum("ij,ij->i", g, d) - (values - values[0])
        delta = np.linalg.lstsq(g - g.mean(axis=0), b - b.mean(), rcond=1.0e-8)[0]
        q = np.clip(x + delta, 0.0, 1.0)
        best = s.best
        if s.test(q) <= best:
            x = q
