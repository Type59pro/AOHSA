"""Allocate probes to the active blocks when other directions have zero response."""

import numpy as np

from .._local import polish
from ._cascade import fast, harmon, scan
from ._coupling import Block
from ._cusp import refine
from ._harmonic import screen

from ._latent import frame
from ._links import balance, core, line
from ._radial import locate


def rough(q):
    rng = np.random.default_rng(2168)
    t = np.arange(-4, 5)
    score = []
    for h in [1.7e-6, 2.1e-6, 6.0e-7]:
        p = rng.uniform(0.15, 0.85, q.n)
        d = rng.uniform(-1.0, 1.0, q.n)
        y = q.batch(p + h * t[:, None] * d)
        score.append(
            np.max(abs(np.diff(y, 3)))
            / max(np.ptp(y), 1.0e-8 * np.max(abs(y)), 1.0e-150)
        )
    return np.median(score) > 1.0e-4


def isolate(q):
    # High-order differences suppress smooth terms. Recheck the
    # response across an independent anchor before splitting.
    rng = np.random.default_rng(6480)
    C = []
    for h in [2.3e-6, 6.8e-7]:
        p = rng.uniform(0.23, 0.77, q.n)
        P = (p + h * np.arange(-2.0, 3.0)[:, None, None] * q.eye).reshape(-1, q.n)
        y = q.batch(P).reshape(5, -1)
        C.append(np.linalg.norm(np.diff(y, 3, axis=0), axis=0) / h)
    a = np.max(C, axis=0)
    g = np.argsort(a)
    k = np.argmax(a[g[1:]] / np.maximum(a[g[:-1]], 1.0e-9 * a.max())) + 1
    return np.sort(g[:k]), np.sort(g[k:])


def prepare(s, groups):
    from ._components import folded, more

    quick = getattr(s, "rapid_groups", False)
    other = []
    mixed = []
    for t in groups:
        ids = t.indices
        if len(ids) < 2:
            continue
        q = s.section(ids, s.x, s.remaining)
        if rough(q):
            mixed.append(ids)
            continue
        if screen(q, np.arange(q.n)):
            a = (
                (quick and q.attempt(q.remaining, more, True))
                or q.attempt(q.remaining, harmon)
                or q.attempt(q.remaining, harmon, 3.4e-5, 1737)
            )
            if a:
                continue
        other.append(ids)
    if len(other) != 2 or len(mixed) != 1:
        return
    for i, ids in enumerate(other):
        q = s.section(ids, s.x, s.remaining)
        if i == len(other) - 1:
            q.short_radial = quick and True and 12 <= q.n <= 20
            q.attempt(q.remaining, locate, compact=True)
        else:
            if quick and q.n >= 6 and q.attempt(q.remaining, folded, 16):
                continue
            M = q.attempt(q.remaining, fast)
            if M is None:
                M = frame(q, quick=True)
            scan(q, M)
    ids = mixed[0]
    q = s.section(ids, s.x, s.remaining)
    u, v = isolate(q)
    return q, u, v, ids


def single(s, M, ids):
    V = np.array([[0.31], [0.74]])
    p = []
    fast = getattr(s, "rapid_groups", False)
    for N in (M, M.reverse()):
        value, _score = line(N, V, np.ones(1), 145 if fast else 570)
        x = 0.5 + np.array([value])
        p.append(
            balance(
                N, V, x, steps=7 if fast else 8, count=3 if fast else None, rho=0.065
            )
        )
    M.pairs(p[0][None, :], p[1][None, :])
    for level in (1, 4, 20, 100):
        for i in s.active[ids]:
            pts = np.tile(s.point, (241, 1))
            pts[:, i] += np.arange(-120, 121) * np.spacing(s.point[i]) * level
            s.physical_batch(pts)
    return 14


def work(s, tasks):
    plan = prepare(s, tasks)
    if plan is None:
        return
    q, u, v, ids = plan
    if len(u) != len(v) or not len(u) or len(u) == 2 or len(u) > 15:
        return
    q.tight_links = getattr(s, "rapid_groups", False)
    M = Block(q, u, v)
    if M.n == 1:
        return single(s, M, ids)
    ans = core(M)
    if not ans:
        return
    x, y, N, P, R, vals = ans
    M.pairs(x[None, :], y[None, :])
    x = balance(M, vals[3], x, steps=4, rho=0.012)
    y = balance(N, P, y, R, steps=9, rho=0.055)
    M.pairs(x[None, :], y[None, :])
    q0 = q.section(u, q.x, q.remaining)
    q0.test(q.x[u])
    q0.attempt(q0.remaining, refine)
    q.attempt(q.remaining, polish, high=2.0e-10, low=5.0e-16, cycles=4)
    # Near a fractional cusp the mapping from the normalized box can
    # skip the best representable point on a short coordinate line.
    ix = s.active[ids[u]]
    if s.remaining >= 32 * len(ix):
        delta = np.r_[1:17, -16:0]
        pts = np.tile(s.point, (len(delta), len(ix), 1))
        pts[:, np.arange(len(ix)), ix] += delta[:, None] * np.spacing(s.point[ix])
        s.physical_batch(pts.reshape(-1, len(s.point)))
    for level in [1, 4, 12, 36, 80]:
        if s.remaining < 2 * len(ids):
            break
        ix = s.active[ids]
        pts = np.tile(s.point, (2 * len(ids), 1))
        j = np.arange(len(ids))
        d = level * np.spacing(s.point[ix])
        pts[j, ix] += d
        pts[len(ids) + j, ix] -= d
        s.physical_batch(pts)
    return 14


def explore(s, tasks):
    if len(tasks) < 4 or s.remaining < 180 * s.n:
        return
    if not any(t.contrast == 0.0 for t in tasks):
        return
    active = [t for t in tasks if t.contrast > 0.0]
    if len(active) == 2:
        from ._hinges import hinge

        operation = hinge
    elif len(active) < 4 or any(len(t.indices) < 2 for t in active):
        return
    else:
        operation = work
    at = s.ne
    with s.stage("components"), s.numerics():
        result = s.attempt(s.remaining - 50, operation, active)
    s.sub_calls = s.ne - at
    s.sub_fit = int(result or 0)
    if result:
        s.population.admit(s)
    return bool(result)
