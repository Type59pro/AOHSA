"""Early local searches when the population has many more members than coordinates."""

import numpy as np

from .._local import bfgs, line
from ._carrier import direction, analyze, demod, pilot


def pair(s, indices, grid=21, points=4, space=0.09):
    q = s.section(indices, s.x, s.remaining)
    q.test(s.x[indices])
    g = (np.arange(grid * grid) + 0.5) / (grid * grid)
    p = np.column_stack([g, (g * grid * grid * 0.61803398875) % 1.0])
    values = q.batch(p)
    done = []
    for j in np.argsort(values):
        x = p[j]
        if done and np.min(np.linalg.norm(np.asarray(done) - x, axis=1)) < space:
            continue
        v = q.section(np.arange(2), x, q.remaining)
        v.test(x)
        v.attempt(45, bfgs, economical=True, working_set=True)
        done.append(x)
        if len(done) >= points:
            break


def dip(s, seed=3779, cfg=(8, 8, 3, 0.65), h=0.004, num=2, scale=0.24):
    n = s.n
    v = direction(s, seed)
    o, amp = analyze(s, v, count=94)
    if o < 24 or o > 280 or not amp > 0.0:
        return
    margin = 0.49 - cfg[0] * np.pi * cfg[3] * abs(v) / o
    if min(margin) < 0.1:
        return
    x = np.full(n, 0.5)
    for i in range(num):
        P = np.vstack([x, x + h * s.eye])
        a = demod(s, v, o, P, cfg)
        d = (a[0] - a[1:]) / h
        d /= np.linalg.norm(d)
        # approximate trough
        t = np.linspace(0.012, scale * np.sqrt(n), 8)
        Q = 0.5 + np.clip(x - 0.5 + t[:, None] * d, -margin, margin)
        y = demod(s, v, o, Q, cfg)
        s.batch(Q)
        j = y.argmin()
        if y[j] >= a[0]:
            break
        x = Q[j]
        scale *= 0.46
    s.attempt(40 * n, bfgs, economical=True, working_set=True, diagonal=0.01)


def seed_local(s, tasks):
    if tasks:
        if sum(len(g.indices) for g in tasks if len(g.indices) <= 2) < 0.67 * s.n:
            return
        for g in tasks:
            if len(g.indices) > 2 or g.contrast <= 1.0e-13 * tasks[0].contrast:
                continue
            if len(g.indices) == 1:
                line(s, s.x, s.best, s.eye[g.indices[0]], grid=66, keep=3, steps=13)
            else:
                pair(s, g.indices)
    elif pilot(s):
        dip(s)


def parents(s, num=6, diagonal=0.04):
    order = np.argsort(s.population.costs)
    count = min(num, len(order))
    for i in range(count):
        if s.remaining < 3 * s.n:
            return
        x = s.x if i == 0 else s.population.points[order[i]]
        q = s.section(np.arange(s.n), x, s.remaining)
        q.test(x)
        q.attempt(
            s.remaining // (count - i),
            bfgs,
            economical=True,
            working_set=True,
            diagonal=diagonal,
        )
