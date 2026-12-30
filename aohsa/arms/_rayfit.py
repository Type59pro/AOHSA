"""Recover radial mixtures by eliminating polynomial trends along each chord."""

import numpy as np
from types import SimpleNamespace
from scipy.optimize import least_squares
from scipy.special import softmax


class RayFit:
    def __init__(self, R, bg=4, weight=1):
        self.R = R
        self.m, self.num = R.y.shape
        self.bg = bg
        t = R.t
        self.t = t[None, :, None]
        self.scale = np.median(abs(R.y))
        self.y = R.y / self.scale
        self.basis = np.vstack([t**j for k in (bg + 1, 3, 3) for j in range(k)]).T
        self.idx = np.repeat([0, 1, 2], [bg + 1, 3, 3])
        self.weight = 1.0 / (abs(t) + 0.09) ** weight
        self.cached = None

    def unpack(self, u):
        return np.exp(u[:3]), np.exp(u[3:5]), u[5:].reshape(self.m, 2)

    def evaluate(self, u):
        if self.cached is not None and np.array_equal(u, self.cached):
            return
        self.cached = u.copy()
        a, q, p = self.unpack(u)
        r = np.tile(self.t * self.t, (self.m, 1, 3))
        r[:, :, 1:] += q - 2.0 * p[:, None, :] * self.t
        r = np.maximum(r, 1.0e-9)
        phi = -a * r - 0.5 * np.log(r)
        w = softmax(phi, axis=-1)
        B = w[:, :, self.idx] * self.basis
        C = B * self.weight[None, :, None]
        norms = np.linalg.norm(C, axis=1, keepdims=True)
        C = C / norms
        pinv = np.linalg.pinv(C, rcond=1.0e-12)
        u0 = pinv @ (self.y * self.weight)[:, :, None]
        self.co = u0[:, :, 0] / norms[:, 0, :]
        yhat = (B @ self.co[:, :, None])[:, :, 0]
        P = (self.basis[None, :, :] * self.co[:, None, :]) @ np.eye(3)[self.idx]
        Z = w * (P - yhat[:, :, None]) * self.weight[None, :, None]
        Q = -Z[:, :, 1:] * (a[1:] + 0.5 / r[:, :, 1:])
        J = np.concatenate([-r * a * Z, Q * q, -2 * self.t * Q], axis=2)
        J -= C @ (pinv @ J)
        self.J = np.zeros((self.m, self.num, len(u)))
        self.J[:, :, :5] = J[:, :, :5]
        for i in range(self.m):
            self.J[i, :, 5 + 2 * i : 7 + 2 * i] = J[i, :, 5:]
        self.res = ((yhat - self.y) * self.weight).ravel()
        self.J = self.J.reshape(-1, len(u))
        self.w = w

    def fun(self, u):
        self.evaluate(u)
        return self.res

    def jac(self, u):
        self.evaluate(u)
        return self.J

    def solve(self, start, it=100):
        lo = np.r_[np.log([0.1, 1.75, 0.16, 0.54, 0.54]), np.full(2 * self.m, -1.34)]
        hi = np.r_[np.log([3.0, 16.0, 3.8, 1.85, 1.85]), np.full(2 * self.m, 1.34)]
        return least_squares(
            self.fun,
            np.clip(start, lo, hi),
            jac=self.jac,
            bounds=(lo, hi),
            max_nfev=it,
            ftol=1.0e-12,
            x_scale="jac",
            gtol=None,
        )


def piece(R, j):
    return SimpleNamespace(t=R.t, y=R.y[j : j + 1], scale=R.scale, d=R.d[j : j + 1])


def fit_profile(R, j, seed=439, it=3):
    S = piece(R, j)
    fit = RayFit(S)
    rng = np.random.default_rng(seed)
    sols = []
    for i in range(it):
        if i == 0:
            u = np.r_[np.log([0.5, 7.0, 1.35, 1.2, 1.23]), 0.0, 0.0]
        else:
            _, v = min(sols, key=lambda z: z[0])
            a, q, p = fit.unpack(v)
            a[1] = rng.uniform(4.0, 12.0)
            q[0] = rng.uniform(0.88, 1.6)
            if i % 3 == 0:
                a[2] = 1.1
                a[0] = 0.42
                q[1] = 1.34
                p[0, 1] = rng.uniform(-0.38, 0.38)
            p[0, 0] = rng.uniform(-0.28, 0.28)
            u = np.r_[np.log(a), np.log(q), p[0]]
        o = fit.solve(u, 70)
        err = np.linalg.norm(o.fun)
        sols.append((err, o.x))
        if err < 3.0e-9:
            break
    return min(sols, key=lambda z: z[0])


def rayset(s, count=None, num=66, seed=2931, center=None):
    rng = np.random.default_rng(seed)
    n = s.n
    scale = 0.21 * np.sqrt(n)
    if count is None:
        count = int(n * 1.67) + 18
    d = rng.choice([-1.0, 1.0], size=(count, n)) / np.sqrt(n)
    d *= np.sign(d[:, :1])
    if n < 24:
        d = np.unique(d, axis=0)
    rng.shuffle(d)
    t = 2.19 * np.cos(np.pi * (np.arange(num) + 0.5) / num)
    X = 0.5 + scale * t[None, :, None] * d[:, None, :]
    y0 = s.test(np.full(n, 0.5))
    y = s.batch(X.reshape(-1, n)).reshape(len(d), num) - y0
    return SimpleNamespace(d=d, t=t, scale=scale, y=y, y0=y0)


def consensus(R, seed=1059, num=12):
    sols = []
    for j in range(min(num, len(R.y))):
        e, u = fit_profile(R, j, seed=seed + j * 854, it=4)
        sols.append((e, u))
    sols = sorted(sols, key=lambda v: v[0])
    z = np.array([u[:5] for e, u in sols])
    use = max(3, min(8, sum(e < sols[1][0] * 6 for e, u in sols)))
    center = np.median(z[:use], axis=0)
    return center, sols


class Bulk:
    def __init__(self, R):
        self.m, self.n = R.y.shape
        self.t = t = R.t[None, :, None]
        self.weight = 1.0 / (abs(t) + 0.09)
        self.y = R.y[:, :, None] / np.median(abs(R.y), axis=1)[:, None, None]
        self.index = np.repeat(np.arange(3), [5, 3, 3])
        self.basis = t ** np.r_[0:5, 0:3, 0:3]
        self.positions = np.eye(3)[self.index]

    def calc(self, C, p, proj=None):
        a = np.exp(C[:3])
        q = np.exp(C[3:])
        r = np.tile(self.t**2, (self.m, 1, 3))
        r[:, :, 1:] += q - 2.0 * self.t * p[:, None, :]
        phi = -a * r - 0.5 * np.log(r)
        w = softmax(phi, axis=-1)
        B = w[:, :, self.index] * self.basis
        A = B * self.weight
        Q, H = np.linalg.qr(A, mode="reduced")
        c = np.linalg.solve(H, Q.transpose(0, 2, 1) @ (self.y * self.weight))
        yhat = B @ c
        e = (yhat - self.y) * self.weight
        if proj is False:
            return np.linalg.norm(e, axis=(1, 2))
        P = (self.basis * c.transpose(0, 2, 1)) @ self.positions
        Z = w * (P - yhat) * self.weight
        D = -Z[:, :, 1:] * (a[1:] + 0.5 / r[:, :, 1:])
        J = -2 * self.t * D
        if proj is True:
            J = np.concatenate([-Z * r * a, D * q, J], axis=2)
        J -= Q @ (Q.transpose(0, 2, 1) @ J)
        return J, e

    def fit(self, C, d=10, detail=False):
        q = np.exp(C[3:])
        cap = np.sqrt(q) * 0.997
        span = min(0.98, 2.6 / np.sqrt(d))
        p = np.zeros((self.m, 2))
        best = np.full(self.m, np.inf)
        for z in np.linspace(-span, span, 13):
            trial = np.tile([0.0, z * cap[-1]], (self.m, 1))
            loss = self.calc(C, trial, False)
            mask = loss < best
            best[mask] = loss[mask]
            p[mask] = trial[mask]
        for it in range(6):
            J, e = self.calc(C, p)
            v = J[:, :, [1]]
            delta = np.sum(v * e, axis=(1, 2)) / np.sum(v * v, axis=(1, 2))
            p[:, 1] = np.clip(p[:, 1] - np.clip(delta, -0.16, 0.16), -cap[1], cap[1])
        best[:] = np.inf
        base = p.copy()
        for z in np.linspace(-span, span, 21):
            trial = base.copy()
            trial[:, 0] = z * cap[0]
            J, e = self.calc(C, trial)
            v = J[:, :, [1]]
            delta = np.sum(v * e, axis=(1, 2)) / np.sum(v * v, axis=(1, 2))
            loss = np.linalg.norm(e - v * delta[:, None, None], axis=(1, 2))
            mask = loss < best
            best[mask] = loss[mask]
            trial[:, 1] = np.clip(
                trial[:, 1] - np.clip(delta, -0.04, 0.04), -cap[1], cap[1]
            )
            p[mask] = trial[mask]
        return self.refine(C, p, 6)

    def refine(self, C, p, count=5):
        cap = np.exp(C[3:] * 0.5) * 0.997
        loss = np.full(self.m, np.inf)
        best = p.copy()
        for it in range(count):
            J, e = self.calc(C, p)
            diff = np.linalg.norm(e, axis=(1, 2))
            mask = diff < loss
            loss[mask] = diff[mask]
            best[mask] = p[mask]
            delta = (np.linalg.pinv(J) @ e)[:, :, 0]
            p = np.clip(p - np.clip(delta, -0.11, 0.11), -cap, cap)
        return best, loss

    def update(self, C, p, count=5):
        for i in range(count):
            J, e = self.calc(C, p, True)
            A = J[:, :, -2:]
            B = J[:, :, :5]
            B -= A @ (np.linalg.pinv(A) @ B)
            r = e - A @ (np.linalg.pinv(A) @ e)
            dn = np.linalg.norm(r, axis=(1, 2))
            w = np.minimum(1.0, np.median(dn) * 4 / np.maximum(1.0e-12, dn))
            v = np.linalg.lstsq(
                (B * w[:, None, None]).reshape(-1, 5),
                (r * w[:, None, None]).ravel(),
                rcond=1.0e-12,
            )[0]
            C = C - v / max(1.0, np.max(abs(v)) / 0.035)
            p, loss = self.refine(C, p, 4)
        return C, p, loss


def predict(R, p, loss, power=1.0):
    w = np.minimum(1.0, np.median(loss) * 3 / np.maximum(loss, 1.0e-12)) ** power
    h = np.linalg.lstsq(R.d * w[:, None], p * w[:, None], rcond=None)[0]
    return 0.5 + h.T * R.scale


def smoothness(s, basis):
    d = np.cos(1.325 * np.arange(s.n) + 0.19)
    d /= np.linalg.norm(d)
    t = 0.21 * np.sqrt(s.n)
    z = 0.5 + 0.59 * t * d
    out = []
    for h in [0.023, 0.0024, 0.0001]:
        Y = s.batch(z + np.arange(-5.0, 6.0)[:, None] * d * h)
        out.append(np.linalg.norm(np.diff(Y, 6)) / basis[0])
    return out


def radial(s):
    R = rayset(s)
    C, _ = consensus(R)
    b = Bulk(R)
    p, loss = b.fit(C, s.n)
    c, p, loss = b.update(C, p, 5)
    if np.median(loss) > 4.0e-5:
        return
    P = predict(R, p, loss)
    # Refine the narrow basin first. The regular part can mask the
    # improvement until a near-center point is reached.
    from ._reference import small
    from ._lift import cone2
    from .._local import bfgs

    level = s.best
    q = s.section(np.arange(s.n), np.clip(P[0], 0.0, 1.0), s.remaining)
    q.test(P[0])
    q.attempt(24 * s.n, bfgs, economical=True, working_set=True)
    q.attempt(48 * s.n, cone2, 11)
    if s.best < level:
        s.attempt(54 * s.n, small)
        return True
