"""Soft bodies for crashes, after the way BeamNG does it: the car's body is a web of small masses and springs round a stiff
cockpit; springs give, stay bent once pulled or pushed too far, harden as they pack together, and snap. The barrier is made of
its own masses: tyres in strapped stacks, or a steel rail on posts. Both push on each other; the cockpit follows the replay."""
import math
import zlib
import re
import numpy as np

H = .21                                                        # how far apart the car's masses sit


def _rot(q, v):
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


FRONT_ENGINE = re.compile(r"mustang|vantage|m4|amg|mercedes|rc_?f|lexus", re.I)
REAR_ENGINE = re.compile(r"porsche.*(911|992|991)|911|992|gt3r|rsr", re.I)


def frame(lo, hi, hubs, proto=False, name=""):
    """What a race car is built round, placed from where its wheels sit: [(from, to, half its width across, half its height, how strong,
    never gives)]. A GT3: a cockpit with a cage in it, a frame of two legs with a crash beam at each end, radiators, the engine;
    a prototype: a narrow carbon tub, a nose box, engine and gearbox bolted to it as one, a box behind the gearbox.
    Car axes: x across, -y forwards, z up."""
    yf = float(np.mean([h[1] for h in hubs if h[1] < 0]))
    yr = float(np.mean([h[1] for h in hubs if h[1] > 0]))
    zh = float(np.mean([h[2] for h in hubs]))
    xh = float(np.mean([abs(h[0]) for h in hubs]))
    z0 = lo[2]
    M = []

    def box(x, y0, y1, w, z, h, strong, solid=False):
        M.append((np.array([x, y0, z], float), np.array([x, y1, z], float), w, h, strong, solid))

    def across(y, x, z, h, strong, solid=False, d=.06):
        M.append((np.array([-x, y, z], float), np.array([x, y, z], float), d, h, strong, solid))
    nose, tail = yf - lo[1], hi[1] - yr
    if proto:
        box(0, yf - .30, yr - 1.00, .34, z0 + .30, .28, 1.0, True)       # the tub, from the driver's feet to the engine
        box(0, yf + .75, yr - 1.00, .46, z0 + .42, .40, 1.0, True)
        box(0, yf - .92 * nose, yf - .30, .15, z0 + .28, .13, .75)       # the nose box
        box(0, yr - 1.00, yr + .30, .24, z0 + .30, .24, 1.0, True)       # engine and gearbox
        box(0, yr + .30, yr + .80 * tail, .12, z0 + .30, .12, 1.1)       # the box behind it
        for s in (-1, 1):
            box(s * .66, yf + 1.0, yr - .75, .15, z0 + .28, .18, .20)    # radiators in the sidepods
        box(0, yf - .9 * nose, yr + .6 * tail, .62, z0 + .05, .05, .22)  # the plank
    else:
        front, back = bool(FRONT_ENGINE.search(name)), bool(REAR_ENGINE.search(name)) and not FRONT_ENGINE.search(name)
        fire, bulk = yf + (.72 if front else .40), yr - (.25 if front else .75 if not back else .55)
        box(0, fire, bulk, .70, z0 + .40, .42, 1.0, True)                # the cockpit and its cage
        for s in (-1, 1):
            box(s * .38, yf - .62 * nose, fire, .07, zh + .06, .10, 1.25)      # the legs of the front frame
            box(s * .40, bulk, yr + .60 * tail, .07, zh + .08, .10, 1.25)
            box(s * .78, fire + .1, bulk - .1, .06, z0 + .30, .14, .55)        # what's in the doors
        across(yf - .66 * nose, .56, zh + .05, .08, .85)                 # crash beams
        across(yr + .66 * tail, .54, zh + .10, .08, .85)
        box(0, yf - .60 * nose, yf - .34 * nose, .42, zh, .20, .16)      # radiators lie behind the front one
        if front:
            box(0, yf - .18, fire, .30, zh + .08, .26, 1.0, True)
            box(0, yr - .25, yr + .28, .20, zh + .04, .18, 1.0, True)
        elif back:
            box(0, yr - .1, yr + .55 * tail, .32, zh + .08, .24, 1.0, True)
        else:
            box(0, bulk, yr + .26, .32, zh + .10, .28, 1.0, True)
        for h in hubs:                                                   # a wheel's pushed back against the cockpit: that takes a lot
            if h[1] < 0:
                M.append((np.array([h[0], h[1] - .20, zh + .02]), np.array([h[0], fire + .10, zh + .02]), .12, .16, .55, False))
    for h in hubs:                                                       # what the wheels hang on
        across(h[1], xh - .28, zh + .02, .12, 1.0, True, .12)
    return M


class Body:
    """p: points of the car's skin in its own axes (x across, -y forwards, z up)"""

    def __init__(self, p, mass=1380.0, members=None):
        lo, hi = np.percentile(p, .1, 0), np.percentile(p, 99.9, 0)
        p = p[((p >= lo) & (p <= hi)).all(1)]
        self.lo, self.hi, self.mass = lo, hi, mass
        n = np.maximum(2, np.ceil((hi - lo) / H).astype(int))
        self.h = (hi - lo) / n
        c = np.clip(((p - lo) / self.h).astype(int), 0, n - 1)
        G = np.zeros(n, int)
        np.add.at(G, tuple(c.T), 1)
        O = G > 0
        for ax in (0, 2):                                       # solid inside
            a = np.maximum.accumulate(O, ax)
            b = np.flip(np.maximum.accumulate(np.flip(O, ax), ax), ax)
            O = O | (a & b)
        self.n, self.O = n, O
        idx = -np.ones(n, int)
        I = np.argwhere(O)
        idx[tuple(I.T)] = np.arange(len(I))
        self.I, self.idx = I, idx
        self.X0 = lo + (I + .5) * self.h
        X = self.X0
        front, rear, sidew = X[:, 1] - lo[1], hi[1] - X[:, 1], hi[0] - np.abs(X[:, 0])
        # what never gives: the cockpit cage, engine and axles
        self.core = (front > .95) & (rear > .85) & (sidew > .24) & (X[:, 2] < lo[2] + .85)
        roof = X[:, 2] >= lo[2] + .85
        ease = lambda d, a, b: np.clip((d - a) / (b - a), 0, 1)
        self.stiff = np.minimum.reduce([.10 + .90 * ease(front, .10, .90), .13 + .87 * ease(rear, .10, .80), .28 + .72 * ease(sidew, .05, .45)])
        self.stiff = np.where(roof, np.maximum(self.stiff, .55), self.stiff)
        if members:                                               # its real frame: strong there, hardly anything in between
            s_, core = np.full(len(X), .012), np.zeros(len(X), bool)
            s_[X[:, 2] < lo[2] + .15] = .05                       # the floor
            for a_, b_, w_, h_, k_, solid in members:
                d = b_ - a_
                u = np.clip(((X - a_) @ d) / max(1e-6, d @ d), 0, 1)
                e = np.abs(X - a_ - u[:, None] * d)
                along = int(np.argmax(np.abs(d)))
                r_ = np.array([w_, w_, h_])
                r_[along] = 0
                gap = np.max((e - r_) / self.h, 1)                # in masses
                s_ = np.maximum(s_, k_ * np.clip(1.15 - gap, 0, 1))
                if solid:
                    core |= gap < .5
            roof = X[:, 2] >= lo[2] + .85
            self.core = core & ~roof
            self.stiff = np.where(roof, np.maximum(s_, .5), s_)
        A, B = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (dx, dy, dz) <= (0, 0, 0):
                        continue
                    J = I + [dx, dy, dz]
                    ok = ((J >= 0) & (J < n)).all(1)
                    j = np.where(ok, idx[tuple(np.clip(J, 0, n - 1).T)], -1)
                    k = np.flatnonzero(j >= 0)
                    A.append(k)
                    B.append(j[k])
        a, b = np.concatenate(A), np.concatenate(B)
        go = ~(self.core[a] & self.core[b])
        self.a, self.b = a[go], b[go]
        self.L00 = np.linalg.norm(X[self.b] - X[self.a], axis=1)
        self.L0 = self.L00.copy()
        s = (self.stiff[self.a] + self.stiff[self.b]) / 2
        self.fy = 9.0e3 * s * (H / self.L00)                    # force at which it starts to fold (N)
        self.k = 6.0e5 * (.35 + .65 * s)
        self.broke = np.zeros(len(self.a), bool)
        self.m = np.full(len(X), .55)
        k = np.zeros(len(X), int)                              # the skin: masses with an empty place next to them
        for ax in range(3):
            for d in (-1, 1):
                J = I.copy()
                J[:, ax] += d
                ok = ((J >= 0) & (J < n)).all(1)
                k += ~(ok & (np.where(ok, idx[tuple(np.clip(J, 0, n - 1).T)], -1) >= 0))
        self.shell = np.flatnonzero((k > 0) & (X[:, 2] < lo[2] + 1.0))
        self.x = None
        self.local = X.copy()                                   # where each mass is now, in the car's axes

    # -------------------------------------------------------------- the springs' forces on everybody
    def forces(self, x, v):
        a, b, N = self.a, self.b, len(x)
        d = x[b] - x[a]
        L = np.sqrt((d * d).sum(1))
        u = d / np.maximum(L, 1e-6)[:, None]
        e = L - self.L0
        f = self.k * e
        pack = 1 + 5 * np.clip((self.L00 - self.L0) / self.L00, 0, 1) ** 2 * 2.5      # the more it has folded, the harder it gets
        lim = self.fy * pack
        over = np.abs(f) - lim
        go = over > 0
        if go.any():
            self.L0 = np.where(go, np.maximum(self.L0 + np.sign(f) * over / self.k, .22 * self.L00), self.L0)
            f = self.k * (L - self.L0)
            f = np.clip(f, -8 * lim, lim)
        self.broke |= L > 1.45 * self.L00
        rv = ((v[b] - v[a]) * u).sum(1)
        f = f + np.clip(14.0 * rv, -lim, lim)
        f[self.broke] = 0
        F = f[:, None] * u
        out = np.empty((N, 3))
        for c in range(3):
            out[:, c] = np.bincount(a, F[:, c], N) - np.bincount(b, F[:, c], N)
        return out


class Tyres:
    """Stacks of old tyres, two deep, strapped to their neighbours, in front of something solid."""
    R, T = .30, .21

    def __init__(self, at, t1, nw, ground, top, reach=8.5, deep=2, span=(-99, 99)):
        s = np.arange(-reach, reach + .01, .61)
        s = s[(s > min(span[0], -.7) - .3) & (s < max(span[1], .7) + .3)]      # (only where there is a wall)
        nz = max(2, min(7, int(round((top - ground) / self.T))))
        S, D, Z = np.meshgrid(np.arange(len(s)), np.arange(deep), np.arange(nz), indexing="ij")
        self.shape = S.shape
        S, D, Z = S.ravel(), D.ravel(), Z.ravel()
        self.t1, self.nw, self.at, self.ground = t1, nw, at, ground
        self.s0 = s[S] + (D % 2) * .3
        self.X0 = np.c_[(at + 0 * nw)[None, :2] + t1[None, :2] * self.s0[:, None] - nw[None, :2] * (self.R + D * .56)[:, None], ground + (Z + .5) * self.T]
        self.x, self.v = self.X0.copy(), np.zeros_like(self.X0)
        self.m = np.full(len(S), 9.5)
        self.back = deep * .60 + .10                            # the solid thing behind them
        idx = np.arange(len(S)).reshape(self.shape)
        A, B, K = [], [], []
        for (i, j, k), kind in (((1, 0, 0), 0), ((0, 1, 0), 1), ((1, 1, 0), 1), ((0, 0, 1), 2)):
            a = idx[:idx.shape[0] - i, :idx.shape[1] - j, :idx.shape[2] - k].ravel()
            b = idx[i:, j:, k:].ravel()
            A.append(a)
            B.append(b)
            K.append(np.full(len(a), kind))
        self.a, self.b, self.kind = np.concatenate(A), np.concatenate(B), np.concatenate(K)
        self.L0 = np.linalg.norm(self.X0[self.b] - self.X0[self.a], axis=1)
        self.slack = np.array([.10, .16, .05])[self.kind]
        self.kt = np.array([7.0e4, 3.0e4, 3.5e4])[self.kind]
        self.hold = np.array([1.1e4, 7.0e3, 7.5e3])[self.kind]  # a strap (or bolt) tears at this
        self.torn = np.zeros(len(self.a), bool)
        self.low = Z == 0

    def forces(self):
        d = self.x[self.b] - self.x[self.a]
        L = np.sqrt((d * d).sum(1))
        u = d / np.maximum(L, 1e-6)[:, None]
        e = L - self.L0
        f = np.where(e > self.slack, self.kt * (e - self.slack), np.where(e < 0, 1.5e5 * e * (1 + 6 * np.abs(e)), 0))
        self.torn |= f > self.hold
        f = np.where(self.torn & (e > 0), 0, f)
        rv = ((self.v[self.b] - self.v[self.a]) * u).sum(1)
        f = f + np.where(f != 0, 1100 * rv, 0)
        F = f[:, None] * u
        out = np.empty_like(self.x)
        N = len(self.x)
        for c in range(3):
            out[:, c] = np.bincount(self.a, F[:, c], N) - np.bincount(self.b, F[:, c], N)
        out[:, 2] -= self.m * 9.81
        pen = self.ground + self.T / 2 - self.x[:, 2]
        on = pen > 0
        fz = np.where(on, 6.0e4 * pen - 300 * self.v[:, 2], 0)
        fz = np.maximum(fz, 0)
        out[:, 2] += fz
        sp = np.sqrt((self.v[:, :2] ** 2).sum(1))
        out[:, :2] -= (.75 * np.maximum(fz, on * self.m * 9.81) * np.minimum(1, sp / .15) / np.maximum(sp, 1e-6))[:, None] * self.v[:, :2]
        depth = -((self.x[:, :2] - self.at[:2]) @ self.nw[:2]) + self.R - self.back
        hit = depth > 0
        out[hit, :2] += self.nw[None, :2] * (np.maximum(0, 2.0e5 * depth[hit] - 3500 * (self.v[hit, :2] @ self.nw[:2])))[:, None]
        return out

    def contact(self, x, v, r):
        """the car's masses x against the tyres: forces on both"""
        lo, hi = x.min(0) - .5, x.max(0) + .5
        near = np.flatnonzero(((self.x > lo) & (self.x < hi)).all(1))
        Fc, Ft = np.zeros_like(x), np.zeros_like(self.x)
        if not len(near):
            return Fc, Ft, 0.0
        y = self.x[near]
        d = x[:, None, :2] - y[None, :, :2]
        q = np.sqrt((d * d).sum(2))
        dz = np.abs(x[:, None, 2] - y[None, :, 2])
        pen = r + self.R - q
        i, j = np.nonzero((pen > 0) & (dz < .20))
        if not len(i):
            return Fc, Ft, 0.0
        u = d[i, j] / np.maximum(q[i, j], 1e-6)[:, None]
        rv = v[i, :2] - self.v[near[j], :2]
        n = (rv * u).sum(1)
        p = pen[i, j]
        f = np.maximum(0, 5.0e4 * p * (1 + 9 * p) - 900 * n)
        vt = rv - n[:, None] * u
        st = np.sqrt((vt * vt).sum(1))
        F = f[:, None] * u - (.55 * f * np.minimum(1, st / .4) / np.maximum(st, 1e-6))[:, None] * vt
        up = np.clip((y[j, 2] - x[i, 2]) / .2, -1, 1) * f * .06      # a tyre hit low is lifted
        for c in range(2):
            Fc[:, c] = np.bincount(i, F[:, c], len(x))
            Ft[:, c] = -np.bincount(near[j], F[:, c], len(self.x))
        Ft[:, 2] = np.bincount(near[j], up, len(self.x))
        return Fc, Ft, float(f.sum())

    def now(self):
        return self.x.copy()

    def step(self, F, dt):
        self.v += dt * (self.forces() + F) / self.m[:, None]
        self.x += dt * self.v

    def moved(self):
        return self.x - self.X0


class Rail:
    """A steel guard rail on posts (or, solid: concrete that doesn't move): one row of masses that only go back."""

    def __init__(self, at, t1, nw, ground, top, solid=False, reach=8.5, span=(-99, 99)):
        self.s = np.arange(-reach, reach + .01, .5)
        self.s = self.s[(self.s > min(span[0], -.6) - .3) & (self.s < max(span[1], .6) + .3)]
        self.at, self.t1, self.nw, self.solid = at, t1, nw, solid
        self.zmid, self.half = (ground + top) / 2, (top - ground) / 2 + .12
        n = len(self.s)
        self.u, self.du, self.bent = np.zeros(n), np.zeros(n), np.zeros(n)
        post = np.arange(n) % 4 == 0                             # a post every 2 m
        self.kp, self.fp = np.where(post, 4.0e5, 6e3), np.where(post, 1.9e4, 4e2)
        self.X0 = np.c_[(at[None, :2] + t1[None, :2] * self.s[:, None]), np.full(n, self.zmid)]
        self.load = np.zeros(n)

    def contact(self, x, v, r):
        d = -((x[:, :2] - self.at[:2]) @ self.nw[:2]) + r
        s = (x[:, :2] - self.at[:2]) @ self.t1[:2]
        g = np.clip((s - self.s[0]) / .5, 0, len(self.s) - 1.001)
        k = g.astype(int)
        w = g - k
        pen = d - (self.u[k] * (1 - w) + self.u[k + 1] * w)
        on = (pen > 0) & (pen < 1.2) & (np.abs(x[:, 2] - self.zmid) < self.half) & (s > self.s[0]) & (s < self.s[-1])
        Fc = np.zeros_like(x)
        self.load[:] = 0
        if not on.any():
            return Fc, None, 0.0
        vn = -(v[on, :2] @ self.nw[:2])
        f = np.maximum(0, 4.0e5 * pen[on] + 220 * vn)
        vt = v[on, :2] @ self.t1[:2]
        Fc[on, :2] = f[:, None] * self.nw[None, :2] - (.35 * f * np.clip(vt / .5, -1, 1))[:, None] * self.t1[None, :2]
        self.load = np.bincount(k[on], f * (1 - w[on]), len(self.s)) + np.bincount(k[on] + 1, f * w[on], len(self.s))
        return Fc, None, float(f.sum())

    def now(self):
        return self.u.copy()

    def step(self, F, dt):
        if self.solid:
            return
        u = self.u
        e = np.r_[u[0], u, u[-1]]
        bend = np.diff(e, 2)
        fr = self.kp * (u - self.bent)
        over = np.abs(fr) > self.fp                             # posts fold over
        self.bent = np.where(over, u - np.sign(fr) * self.fp / self.kp, self.bent)
        fr = np.clip(fr, -self.fp, self.fp)
        self.du += dt * (self.load + 6.0e5 * bend - fr - 500 * self.du) / 22.0
        self.u = np.maximum(0, u + dt * self.du)

    def moved(self):
        return -self.nw[None] * [1, 1, 0] * self.u[:, None]


class Car2:
    """another car in the way: a box that moves as the replay says"""

    def __init__(self, P, Q, fps):
        self.P, self.Q, self.fps = P, Q, fps
        self.t = 0.0

    def contact(self, x, v, r):
        g = min(len(self.P) - 1.001, max(0, self.t * self.fps))
        i, w = int(g), g - int(g)
        p, q = self.P[i] * (1 - w) + self.P[i + 1] * w, self.Q[i]
        l = _rot(q * [1, -1, -1, -1], x - p)
        d = np.stack([.93 + r - np.abs(l[:, 0]), 2.25 + r - np.abs(l[:, 1])], 1)
        on = (d > 0).all(1) & (l[:, 2] < .75)
        Fc = np.zeros_like(x)
        if not on.any():
            return Fc, None, 0.0
        ax = d[on].argmin(1)
        pen = np.minimum(d[on].min(1), .35)
        n = np.zeros((on.sum(), 3))
        n[np.arange(len(ax)), ax] = np.sign(l[on][np.arange(len(ax)), ax])
        n = _rot(q, n)
        vc = (self.P[i + 1] - self.P[i]) * self.fps
        f = np.maximum(0, 2.2e5 * pen * .5 - 120 * ((v[on] - vc) * n).sum(1))
        Fc[on] = f[:, None] * n
        return Fc, None, float(f.sum())

    def now(self):
        g = min(len(self.P) - 1.001, max(0, self.t * self.fps))
        i, w = int(g), g - int(g)
        q = self.Q[i] * (1 - w) + self.Q[i + 1] * w * (1 if self.Q[i] @ self.Q[i + 1] > 0 else -1)
        return self.P[i] * (1 - w) + self.P[i + 1] * w, q / np.linalg.norm(q)

    def step(self, F, dt):
        self.t += dt

    def moved(self):
        return np.zeros((0, 3))


def collide(body, wall, P, Q, fps, f0, f1, nw=None, free=True, dt=1.0e-4, hz=0):
    """The replay's path P, Q (all frames) from f0 to f1. Returns dict: car (frames x masses x 3: how far each has moved, in the
    car's axes), wall (frames x its masses x 3), back (frames: how far the cockpit is off the replay's path, along -nw),
    frames (the frames these are for), force."""
    n = len(P)
    f0, f1 = max(1, f0), min(n - 2, f1)
    core, shell = body.core, body.shell
    r = float(body.h.min()) / 2
    V = np.gradient(P, axis=0) * fps
    per = max(1, int(round(hz / fps)))                           # in between the replay's frames, for the skin (sheet.py)
    each = int(math.ceil(1 / fps / dt / per))
    sub = each * per
    fine = dict(d=[], p=[], q=[], wall=[], dt=1 / fps / per, per=per)
    dt = 1 / fps / sub
    nw = np.zeros(3) if nw is None else np.asarray(nw, float)
    X = body.local
    x = P[f0] + _rot(Q[f0][None], X)
    v = np.repeat(V[f0][None], len(X), 0)
    y = dy = 0.0
    into = -(V @ nw)                                             # speed into the wall on the replay's path
    a_rep = np.gradient(into) * fps
    met, touch, apart = False, bool(nw.any()) and free, 0.0
    out_c, out_w, out_y, out_f = [body.local - body.X0], [wall.moved()], [0.0], [0.0]
    if hasattr(wall, "t"):
        wall.t = f0 / fps
    # The replay has a place every few hundredths of a second: between two of them the car goes on smoothly (without that its
    # speed would jump at each, and the far end of the car crumple from its own weight).
    U = np.array(Q, float)
    for i in range(1, n):
        if U[i] @ U[i - 1] < 0:
            U[i] = -U[i]
    dU, dP = np.gradient(U, axis=0), V / fps
    p_, q_ = P[f0], U[f0] / np.linalg.norm(U[f0])
    vr_, loose = None, ~core
    most = 25 * 9.81 * dt                                        # what its own weight does to it, up to so many g; the rest is the replay's jumps
    def note(p, q):
        fine["d"].append((_rot((q * [1, -1, -1, -1])[None], x - p) - body.X0).astype(np.float32))
        fine["p"].append(p.copy())
        fine["q"].append(q.copy())
        fine["wall"].append(wall.now())
    if hz:
        note(p_, q_)
    for i in range(f0, f1):
        peak = 0.0
        for s in range(sub):
            w = (s + 1) / sub
            h0, h1, g0, g1 = 2 * w ** 3 - 3 * w * w + 1, 3 * w * w - 2 * w ** 3, w ** 3 - 2 * w * w + w, w ** 3 - w * w
            q = h0 * U[i] + h1 * U[i + 1] + g0 * dU[i] + g1 * dU[i + 1]
            q = q / np.linalg.norm(q)
            p = h0 * P[i] + h1 * P[i + 1] + g0 * dP[i] + g1 * dP[i + 1] - nw * y
            vr = (p + _rot(q[None], _rot((q_ * [1, -1, -1, -1])[None], x - p_)) - x) / dt
            if vr_ is not None:
                dv = vr - vr_
                g = np.sqrt((dv * dv).sum(1))
                v[loose] += (dv * np.maximum(0, 1 - most / np.maximum(g, 1e-9))[:, None])[loose]
            vr_, p_, q_ = vr, p, q
            F = body.forces(x, v)
            Fc, Ft, tot = wall.contact(x[shell], v[shell], r)
            F[shell] += Fc
            F[:, 2] -= body.m * 9.81
            peak = max(peak, tot)
            v = v + dt * F / body.m[:, None]
            v *= 1 - 2.0 * dt
            xn = x + dt * v
            c = p + _rot(q[None], body.X0[core])
            v[core] = (c - x[core]) / dt
            xn[core] = c
            x = xn
            wall.step(Ft, dt)
            push = float(F[core] @ nw @ np.ones(core.sum())) if nw.any() else 0.0      # what reaches the cockpit
            if tot > 0:
                met, apart = True, 0.0
            else:
                apart += dt
            if met and into[i] + dy <= 0:
                touch = False
            if touch and apart < (.05 if met else .25):
                ddy = -a_rep[i] - max(0.0, push) / body.mass
            elif y or dy:
                ddy = float(np.clip(-90 * y - 17 * dy, -120, 120))
            else:
                ddy = 0.0
            dy += ddy * dt
            y = float(np.clip(y + dy * dt, -.5, 1.5))
            if hz and (s + 1) % each == 0:
                note(p, q)
        body.local = _rot((q * [1, -1, -1, -1])[None], x - p)
        out_c.append(body.local - body.X0)
        out_w.append(wall.moved().copy())
        out_y.append(y)
        out_f.append(peak)
        if met and apart > .25 and abs(y) < .01:
            break
    C = np.array(out_c)                                          # what tore loose altogether doesn't drag the skin along with it
    m = np.linalg.norm(C, axis=2, keepdims=True)
    C *= np.where(m > .45, (.45 + .25 * np.tanh((m - .45) / .4)) / np.maximum(m, 1e-6), 1)
    if hz:
        for k in ("p", "q"):
            fine[k] = np.array(fine[k], float)
        if isinstance(wall, Car2):
            fine["wall"] = tuple(np.array(z, float) for z in zip(*fine["wall"]))
        else:
            fine["wall"] = np.array(fine["wall"], float)
    return dict(fine=fine if hz else None, car=C, wall=np.array(out_w), back=np.array(out_y), force=np.array(out_f), frames=np.arange(f0, f0 + len(out_c)))


def modes(D, most=7, err=.004):
    """D: frames x points x 3 -> [(weight per frame, shape)] that add up to it within `err` metres"""
    n = len(D)
    A = D.reshape(n, -1)
    if np.abs(A).max() < 1e-4:
        return []
    g = A @ A.T
    w, U = np.linalg.eigh(g)
    out = []
    R = A.copy()
    for k in np.argsort(-w)[:most]:
        u = U[:, k]
        s = u @ A
        out.append((u * np.abs(s).max(), (s / np.abs(s).max()).reshape(-1, 3)))
        R = R - np.outer(u, s)
        if np.abs(R).max() < err:
            break
    return out


def _filled(body):
    """what every place of the grid gets from the masses (places x masses): empty ones take their neighbours'"""
    G = getattr(body, "_fill", None)
    if G is None:
        n = len(body.I)
        g = np.zeros((*body.n, n), np.float32)
        g[(*body.I.T, np.arange(n))] = 1
        have = np.zeros(tuple(body.n), bool)
        have[tuple(body.I.T)] = True
        for _ in range(4):
            if have.all():
                break
            s, c = np.zeros_like(g), np.zeros(have.shape, np.float32)
            for ax in range(3):
                for d in (-1, 1):
                    m = np.roll(have, d, ax)
                    sl = [slice(None)] * 3
                    sl[ax] = 0 if d == 1 else -1
                    m[tuple(sl)] = False
                    s += np.where(m[..., None], np.roll(g, d, ax), 0)
                    c += m
            new = ~have & (c > 0)
            g[new] = s[new] / c[new][:, None]
            have |= new
        G = body._fill = g.reshape(-1, n)
    return G


_AT = {}


def _shares(body, p):
    """the eight places of the grid round each p, and how much of each it takes"""
    p = np.ascontiguousarray(p)
    key = (id(body), p.shape, p.dtype.char, zlib.adler32(p))
    got = _AT.pop(key, None)
    if got is None:
        q = np.clip((p - body.lo) / body.h - .5, 0, body.n - 1.0001)
        i = np.minimum(q.astype(int), body.n - 2)
        f = q - i
        f = f * f * (3 - 2 * f) * .5 + f * .5
        e = np.array([[c >> 2, c >> 1 & 1, c & 1] for c in range(8)])
        at = (i[:, None] + e) @ [body.n[1] * body.n[2], body.n[2], 1]
        w = np.where(e, f[:, None], 1 - f[:, None]).prod(2)
        got = at.T.astype(np.int32), w.T.astype(np.float32)
        while len(_AT) > 6:
            _AT.pop(next(iter(_AT)))
    _AT[key] = got
    return got


def spread(body, D, p):
    """displacements D (masses x 3) at any places p of the car's skin: smooth between the masses"""
    if not len(p):
        return np.zeros((0, 3))
    C = _filled(body) @ np.asarray(D, np.float32)
    at, w = _shares(body, p)
    out = np.zeros((len(p), 3), np.float32)
    for a, b in zip(at, w):
        out += C[a] * b[:, None]
    return out.astype(np.float64)
