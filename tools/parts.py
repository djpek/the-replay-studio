"""parts.py: bodywork that's carried about has weight and gives: it sags between the hands that hold it, bends and twists when it's moved,
its sides are pulled apart to get it over the wheels, it rocks when it's put down, and it doesn't go through the wheels or the ground."""
import math
import numpy as np
import performer as pf

G = 9.81


def corners(P, n=220, seed=4):
    """the outermost points of a piece: what touches the ground first"""
    rng = np.random.default_rng(int(seed) % 2**32)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d = np.concatenate([d, [[0, 0, -1.0]], np.c_[np.stack([np.cos(np.linspace(0, 6.2, 40)), np.sin(np.linspace(0, 6.2, 40))], 1) * .35, -np.ones(40)]])
    P = np.asarray(P, float)
    if len(P) > 40000:
        P = P[:: len(P) // 40000 + 1]
    return P[np.unique((P @ d.T).argmax(0))]


def grounded(X, R, H, floor=.004):
    """X lifted where the piece would go into the ground. X: K x 3 (where its own zero is), R: its turn, H: its corners"""
    z = X[:, 2:3] + np.einsum("kj,nj->kn", R[:, 2, :], H)
    up = np.maximum(0, floor - z.min(1))
    out = X.copy()
    out[:, 2] += up
    return out


def over_wheels(D, P, wheels, R, e, most=.80):
    """How a nose or a tail goes past the wheels: D (its way off the car, K x 3), P its points, wheels [(x, y, z)] as they hang.
    What's behind the wheel has to go over it: the way is lifted there."""
    u = np.arange(0, 1.61, .02)
    need = np.zeros(len(u))
    r = R + .018
    for x, y, z in wheels:
        q = P[(np.abs(P[:, 0] - x) < .155) & (np.abs(P[:, 1] - y) < 1.9)]
        if len(q) > 6000:
            q = q[:: len(q) // 6000 + 1]
        for i, v in enumerate(u):
            d = q[:, 1] + e * v - y
            k = np.abs(d) < r
            if k.sum() > 3:
                h = z + np.sqrt(r * r - d[k] ** 2) - q[k, 2]
                h = h[h < most]                                  # (what hangs under the wheel's middle was never over it)
                if len(h) > 3:
                    need[i] = max(need[i], float(np.partition(h, -3)[-3]))
    k = np.hanning(9)[1:-1]
    need = np.maximum(need, np.convolve(np.pad(need, 3, "edge"), k / k.sum(), "valid"))
    need[0] = 0.0
    out = D.copy()
    want = np.interp(np.clip(D[:, 1] * e, 0, 1.6), u, need, right=0.0) * (np.abs(D[:, 0]) < .5)
    k = np.hanning(11)[1:-1]
    a = len(k) // 2
    wide = np.max(np.stack([np.roll(want, s) for s in range(-a, a + 1)]), 0)
    want = np.maximum(want, np.convolve(np.pad(wide, a, "edge"), k / k.sum(), "valid"))
    out[:, 2] = np.maximum(out[:, 2], want)
    k = np.hanning(7)[1:-1]
    a = len(k) // 2
    out[:, 2] = np.maximum(np.convolve(np.pad(out[:, 2], a, "edge"), k / k.sum(), "valid"), np.minimum(out[:, 2], want))
    return out, float(need.max())


def rock(t, at, tilt, hz=3.0, die=6.5, first=.38):
    """the angle of something that's put down on one side first: it comes down on its other side and clatters to rest"""
    x = np.clip(t - at, 0, None)
    return np.where(t < at, tilt * pf.ease(t, at - first, at - .06), tilt * np.abs(np.cos(2 * math.pi * hz * x)) * np.exp(-die * x) * (x < 1.2))


def turned(X, R, mid, ax=None, ay=None):
    """X, R with a bit more turn about the piece's own middle: ax about its axis across, ay about the one along"""
    K = len(X)
    c, s, o, i = np.cos(ax), np.sin(ax), np.zeros(K), np.ones(K)
    A = np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)
    c, s = np.cos(ay), np.sin(ay)
    B = np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)
    R2 = R @ A @ B
    return X + np.einsum("kij,j->ki", R - R2, np.asarray(mid, float)), R2


class Flex:
    """How a carried piece bends. t: the times; X, R: its way; held: 0..1 when it hangs in their hands by its sides; mid, hw, L: the middle,
    half its width and its length (its own axes); hz: how fast it swings; pulls: [(from, to, how far its sides are pulled apart (m))];
    knocks: [(when, how hard (m/s))] when something hits it; upright: it's held on its edge"""
    NAMES = ("sag", "droop", "twist", "open")
    FULL = .10                                                   # (a key at 1 is this many metres)

    def __init__(self, t, X, R, held, mid, hw, L, zlow, high, hz=3.6, pulls=(), knocks=(), amount=1.0, seed=0):
        self.t, self.mid, self.hw, self.L, self.zlow, self.high = t, np.asarray(mid, float), hw, L, zlow, max(.05, high)
        dt = float(np.median(np.diff(t)))
        c = X + np.einsum("kij,j->ki", R, self.mid)
        k = np.hanning(max(3, int(.10 / dt) | 1) + 2)[1:-1]
        n = len(k) // 2
        c = np.stack([np.convolve(np.pad(c[:, j], n, "edge"), k / k.sum(), "valid") for j in range(3)], 1)
        a = np.gradient(np.gradient(c, dt, axis=0), dt, axis=0)
        a = np.clip(a, -14, 14)
        moving = np.clip(np.linalg.norm(np.gradient(c, dt, axis=0), axis=1) / 1.2, 0, 1)
        a[:, 2] += moving * 2.6 * np.sin(2 * math.pi * 1.95 * t + seed)        # (their steps)
        f = np.einsum("kji,kj->ki", R, a + np.outer(held, [0, 0, G]))          # what it feels, in its own axes
        w = np.einsum("kji,kjl->kil", R[:-1], R[1:])                           # how it turns
        w = np.r_[np.stack([w[:, 2, 1] - w[:, 1, 2], w[:, 0, 2] - w[:, 2, 0]], 1) / 2 / dt, np.zeros((1, 2))]
        w = np.clip(np.gradient(w, dt, axis=0), -30, 30)
        pull = np.zeros(len(t))
        for u0, u1, h in pulls:
            pull = np.maximum(pull, h * pf.ease(t, u0, u0 + .16) * (1 - pf.ease(t, u1 - .05, u1 + .02)))
        hit = np.zeros(len(t))
        for at, v in knocks:
            i = int(np.searchsorted(t, at))
            if 0 <= i < len(t):
                hit[i] += v / dt
        lat = f[:, 0] * .55 + w[:, 1] * hw * .5 + f[:, 1] * .20 * math.cos(seed)
        self.q = np.stack([self._swing(-f[:, 2] - hit, hz, .085, dt), self._swing(-f[:, 2] * .8 - hit * 1.3, hz * 1.22, .10, dt),
                           self._swing(lat + hit * .8 + pull * 0, hz * .92, .08, dt) * .9, self._swing(pull * (2 * math.pi * hz * 1.35) ** 2 + f[:, 0] * .10, hz * 1.35, .13, dt)], 1) * amount
        self.q = np.clip(self.q, -.085, .085)

    @staticmethod
    def _swing(f, hz, damp, dt):
        w = 2 * math.pi * hz
        q, v, out = f[0] / w ** 2, 0.0, np.empty(len(f))
        m = max(1, int(math.ceil(dt / .006)))
        h = dt / m
        for i in range(len(f)):
            for _ in range(m):
                v += h * (f[i] - w * w * q - 2 * damp * w * v)
                q += h * v
            out[i] = q
        return out

    def bend(self, p):
        """how far each place p (its own axes) goes when each of the four is full on: 4 x N x 3"""
        u = np.clip((p[:, 0] - self.mid[0]) / self.hw, -1.15, 1.15)
        v = np.clip((p[:, 1] - self.mid[1]) / (self.L / 2), -1.3, 1.3)
        low = np.clip(1 - (p[:, 2] - self.zlow) / self.high, 0, 1)
        o = np.zeros_like(u)
        S = np.stack([np.stack([o, o, 1 - u * u], 1), np.stack([o, o, v * v], 1), np.stack([-u * v * .10, o, u * v], 1),
                      np.stack([np.sign(u) * u * u * (.35 + .65 * low), o, .12 * u * u], 1)])
        return S * self.FULL

    def put_on(self, o, m, animate, t0, fps, n):
        """the four as shape keys of a mesh o that's m in the piece's axes"""
        me = o.data
        if me.users > 1:
            me = o.data = me.copy()
        if me.shape_keys:
            return
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        D = self.bend(co @ m[:3, :3].T + m[:3, 3])
        iv = np.linalg.inv(m[:3, :3]).T
        o.shape_key_add(name="Basis", from_mix=False)
        fr = np.arange(1, n + 1, dtype=np.float32)
        x = t0 + np.arange(n) / fps
        for j, name in enumerate(self.NAMES):
            val = np.interp(x, self.t, self.q[:, j]) / self.FULL
            if np.abs(val).max() < .01:
                continue
            sk = o.shape_key_add(name=name, from_mix=False)
            sk.data.foreach_set("co", (co + D[j] @ iv).astype(np.float32).ravel())
            sk.slider_min, sk.slider_max = -1.0, 1.0
            animate(me.shape_keys, f'key_blocks["{name}"].value', [val.tolist()], fr)

    def at(self, p):
        """how far a place on it has moved at every time: K x 3 (its own axes): for the hands that hold it"""
        return np.einsum("kj,ji->ki", self.q / self.FULL, self.bend(np.asarray(p, float)[None])[:, 0])


def gap(c0, a0, c1, a1, hw, hl):
    """how far apart two pieces are on the ground plan (rectangles 2 hw x 2 hl, turned by a0, a1); below 0: they'd be in each other"""
    ax = [np.array([math.cos(a), math.sin(a)]) for a in (a0, a1)]
    ay = [np.array([-v[1], v[0]]) for v in ax]
    d = np.asarray(c1)[:2] - np.asarray(c0)[:2]
    return max(abs(d @ n) - sum(hw * abs(ax[i] @ n) + hl * abs(ay[i] @ n) for i in (0, 1)) for n in (*ax, *ay))
