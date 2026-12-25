"""wheelcrash.py: a wheel that's in the way of a crash. The tyre is squashed first, then the rim bends flat on that side and cracks, and
what holds the wheel gives: it's shoved back, turned and leant over. Worked out against the same wall as everything else (soft.py)."""
import math
import numpy as np
import soft


def reach(wall, F, pts, i):
    """how deep places pts (car's axes) are in what was hit at sample i, and which way is out: (depth, normal) each"""
    q, p = F["q"][i], F["p"][i]
    inv = q * [1, -1, -1, -1]
    n, dep = np.zeros((len(pts), 3)), np.zeros(len(pts))
    w = F["wall"]
    if isinstance(wall, soft.Tyres):
        Y = soft._rot(inv[None], w[i] - p)
        near = np.linalg.norm(Y[:, :2] - pts[:, :2].mean(0), axis=1) < 1.2
        Y = Y[near]
        if len(Y):
            d = pts[:, None, :2] - Y[None, :, :2]
            r = np.linalg.norm(d, axis=2)
            e = np.where(np.abs(pts[:, None, 2] - Y[None, :, 2]) < .20, .30 - r, -1)
            j = e.argmax(1)
            k = np.arange(len(pts))
            dep = np.maximum(0, e[k, j])
            n[:, :2] = d[k, j] / np.maximum(r[k, j], 1e-6)[:, None]
            dep *= .55                                           # (a stack of tyres gives as much as the wheel's own)
    elif isinstance(wall, soft.Rail):
        x = p + soft._rot(q[None], pts)
        s = (x[:, :2] - wall.at[:2]) @ wall.t1[:2]
        u = np.interp(s, wall.s, w[i])
        d = -((x[:, :2] - wall.at[:2]) @ wall.nw[:2]) - u
        ok = (s > wall.s[0]) & (s < wall.s[-1]) & (np.abs(x[:, 2] - wall.zmid) < wall.half)
        dep = np.where(ok, np.maximum(0, d), 0)
        n[:] = soft._rot(inv[None], (wall.nw * [1, 1, 0])[None])[0]
    else:
        c, r = w[0][i], w[1][i]
        x = p + soft._rot(q[None], pts)
        l = soft._rot((r * [1, -1, -1, -1])[None], x - c)
        e = np.stack([.95 - np.abs(l[:, 0]), 2.30 - np.abs(l[:, 1])], 1)
        ok = (e > 0).all(1)
        a = e.argmin(1)
        k = np.arange(len(pts))
        dep = np.where(ok, np.minimum(e[k, a], .5), 0)
        m = np.zeros((len(pts), 3))
        m[k, a] = np.sign(l[k, a])
        n = soft._rot(inv[None], soft._rot(r[None], m))
    return dep, n


def work_out(wall, F, wheels, room=None):
    """wheels: [(middle, radius, half its width)], room: how far each can go towards the car's middle before it's hard up against the
    cockpit. Returns for each: dict(u: samples x 3 how far it's been shoved, yaw, lean: samples (rad),
    tyre: samples, how far the tyre is pressed in, rim: samples, how far the rim is bent in, way: which way to what hit it)"""
    ns = len(F["p"])
    an = np.arange(20) * 2 * math.pi / 20
    out = []
    for w_, (c0, R, hw) in enumerate(wheels):
        c0 = np.asarray(c0, float)
        most, sy = .30 if room is None else float(room[w_]), -1.0 if c0[1] > 0 else 1.0
        sgn = 1.0 if c0[0] > 0 else -1.0
        ring = np.concatenate([np.c_[np.full(20, x), R * np.cos(an), R * np.sin(an)] for x in (-hw * .92, 0, hw * .92)])
        ring = ring[ring[:, 2] > -R * .75]
        S = dict(u=np.zeros((ns, 3)), yaw=np.zeros(ns), lean=np.zeros(ns), tyre=np.zeros(ns), rim=np.zeros(ns), way=np.array([0.0, -1, 0]), R=R, hw=hw, c=c0)
        u, yaw, lean, rim, worst = np.zeros(3), 0.0, 0.0, 0.0, 0.0
        for i in range(ns):
            co, si = math.cos(yaw), math.sin(yaw)
            pts = ring @ np.array([[co, si, 0], [-si, co, 0], [0, 0, 1]]) + c0 + u
            dep, n = reach(wall, F, pts, i)
            dep = np.maximum(0, dep - rim)
            k = int(dep.argmax())
            give = .075                                          # the tyre takes this much
            if dep[k] > 0:
                on = dep > dep[k] - .03
                nn = (n[on] * dep[on][:, None]).sum(0)
                nn[2] = 0
                nn /= max(1e-9, np.linalg.norm(nn))
                more = dep[k] - give
                if more > 0:
                    b = min(.45 * more, max(0.0, .085 - rim))    # the rim bends in, the rest of it is the links that go
                    v = nn * (more - b)
                    past = max(0.0, (u[1] + v[1]) * sy - most)   # nowhere left to go: it's crushed between the two, and squeezed out
                    if past > 0:
                        v[1] -= past * sy
                        b += min(.60 * past, max(0.0, .15 - rim - b))
                        v[0] += sgn * min(.25 * past, .01)
                    rim += b
                    u = u + v
                    u[0] = sgn * float(np.clip(u[0] * sgn, -.06, .14))      # its hub and the frame's leg are right behind it
                    at = (pts[on] * dep[on][:, None]).sum(0) / dep[on].sum() - (c0 + u)
                    yaw += float(np.clip((at[0] * nn[1] - at[1] * nn[0]) * (more - b) * 7.0, -.06, .06))
                    lean += float(np.clip((more - b) * 1.5, 0, .05))
                    if dep[k] > worst:
                        worst, S["way"] = dep[k], -nn
                S["tyre"][i] = min(dep[k], give + .02)
            m = np.linalg.norm(u)
            if m > .30:
                u *= .30 / m
            yaw, lean = float(np.clip(yaw, -.75, .75)), float(np.clip(lean, 0, .40))
            S["u"][i], S["yaw"][i], S["lean"][i], S["rim"][i] = u, yaw, lean, rim
        S["lean"] *= sgn
        S["hit"] = worst > 0
        S["tyre_most"] = float(S["tyre"].max())
        out.append(S)
    return out


def outside(q, p, W):
    """keeps places out of a wheel. q: where they'd be, p: where they started (car's axes), W: (its middle to start with, its radius, half
    its width, how far it's been shoved, yaw, lean, how far it's bent in, which way what hit it lies). Returns q, moved where need be."""
    c0, R, hw, u, yaw, lean, deep, way = W
    x = q - c0 - u
    near = np.flatnonzero((np.abs(x) < R + .10).all(1))
    if not len(near):
        return q
    cy, sy, cl, sl = math.cos(yaw), math.sin(yaw), math.cos(lean), math.sin(lean)
    A = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cl, 0, sl], [0, 1, 0], [-sl, 0, cl]])
    l, o = x[near] @ A, p[near] - c0                              # in the wheel's own axes, now and to start with
    ro, r = np.hypot(o[:, 1], o[:, 2]), np.hypot(l[:, 1], l[:, 2])
    s = 1.0 if c0[0] > 0 else -1.0
    H, Rr = hw + .008, R + .006
    d = way @ A
    d = d / max(1e-6, np.hypot(d[1], d[2]))
    a = l[:, 1] * d[1] + l[:, 2] * d[2]
    lim = np.where(a > 0, np.minimum(Rr, (Rr - deep) * r / np.maximum(a, 1e-6)), Rr)      # its flat side
    H = H + .75 * deep * np.clip((a / R - .20) / .55, 0, 1)       # (it bulges there)
    in_ = (np.abs(l[:, 0]) < H) & (r < lim)
    was = (np.abs(o[:, 0]) < hw) & (ro < R)                       # brakes, hub: they belong in there
    go = in_ & ~was
    if not go.any():
        return q
    side = go & (ro < R * .97) & (np.abs(o[:, 0]) >= hw)          # from beside it: stays on that side
    # from round it: outwards, the way it lay
    k = go & ~side
    e = np.stack([l[:, 1], l[:, 2]], 1) / np.maximum(r, 1e-6)[:, None]
    e0 = np.stack([o[:, 1], o[:, 2]], 1) / np.maximum(ro, 1e-6)[:, None]
    w = np.clip((r / R - .35) / .4, 0, 1)[:, None]
    e = e * w + e0 * (1 - w)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)
    pr, px = lim - r, H - np.abs(l[:, 0])
    out_ = k & (px < pr) & (l[:, 0] * s > hw * .35)               # nearer to its outer face: over that
    k &= ~out_
    a = e[:, 0] * d[1] + e[:, 1] * d[2]
    lim = np.where(a > 0, np.minimum(Rr, (Rr - deep) / np.maximum(a, 1e-6)), Rr)
    l[k, 1:] = e[k] * lim[k, None]
    l[side, 0] = np.sign(o[side, 0]) * H[side]
    l[out_, 0] = s * H[out_]
    q = q.copy()
    q[near] = np.where(go[:, None], l @ A.T + c0 + u, q[near])
    return q


def flatten(v, axis, d, R, deep, seed=1, rim=True):
    """v: points of a rim (or tyre) round its own middle, axis: which coordinate it turns about, d: unit way (in the wheel's plane) to what
    hit it, R: its radius, deep: how far that side is bent in. Returns how far each point moves."""
    rng = np.random.default_rng(seed)
    a = np.zeros(3)
    a[axis] = 1
    d = np.asarray(d, float) - a * np.dot(d, a)
    d /= max(1e-9, np.linalg.norm(d))
    t = np.cross(a, d)
    x, y, z = v @ d, v @ t, v @ a
    r = np.hypot(x, y)
    ph = rng.uniform(0, 6.28, 6)
    lim = R - deep * (1 + .18 * np.sin(y / R * 9 + ph[0]) + .10 * np.sin(y / R * 21 + ph[1]) + .12 * np.sin(z * 30 + ph[2]))
    over = np.maximum(0, x - lim)
    out = -over[:, None] * d
    # what's behind it folds: spokes there bow out sideways, the barrel is pushed to one side
    zone = np.clip((x - R * .25) / (R * .75), 0, 1) ** 1.4 * np.clip(1 - np.abs(y) / (R * .85), 0, 1)
    side = math.copysign(1.0, math.sin(ph[3]) or 1)
    bow = deep * .75 * zone * np.sin(np.clip(r / R, 0, 1) * math.pi)
    out += (side * bow)[:, None] * a
    out += (over * .55 * np.sign(z) * (1 if rim else 1.4) * (.7 + .3 * np.sin(y * 22 + ph[4])))[:, None] * a      # squeezed out to both sides
    out += (np.clip(over / max(deep, 1e-6), 0, 1) * np.sign(y) * np.abs(y) / R * deep * .35)[:, None] * t
    # the whole rim goes a little oval
    out += (deep * .10 * (np.abs(y) / R) ** 2 * np.sign(y) * np.clip(r / R, 0, 1))[:, None] * t
    return out


def crack(o, v, axis, d, R, deep, seed=2):
    """the bent side of a rim breaks: bits of its lip and one or two spokes come away (returns the faces that go)"""
    me = o.data
    a = np.zeros(3)
    a[axis] = 1
    d = np.asarray(d, float) - a * np.dot(d, a)
    d /= max(1e-9, np.linalg.norm(d))
    t = np.cross(a, d)
    n = len(me.polygons)
    c = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("center", c)
    c = c.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    an = np.arctan2(c @ t, c @ d)
    r = np.hypot(c @ t, c @ d)
    z = c @ a
    half = math.acos(np.clip(1 - deep / R, -1, 1))
    gone = np.zeros(n, bool)
    for k in range(3):
        a0, w = rng.uniform(-.8, .8) * half, rng.uniform(.10, .22) * (1 + 6 * deep)
        s = rng.choice([-1, 1])
        ragged = .035 * np.sin(an * 60 + k) + .02 * np.sin(an * 133)
        gone |= (np.abs(an - a0) < w + ragged) & (r > R * (.80 + .05 * np.sin(an * 40 + k))) & (z * s > rng.uniform(-.02, .04))
    return np.flatnonzero(gone)
