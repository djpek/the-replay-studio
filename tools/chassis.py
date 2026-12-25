"""chassis.py: what a race car is built round, as parts you can see: soft.frame says where the strong bits are for the crash, this draws them.
A GT3: carbon tub with its sills and bulkheads, a frame of box legs front and rear with crash cans and a crash beam, wishbones, uprights
and coil-overs, engine and gearbox. A prototype: narrow tub, nose box, engine and gearbox carrying the rear wheels, crash box behind.
In the car's axes (x to its left, y backwards, z up)."""
import math
import re
import numpy as np
import soft
import under

EYE = np.eye(3)
LR = {1: "left", -1: "right"}


class Parts(under.Kit):
    """a Kit that knows which part everything belongs to, so each can be an object of its own"""

    def __init__(self, seed):
        super().__init__(seed)
        self.names, self.pid, self.now, self.block = [], [], "Frame", []

    def part(self, name):
        self.now = name

    def add(self, v, f, m, uv=None):
        n = len(self.v)
        super().add(v, f, m, uv)
        self.block += [self.now] * (len(self.v) - n)
        if self.now not in self.names:
            self.names.append(self.now)
        self.pid += [self.names.index(self.now)] * len(f)

    def objects(self, coll, M, pre=""):
        """one object for every part, its middle as its origin"""
        import bpy
        from mathutils import Matrix
        V, pid, mi = np.concatenate(self.v), np.array(self.pid), np.array(self.m)
        out = []
        for k, name in enumerate(self.names):
            fs = np.flatnonzero(pid == k)
            use = np.unique(np.concatenate([self.f[i] for i in fs]))
            new = -np.ones(len(V), int)
            new[use] = np.arange(len(use))
            p = V[use]
            mid = (p.min(0) + p.max(0)) / 2
            me = bpy.data.meshes.new(pre + name)
            me.from_pydata((p - mid).tolist(), [], [tuple(int(new[j]) for j in self.f[i]) for i in fs])
            ms = sorted(set(mi[fs].tolist()))
            for j in ms:
                me.materials.append(self.mats[j])
            me.polygons.foreach_set("material_index", np.searchsorted(ms, mi[fs]).astype(np.int32))
            me.polygons.foreach_set("use_smooth", np.ones(len(fs), bool))
            me.set_sharp_from_angle(angle=math.radians(35))
            o = bpy.data.objects.new(pre + name, me)
            coll.objects.link(o)
            T = np.eye(4)
            T[:3, 3] = mid
            o.matrix_world = Matrix((np.asarray(M) @ T).tolist())
            out.append(o)
        return out


def _leg(B, P, w, h, m, cap=True):
    """a box section along P: [(x, y, z, size)]"""
    P = np.array(P, float)
    v, n = [], len(P)
    r = .16                                                      # its corners are rounded
    c = np.array([(1, 1 - r), (1 - r, 1), (-1 + r, 1), (-1, 1 - r), (-1, -1 + r), (-1 + r, -1), (1 - r, -1), (1, -1 + r)])
    T = np.gradient(P[:, :3], axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    X = np.cross(T, [0, 0, 1.0])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Z = np.cross(X, T)
    for i in range(n):
        k = P[i, 3]
        v.append(P[i, :3] + c[:, :1] * X[i] * w / 2 * k + c[:, 1:] * Z[i] * h / 2 * k)
    k = len(c)
    f = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
    if cap:
        f += [tuple(range(k - 1, -1, -1)), tuple(range((n - 1) * k, n * k))]
    B.add(np.concatenate(v), f, m)


FIT = [None]                                                    # the bodywork everything has to stay inside of


class Fit:
    """parts: [(points in the car's axes, triangles)] of the bodywork and its windows"""

    def __init__(self, parts):
        from mathutils.bvhtree import BVHTree
        n = np.cumsum([0] + [len(p) for p, _t in parts])
        self.t = BVHTree.FromPolygons(np.concatenate([p for p, _t in parts]).tolist(), np.concatenate([t + a for (_p, t), a in zip(parts, n)]).tolist(), all_triangles=True)

    def top(self, x, y):
        h = self.t.ray_cast((x, y, 3.0), (0, 0, -1), 3)
        return h[0][2] if h[0] is not None else 9.0

    def side(self, s, y, z):
        h = self.t.ray_cast((s * 3.0, y, z), (-s, 0, 0), 3)
        return abs(h[0][0]) if h[0] is not None and h[0][0] * s > .25 else 9.0

    def inside(self, p, m):
        """p moved until it's at least m below and behind the skin"""
        x, y, z = p
        s = 1 if x > 0 else -1
        for _ in range(4):
            q = min(self.top(x + dx, y + dy) for dx, dy in ((0, 0), (s * m * .7, 0), (0, m), (0, -m)))
            over = z - (q - m)
            w = abs(x) - (min(self.side(s, y, z + dz) for dz in (0, m * .7)) - m)
            if over <= 1e-4 and w <= 1e-4:
                break
            if over > 0 and (w <= 0 or over < w * 1.3):          # the shorter way in
                z -= over
            elif w > 0:
                x -= s * w
        return np.array([x, y, z])


def _fill(P, step=.05, m=0.0):
    P = np.array(P, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))]
    u = np.linspace(0, t[-1], max(3, int(t[-1] / step)))
    Q = np.stack([np.interp(u, t, P[:, k]) for k in range(P.shape[1])], 1)
    if m and FIT[0] is not None:
        for q in Q:
            q[:3] = FIT[0].inside(q[:3], m)
        if len(Q) > 4:                                           # (a rail runs smoothly)
            for _ in range(3):
                Q[1:-1, :3] = np.minimum(1, 1) * (Q[:-2, :3] + 2 * Q[1:-1, :3] + Q[2:, :3]) / 4
            for q in Q:
                q[:3] = FIT[0].inside(q[:3], m * .8)
    return Q


def _can(B, x, y0, y1, z, w0, w1, m):
    """a crash can: a tapering box with beads it folds at"""
    d = 1 if y1 > y0 else -1
    n = 13
    S = [(x, y0 + (y1 - y0) * i / (n - 1), z, (w0 + (w1 - w0) * i / (n - 1)) * (1 if i % 3 else .90)) for i in range(n)]
    _leg(B, S, 1.0, 1.15, m)
    B.slab((x, y0, z), (w0 * 1.35, .010, w0 * 1.5), EYE, B.steel)
    for a in (-1, 1):
        for b in (-1, 1):
            B.bar((x + a * w0 * .55, y0 - d * .008, z + b * w0 * .62), (x + a * w0 * .55, y0 + d * .012, z + b * w0 * .62), .007, B.steel, 6)


def _corner(B, hub, xi, front, R):
    """one wheel's wishbones, upright, coil-over, drive shaft or track rod"""
    s = 1 if hub[0] > 0 else -1
    x, y, z = abs(hub[0]) - .115, hub[1], hub[2]
    up, lo = np.array([s * (x - .045), y + .012, z + .125]), np.array([s * (x - .01), y - .010, z - .125])
    at = ("front " if front else "rear ") + LR[s]
    B.part("Upright " + at)
    B.slab((s * (x - .02), y, z), (.045, .13, .23), EYE, B.alu)
    B.bar((s * (x - .06), y, z), (s * (x + .055), y, z), .052, B.steel, 22)
    for p in (up, lo):
        B.bar(p - [0, 0, .022], p + [0, 0, .022], .016, B.steel, 12)
    for p, zi, dy, r in ((up, z + .10, (-.15, .15), .0125), (lo, z - .10, (-.19, .19), .0155)):
        B.part(("Upper" if p is up else "Lower") + " wishbone " + at)
        for d in dy:
            q = np.array([s * xi, y + d, zi])
            B.rod(np.linspace(p, q, 7), r, B.steel, 10, 1.7)
            B.bar(q - [0, .020, 0], q + [0, .020, 0], .017, B.alu, 12)
            B.slab(q - [s * .022, 0, 0], (.03, .055, .05), EYE, B.steel)
    a = lo * .70 + np.array([s * xi, y, z - .10]) * .30 + [0, 0, .02]
    B.part("Coil-over " + at)
    B.coilover(a, (s * (xi + .02), y + (.02 if front else -.02), z + .32), .033)
    B.part(("Track rod " if front else "Drive shaft ") + at)
    if front:
        B.rod(np.linspace((s * (x - .02), y - .10, z - .03), (s * xi * .82, y - .115, z - .035), 7), .009, B.steel, 8)      # track rod
    else:
        B.bar((s * (x - .06), y, z), (s * .17, y, z + .02), .015, B.steel, 14)                                         # drive shaft
        for q in (x - .10, .20):
            B.ribbed([(s * q, y, z + .004), (s * (q + .035), y, z + .004), (s * (q + .07), y, z + .004)], .040)


def _engine(B, y0, y1, z, wide=1.0, turbo=True):
    """a V engine lying lengthways: block, heads, plenum, belts, exhausts"""
    L = y1 - y0
    B.part("Engine")
    B.loft([(y0, z - .05, .30 * wide, .26), (y0 + .03, z - .05, .36 * wide, .32), (y1 - .03, z - .05, .36 * wide, .32), (y1, z - .05, .30 * wide, .26)], B.cast)
    B.slab((0, (y0 + y1) / 2, z - .225), (.30 * wide, L * .92, .05), EYE, B.alu)
    a = .72
    for s in (-1, 1):
        R = np.array([[math.cos(a), 0, s * math.sin(a)], [0, 1, 0], [-s * math.sin(a), 0, math.cos(a)]])
        c = np.array([s * .165 * wide, (y0 + y1) / 2, z + .13])
        B.slab(c, (.17, L * .94, .15), R, B.alu)
        B.slab(c + R @ [0, 0, .095], (.15, L * .90, .045), R, B.blk)
        for q in np.linspace(y0 + .09, y1 - .09, 4):
            B.bar(np.array([s * .165 * wide, q, z + .13]) + R @ [0, 0, .11], np.array([s * .165 * wide, q, z + .13]) + R @ [0, 0, .135], .017, B.red, 10)
            B.tube([(s * .25 * wide, q, z + .05), (s * .34 * wide, q + .02, z + .01), (s * .36 * wide, y1 - .10, z - .02)], .019, B.bronze, 10)
        if turbo:
            t = np.array([s * .37 * wide, y1 - .06, z + .01])
            B.bar(t - [0, .05, 0], t + [0, .03, 0], .068, B.bronze, 20)
            B.bar(t + [0, .03, 0], t + [0, .085, 0], .060, B.alu, 20)
            B.tube([t + [0, .08, 0], t + [-s * .02, .15, .06], (s * .20, y1 - .02, z + .24), (s * .06, y1 - .10, z + .27)], .030, B.rub, 12)
    B.loft([(y0 + .07, z + .24, .13, .07), (y0 + .10, z + .245, .18, .10), (y1 - .10, z + .245, .18, .10), (y1 - .07, z + .24, .13, .07)], B.cf)
    for x, h, r in ((0, -.10, .075), (.11, .06, .045), (-.12, .04, .040), (.02, .13, .035)):
        B.bar((x, y0 - .035, z + h), (x, y0 - .008, z + h), r, B.steel, 20)


def _gearbox(B, y0, y1, z, w=.30):
    B.part("Gearbox")
    B.loft([(y0, z, w * 1.15, .40), (y0 + .05, z, w * 1.1, .38), (y0 + (y1 - y0) * .55, z - .01, w * .86, .31), (y1 - .04, z - .02, w * .70, .26), (y1, z - .02, w * .60, .22)], B.cast)
    for q in np.linspace(y0 + .06, y1 - .08, 5):
        k = 1.16 - .5 * (q - y0) / (y1 - y0)
        B.slab((0, q, z - .005), (w * k, .010, .39 * k * .92), EYE, B.cast)


def _surface(B, S, m, thick=.012):
    """a sheet through rows of points (rows x points x 3), with some thickness"""
    S = np.array(S, float)
    a, b = S.shape[:2]
    n = np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    v = np.concatenate([(S + n * thick / 2).reshape(-1, 3), (S - n * thick / 2).reshape(-1, 3)])
    k = a * b
    f = []
    for i in range(a - 1):
        for j in range(b - 1):
            q = (i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j)
            f += [q[::-1], tuple(k + x for x in q)]
    rim = [j for j in range(b)] + [i * b + b - 1 for i in range(1, a)] + [(a - 1) * b + j for j in range(b - 2, -1, -1)] + [i * b for i in range(a - 2, 0, -1)]
    f += [(rim[i], rim[(i + 1) % len(rim)], k + rim[(i + 1) % len(rim)], k + rim[i]) for i in range(len(rim))]
    B.add(v, f, m)


def _clamp(B, P, k, r):
    d = P[k + 1] - P[k]
    B.bar(P[k], P[k] + d / np.linalg.norm(d) * .012, r, B.steel, 22)


def monocage(B, fire, bulk, yr, z0, roof, legf):
    """A carbon tub with the roof on it (after the photos of a 720S's): deep sills that sweep up at both ends, windscreen frame, a spine
    along the roof, two buttresses running back over the engine, two boxes at the front with bolted end plates"""
    B.part("Carbon tub")
    ends = np.linspace(0, 1, 15)
    y = fire + (bulk - fire) * ends
    top = z0 + .30 + .22 * np.clip(1 - ends / .22, 0, 1) ** 1.6 + .24 * np.clip((ends - .74) / .26, 0, 1) ** 1.5
    for s in (-1, 1):                                            # a sill: outside, over the top, down the inside to the floor
        X = np.array([.76, .775, .765, .72, .655, .62, .60, .58])
        S = []
        for i, q in enumerate(y):
            h = top[i] - z0
            pinch = 1 - .10 * np.clip(1 - ends[i] / .15, 0, 1)
            S.append([(s * X[j] * pinch, q, z0 + z) for j, z in enumerate((.07, .07 + (h - .07) * .45, h - .05, h, h - .015, h * .72, h * .38, .10))])
        _surface(B, S if s > 0 else S[::-1], B.cf, .010)
    F = [[(x, q, z0 + .085 + .010 * math.cos(x * 9) + .09 * math.exp(-(x / .13) ** 2)) for x in np.linspace(-.60, .60, 17)] for q in np.linspace(fire + .02, bulk, 9)]
    _surface(B, F, B.cf, .016)                                   # the floor with its middle tunnel
    foot = [[(x, fire + .02 + .10 * (1 - k) ** 2, z0 + .09 + .44 * k) for x in np.linspace(-.66, .66, 11)] for k in np.linspace(0, 1, 7)]
    _surface(B, foot, B.cf, .016)
    back = [[(x * (1 - .16 * k), bulk - .02 + .10 * k, z0 + .09 + .60 * k) for x in np.linspace(-.70, .70, 13)] for k in np.linspace(0, 1, 8)]
    _surface(B, back, B.cf, .016)
    zr, w = roof(.30 * fire + .70 * bulk), .50
    yw0, yw1 = fire + .10, fire + (bulk - fire) * .50              # the windscreen's foot and head
    zt = roof(yw1) - .045
    ym, zm = bulk - .12, roof(bulk - .12) - .05
    for s in (-1, 1):
        a = [(s * .69, yw0 - .02, z0 + .50, 1.25), (s * .655, yw0 + .16, z0 + .585, 1), (s * .60, (yw0 * .45 + yw1 * .55), (z0 + .50) * .42 + zt * .58 + .02, .9), (s * .53, yw1, zt, .95), (s * w, (yw1 + ym) / 2, max(zt, zm) + .01, .95), (s * .52, ym, zm, 1.1)]
        _leg(B, _fill(a, .05, .055), .050, .060, B.cf)
        _leg(B, _fill([(s * .52, ym, zm, 1.1), (s * .62, bulk - .02, z0 + .74, 1.25), (s * .69, bulk - .03, z0 + .50, 1.5)], .05, .060), .055, .070, B.cf)
        ye = yr + .10                                            # the buttress: along the top, and a lower edge that meets it
        e = (s * .56, ye, roof(ye) - .10, .8)
        _leg(B, _fill([(s * .52, ym, zm, 1.0), (s * .545, (ym + ye) / 2, (zm + e[2]) / 2 + .02, .9), e], .05, .050), .040, .060, B.cf)
        _leg(B, _fill([(s * .66, bulk, z0 + .60, 1.1), (s * .63, (bulk + ye) / 2, z0 + .60, .9), e], .05, .050), .040, .055, B.cf)
        _leg(B, _fill([(s * .59, bulk + .16, (zm + z0 + .60) / 2 + .10, .7), (s * .62, bulk + .30, z0 + .61, .7)], .05, .045), .035, .045, B.cf)
        # the box in front that the frame is bolted to
        _leg(B, _fill([(s * .52, fire + .16, legf + .06, 1.7), (s * .475, fire + .02, legf + .05, 1.45), (s * .44, fire - .14, legf + .03, 1.18)]), .095, .165, B.cf)
        B.part(f"Tub mounting plate {LR[s]}")
        B.slab((s * .437, fire - .150, legf + .03), (.125, .018, .205), EYE, B.alu)
        for i in (-1, 1):
            for j in (-1, 1):
                B.bar((s * .437 + i * .046, fire - .168, legf + .03 + j * .083), (s * .437 + i * .046, fire - .158, legf + .03 + j * .083), .008, B.steel, 6)
        for q in range(4):
            B.bar((s * .515, fire - .10 + q * .055, legf + .065), (s * (.535 + .004 * q), fire - .10 + q * .055, legf + .065), .009, B.steel, 8)
        B.part("Carbon tub")
    for q, z, wd, sz in ((yw0 - .03, z0 + .52, .68, 1.0), (yw1, zt, .53, .8), (ym, zm, .52, .9)):
        x = np.linspace(-wd, wd, 11)
        _leg(B, _fill(np.c_[x, np.full(11, q), z + .03 * (1 - (x / wd) ** 2), np.full(11, sz)], .06, .055), .055, .045, B.cf)
    _leg(B, _fill([(0, yw1, zt + .03, 1), (0, ym, zm + .03, 1)], .06, .050), .10, .035, B.cf)


def _bolts(B, P, d, r=.0055):
    d = np.asarray(d, float)
    for p in P:
        B.bar(np.asarray(p) - d * .002, np.asarray(p) + d * .007, r, B.steel, 6)


def _facets(B, S, m, seg=10):
    """a faceted casting: S [(y, z middle, width, height, how flat its top is)]"""
    v = []
    for y, z, w, h, k in S:
        v += [(-w * .5, y, z - h * .15), (-w * .42, y, z + h * .22), (-w * .5 * k, y, z + h * .5), (w * .5 * k, y, z + h * .5), (w * .42, y, z + h * .22), (w * .5, y, z - h * .15), (w * .36, y, z - h * .5), (-w * .36, y, z - h * .5)]
    n, q = len(S), 8
    B.add(v, [(j * q + i, j * q + (i + 1) % q, (j + 1) * q + (i + 1) % q, (j + 1) * q + i) for j in range(n - 1) for i in range(q)] + [tuple(range(q - 1, -1, -1)), tuple(range((n - 1) * q, n * q))], m)


def engine_bay(B, bulk, yr, z, zr, y_x, roof):
    """behind that tub, after photos of the real thing: a V8 under its X-shaped plenum, black cam covers, a throttle body and a black
    pipe to each side, turbos, bronze downpipes joined across the back, the welded crossmember with its V, one black tube right across,
    tanks and braided lines against the carbon bulkhead"""
    y0, y1 = bulk + .15, yr - .19
    L, ym = y1 - y0, (y0 + y1) / 2
    top = min(z + .33, roof(ym) - .15, roof(y1) - .12)
    B.part("Engine block")
    B.loft([(y0, z - .08, .30, .24), (y0 + .03, z - .08, .36, .30), (y1 - .03, z - .08, .36, .30), (y1, z - .08, .30, .24)], B.cast)
    B.slab((0, ym, z - .245), (.30, L * .92, .05), EYE, B.alu)
    B.part("Timing cover and pulleys")
    B.loft([(y0 - .045, z - .02, .30, .30), (y0 - .035, z - .02, .44, .40), (y0 - .004, z - .02, .46, .42)], B.alu)
    B.bar((0, y0 - .085, z - .11), (0, y0 - .045, z - .11), .085, B.steel, 30)
    B.bar((0, y0 - .087, z - .11), (0, y0 - .083, z - .11), .045, B.alu, 24)
    _bolts(B, [(.028 * math.cos(k), y0 - .087, z - .11 + .028 * math.sin(k)) for k in np.arange(8) * math.pi / 4], (0, -1, 0))
    for x, h, r in ((.14, .05, .045), (-.15, .04, .040), (.02, .10, .034)):
        B.bar((x, y0 - .075, z + h), (x, y0 - .045, z + h), r, B.blk, 22)
    _bolts(B, [(.20 * math.cos(k), y0 - .046, z - .02 + .18 * math.sin(k)) for k in np.arange(14) * math.pi / 7], (0, -1, 0))
    a = .76
    yt = ym + .035                                               # where the throttles are
    for s in (-1, 1):
        R = np.array([[math.cos(a), 0, s * math.sin(a)], [0, 1, 0], [-s * math.sin(a), 0, math.cos(a)]])
        c = np.array([s * .175, ym, z + .085])
        put = lambda x, y, h: c * [1, 0, 1] + [0, y, 0] + R @ np.array([s * x, 0, h])
        B.part(f"Cylinder head {LR[s]}")
        B.slab(c, (.18, L * .97, .16), R, B.alu)
        B.part(f"Cam cover {LR[s]}")
        B.slab(c + R @ [0, 0, .095], (.185, L * .96, .036), R, B.blk)
        B.slab(c + R @ [0, 0, .120], (.150, L * .93, .024), R, B.blk)
        for q in np.linspace(y0 + .07, y1 - .07, 4):
            B.bar(put(0, q, .130), put(0, q, .138), .024, B.steel, 20)
            B.bar(put(0, q, .136), put(0, q, .150), .018, B.blk, 14)
            B.slab(put(0, q + .022, .146), (.030, .030, .016), R, B.blk)
        d = R @ np.array([0, 0, 1.0])
        _bolts(B, [put(e * .086, q, .114) for e in (-1, 1) for q in np.linspace(y0 + .03, y1 - .03, 6)], d)
        B.part(f"Exhaust manifold {LR[s]}")
        for q in np.linspace(y0 + .07, y1 - .07, 4):
            B.tube([(s * .27, q, z - .01), (s * .33, q + .02, z - .04), (s * .35, y1 - .06, z - .05)], .018, B.bronze, 10)
        B.part("Intake plenum")
        for q, y in zip((-.62, -.22, .22, .62), np.linspace(y0 + .08, y1 - .08, 4)):      # its legs down to the ports
            B.rod(np.linspace((s * .055, ym + q * L * .40, top - .012), (s * .135, y, top - .100), 6), [.030, .029, .027, .025, .024, .024], B.alu, 12, 1.25)
        # the arm to a throttle body, its flange, clamp and pipe
        B.rod(np.linspace((s * .05, yt, top), (s * .165, yt, top - .004), 5), [.060, .056, .050, .047, .047], B.alu, 18)
        B.part(f"Throttle body {LR[s]}")
        B.bar((s * .160, yt, top - .004), (s * .170, yt, top - .004), .064, B.alu, 24)
        B.bar((s * .170, yt, top - .004), (s * .212, yt, top - .004), .053, B.alu, 24)
        B.slab((s * .190, yt + .052, top - .012), (.036, .050, .070), EYE, B.blk)
        _bolts(B, [(s * .170, yt + .056 * math.cos(k), top - .004 + .056 * math.sin(k)) for k in (.8, 2.4, 3.9, 5.5)], (s, 0, 0))
        B.part(f"Charge pipe {LR[s]}")
        P = B.tube([(s * .205, yt, top - .004), (s * .27, yt - .005, top + .002), (s * .345, yt - .035, top - .010), (s * .395, yt - .085, top - .060), (s * .41, yt - .105, top - .095)], .048, B.rub, 20)
        for k in (1, -3):
            _clamp(B, P, k, .0515)
        B.part(f"Intercooler {LR[s]}")
        B.loft([(yt - .22, top - .19, .10, .13), (yt - .19, top - .185, .15, .17), (yt - .02, top - .185, .15, .17), (yt + .01, top - .19, .10, .13)], B.alu)
        B.part(f"Intake duct {LR[s]}")
        P = B.tube([(s * .58, y0 - .02, top - .02), (s * .53, y0 + .05, top + .025), (s * .47, y0 + .12, top - .005), (s * .44, yt - .16, top - .09)], .054, B.cf, 20)
        _clamp(B, P, -4, .0575)
        B.part(f"Turbo {LR[s]}")
        q = np.array([s * .36, y1 - .02, z + .00])
        B.bar(q - [0, .06, 0], q + [0, .02, 0], .070, B.bronze, 24)
        B.bar(q + [0, .02, 0], q + [0, .075, 0], .062, B.alu, 24)
        B.rod(np.linspace(q + [0, .045, .055], q + [s * .02, .045, .16], 5), .026, B.alu, 14)
        B.part(f"Downpipe {LR[s]}")
        P = B.tube([q + [0, .06, .02], q + [-s * .005, .11, .10], (s * .345, yr - .06, z + .135), (s * .345, yr + .10, z + .09), (s * .34, yr + .20, z + .035), (s * .335, y_x - .02, z - .02)], .051, B.bronze, 22)
        for k in (3, -6):
            _clamp(B, P, k, .055)
        B.part(f"Bay side tube {LR[s]}")                         # from the tub's corner back to the frame
        B.bar((s * .565, bulk + .05, z + .33), (s * .475, yr + .10, zr + .23), .0205, B.blk, 18)
        B.bar((s * .565, bulk + .05, z + .33), (s * .60, bulk + .02, z + .08), .0205, B.blk, 18)
        B.slab((s * .565, bulk + .045, z + .34), (.05, .06, .05), EYE, B.blk)
        B.bar((s * .565, bulk + .04, z + .36), (s * .565, bulk + .035, z + .43), .010, B.steel, 12)
        B.bar((s * .525, (bulk + yr) / 2, z + .30), (s * .53, (bulk + yr) / 2, z + .40), .009, B.steel, 12)
    B.part("Intake plenum")                                      # waisted in the middle, wide at both ends
    g = L * .40
    _facets(B, [(ym - g, top + .000, .10, .055, .5), (ym - g * .86, top + .006, .20, .085, .50), (ym - g * .55, top + .012, .235, .105, .42), (ym - g * .08, top + .014, .165, .110, .44), (ym + g * .20, top + .014, .165, .110, .44),
                (ym + g * .60, top + .012, .230, .105, .42), (ym + g * .90, top + .004, .190, .085, .46), (ym + g * 1.05, top - .006, .09, .050, .5)], B.alu)
    _facets(B, [(ym - g * .66, top + .064, .050, .012, .8), (ym - g * .10, top + .070, .038, .014, .8), (ym + g * .22, top + .070, .040, .014, .8), (ym + g * .70, top + .062, .070, .012, .8)], B.alu)
    B.slab((0, ym - g * .30, top + .0785), (.034, .060, .0015), EYE, B.gold)
    B.part("Oil filter")
    B.bar((0, y1 - .035, top - .13), (0, y1 - .035, top - .035), .044, B.blk, 26)
    for q in np.arange(12) * math.pi / 6:
        B.bar((.044 * math.cos(q), y1 - .035 + .044 * math.sin(q), top - .075), (.044 * math.cos(q), y1 - .035 + .044 * math.sin(q), top - .040), .0035, B.blk, 5)
    B.bar((0, y1 - .035, top - .035), (0, y1 - .035, top - .016), .017, B.blk, 6)
    # the welded crossmember, two rubber mounts on it, the V of box sections that carries the engine, triangles where they meet
    yx, zx = yr + .05, zr + .20
    B.part("Rear crossmember")
    B.slab((0, yx, zx), (.62, .115, .125), EYE, B.alu)
    for s in (-1, 1):
        B.slab((s * .365, yx + .004, zx - .040), (.16, .115, .135), np.array([[math.cos(.62), 0, s * math.sin(.62)], [0, 1, 0], [-s * math.sin(.62), 0, math.cos(.62)]]), B.alu)
        B.rod(np.linspace((s * .30, yx + .0585, zx + .062), (s * .30, yx + .0585, zx - .062), 4), .004, B.steel, 6)      # weld
        B.slab((s * .115, yx + .061, zx + .012), (.125, .012, .040), EYE, B.blk)
        B.bar((s * .115, yx + .045, zx + .020), (s * .115, yx + .085, zx + .020), .032, B.rub, 24)
        B.bar((s * .115, yx + .053, zx + .020), (s * .115, yx + .060, zx + .020), .036, B.rub, 24)
        B.bar((s * .115, yx + .070, zx + .020), (s * .115, yx + .077, zx + .020), .036, B.rub, 24)
        B.bar((s * .115, yx + .04, zx + .020), (s * .108, yx + .22, zx - .035), .007, B.gold, 12)
        _bolts(B, [(s * .115 + e * .050, yx + .068, zx + .012) for e in (-1, 1)], (0, 1, 0), .008)
        P0, P1 = np.array([s * .035, yx - .075, zx + .050]), np.array([s * .235, y1 - .15, top - .045])
        B.part(f"Engine V brace {LR[s]}")
        _leg(B, _fill([(*P0, 1), (*P1, 1)]), .062, .034, B.alu)
        d = (P1 - P0) / np.linalg.norm(P1 - P0)
        _bolts(B, [P0 + (P1 - P0) * k + [0, 0, .016] for k in (.30, .55, .62, .92)], (0, 0, 1), .009)
        B.add(np.concatenate([np.array([(s * .06, yx - .058, zx + .062), (s * .20, yx - .058, zx + .062), (*(P0 + (P1 - P0) * .34 + [s * .02, 0, 0]),)]) + [0, 0, e] for e in (0, -.010)]), [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], B.alu)
    B.part("Exhaust crossover")
    yc, zc = yr + .215, z + .020
    B.tube([(-.32, yc, zc), (-.12, yc + .012, zc - .012), (.12, yc + .012, zc - .012), (.32, yc, zc)], .026, B.bronze, 18)
    for x in (-.20, -.03, .03, .20):
        B.bar((x - .008, yc + .010, zc - .010), (x + .008, yc + .010, zc - .010), .030, B.bronze, 20)
    B.part("Bay brace")                                          # one tube right across, from the left front corner to the right at the back
    B.bar((.545, bulk + .06, z + .345), (-.40, yr - .02, zr + .30), .0215, B.blk, 20)
    B.slab((-.41, yr - .01, zr + .28), (.05, .05, .06), EYE, B.blk)
    # against the bulkhead
    yb = bulk + .10
    B.part("Bulkhead shelf and rear window")
    zs = min(z + .36, roof(bulk + .08) - .20)
    B.slab((0, bulk + .075, zs), (1.02, .13, .010), EYE, B.cf)
    k = np.linspace(0, 2 * math.pi, 41)
    ex = lambda q, w, h: np.c_[w * np.sign(np.cos(q)) * np.abs(np.cos(q)) ** .55, np.zeros(len(q)), h * np.sign(np.sin(q)) * np.abs(np.sin(q)) ** .75]
    zw = min(zs + .10, roof(bulk) - .10)
    for w, h, r_, mt in ((.205, .058, .015, B.cf), (.180, .036, .007, B.blk)):
        B.rod(ex(k, w, h) + [0, bulk + .035, zw], r_, mt, 10)
    yellow = under.mat("lmu_u_cap", (.72, .55, .015), .35)
    for x in (.30, .16):
        B.bar((x, bulk + .085, zs + .004), (x, bulk + .085, zs + .018), .019, B.red, 16)
        B.bar((x, bulk + .085, zs + .018), (x, bulk + .085, zs + .062), .0155, yellow, 16)
    B.part("Header tank")
    B.loft([(yb - .005, z + .24, .14, .13), (yb + .005, z + .24, .20, .17), (yb + .085, z + .235, .20, .16), (yb + .095, z + .235, .14, .12)], B.blk)
    B.bar((.01, yb + .045, z + .31), (.01, yb + .045, z + .345), .020, B.alu, 20)
    B.bar((.01, yb + .045, z + .345), (.01, yb + .045, z + .355), .025, B.alu, 8)
    for x, h in ((-.075, .29), (.05, .30), (.08, .25), (-.05, .22)):
        B.fitting((x, yb + .09, z + h), (0, 1, .2), .009)
    B.part("Swirl pot")
    xs, ys_ = -.37, yb + .075
    B.bar((xs, ys_, z + .10), (xs, ys_, z + .27), .062, B.blk, 28)
    B.rod(np.linspace((xs, ys_, z + .27), (xs, ys_, z + .325), 5), [.062, .056, .046, .036, .028], B.blk, 28)
    B.bar((xs, ys_, z + .325), (xs, ys_, z + .352), .030, B.alu, 24)
    B.tube([(xs, ys_ + .02, z + .335), (xs + .02, ys_ + .085, z + .325), (xs + .03, ys_ + .10, z + .23)], .018, B.blk, 14)
    B.slab((xs, ys_ + .02, z + .03), (.17, .17, .14), EYE, under.mat("lmu_u_foil", (.62, .40, .06), .22, 1.0))
    B.part("Heat sleeve hose")
    B.ribbed([(xs + .055, ys_ + .03, z + .20), (xs + .12, ys_ + .05, z + .215), (xs + .14, ys_ + .08, z + .14), (xs + .11, ys_ + .12, z + .06)], .026, under.mat("lmu_u_orange", (.52, .085, .018), .55))
    B.part("Lines and wiring (engine)")
    white = under.mat("lmu_u_line", (.50, .51, .52), .42, .35)
    B.tube([(.095, yb + .06, z + .30), (.20, yb + .07, z + .335), (.29, yb + .13, z + .27), (.33, ym - .02, z + .16)], .0085, white, 10)
    B.tube([(-.095, yb + .06, z + .30), (-.19, yb + .08, z + .335), (-.25, yb + .15, z + .27), (-.33, ym, z + .15)], .0085, white, 10)
    B.tube([(.06, yb + .12, z + .25), (.16, yb + .15, z + .255), (.21, ym - .05, z + .20)], .0085, white, 10)
    B.tube([(.40, yb + .02, z + .18), (.22, yb + .05, z + .16), (.02, yb + .04, z + .15), (-.20, yb + .04, z + .16)], .011, white, 10)
    B.tube([(.40, yb + .03, z + .14), (.18, yb + .07, z + .12), (-.02, yb + .06, z + .11), (-.22, yb + .06, z + .12)], .010, B.blk, 10)
    for s in (-1, 1):
        B.tube([(s * .50, ym - .02, z + .24), (s * .49, y1, z + .21), (s * .455, yr, zr + .28)], .0080, white, 8)
        B.tube([(s * .50, ym - .02, z + .22), (s * .488, y1, z + .19), (s * .452, yr, zr + .26)], .0065, B.blk, 8)
    B.wires((-.44, yb + .02, z + .05), (.44, yb + .14, z + .22), 22)
    B.wires((-.16, y0 + .02, z + .17), (.16, y0 + .10, z + .24), 8)
    B.part("Gearbox cooling hose")
    B.ribbed([(-.20, yr + .36, zr + .13), (-.17, yr + .26, zr + .09), (-.13, yr + .20, zr + .02)], .032, B.red)


def roof_of(p):
    """p: the outside's points in the car's axes -> height of the bodywork over any y"""
    s = np.abs(p[:, 0]) < .55
    ys = np.arange(p[:, 1].min(), p[:, 1].max(), .1)
    z = []
    for y in ys:
        q = p[s & (np.abs(p[:, 1] - y) < .09), 2]
        z.append(np.percentile(q, 97) if len(q) > 5 else np.nan)
    z = np.array(z)
    ok = ~np.isnan(z)
    return lambda y: float(np.interp(y, ys[ok], z[ok]))


def coolers(B, lo, hi, yf, yr, zf, zr, fire, bulk, z0, roof, seed, front):
    nose = yf - lo[1]
    y_beam = yf - .66 * nose
    # The big radiator leans back: its top edge forward under the bonnet's lip, its foot towards the wheels; the air goes in at the
    # nose, through it and up out of the bonnet.
    w, h, a = .64, .44, math.radians(42)
    y0 = y_beam + .10
    z1 = max(roof(y0) - .080, z0 + .12 + h * math.sin(a))
    y1, zb = y0 + h * math.cos(a), z1 - h * math.sin(a)
    c = np.array([0, (y0 + y1) / 2, (z1 + zb) / 2])
    B.part("Front radiator")
    R = B.radiator(c, w - .06, h - .05, 0.0, math.pi / 2 - a)
    out = R @ np.array([0, 1.0, 0])                              # the way the air leaves it
    for e in (-1, 1):
        B.bar(c + R @ [e * (w / 2 - .06), .0, h / 2 - .01], c + R @ [e * (w / 2 - .06), .055, h / 2 + .01], .022, B.alu, 16)
        for q in (-1, 1):
            B.slab(c + R @ [e * (w / 2 + .012), 0, q * h * .30], (.03, .05, .04), R, B.steel)
    B.part("Radiator fans")
    f = c + out * .045
    B.slab(f, (w - .08, .020, h - .07), R, B.blk)
    for e in (-1, 1):
        g = f + R @ [e * .145, .010, 0]
        B.bar(g, g + out * .012, .130, B.dark, 32)
        B.bar(g + out * .006, g + out * .026, .034, B.blk, 20)
        for k in np.arange(9) * 2 * math.pi / 9:
            d = R @ np.array([math.cos(k), 0, math.sin(k)])
            B.bar(g + out * .016 + d * .03, g + out * .013 + d * .124, .010, B.blk, 6)
    B.part("Radiator inlet duct")                                # from the grille to its face
    yn = y_beam - .02
    for s in (-1, 1):
        P = [[(s * .335, yn, z0 + .10), (s * .335, yn, z0 + .30)], [(s * .325, y0, zb + .02), (s * .325, y0 + .02, z1 - .01)], [(s * .325, y1 - .02, zb + .01), (s * .325, y1 - .03, zb + .05)]]
        _surface(B, P, B.cf, .006)
    _surface(B, [[(x, yn, z0 + .095) for x in (-.33, 0, .33)], [(x, y1 - .02, zb - .01) for x in (-.33, 0, .33)]], B.cf, .006)
    B.part("Radiator outlet duct")                               # and up to the opening in the bonnet
    u = np.linspace(0, 1, 9)
    ye = y1 + .20
    P = [[(x, y1 + .03 + (ye - y1) * (1 - (1 - q) ** 2) * .9, zb + .02 + (roof(ye) - .05 - zb) * q ** 1.3) for x in np.linspace(-.31, .31, 7)] for q in u]
    _surface(B, P, B.cf, .007)
    B.part("Radiator hoses")
    for s, q in ((1, h / 2 - .01), (-1, -h / 2 + .04)):
        p = c + R @ np.array([s * (w / 2 - .06), .05, q])
        B.tube([p, p + out * .07 + [s * .02, 0, 0], (s * .30, yf - .20, z0 + .24), (s * .24, yf + .02, z0 + .20)], .024, B.rub, 14)
    for s in (-1, 1):
        B.part(f"Coolant pipe {LR[s]}")
        P = B.tube([(s * .24, yf + .02, z0 + .20), (s * .16, fire, z0 + .16), (s * .13, (fire + bulk) / 2, z0 + .165), (s * .13, bulk, z0 + .17), (s * .16, bulk + .14, z0 + .24)], .021, B.alu, 14)
        for k in (3, len(P) // 2, -4):
            _clamp(B, P, k, .026)
        B.part(f"Front brake duct {LR[s]}")
        a_ = np.array([s * .60, y_beam - .04, z0 + .20])
        B.ribbed([a_, a_ + [s * .02, .16, .0], (s * .60, yf - .36, zf - .06), (s * .62, yf - .12, zf - .02)], .048)
        B.bar(a_ - [0, .012, 0], a_ + [0, .02, 0], .058, B.cf, 20)
        B.bar(a_ - [0, .0135, 0], a_ - [0, .010, 0], .049, B.dark, 20)
        if not front:                                            # one in each side, in front of the rear wheel, with its fan and hoses
            B.part(f"Side radiator {LR[s]}")
            c2 = np.array([s * .765, yr - .60, z0 + .36])
            R2 = B.radiator(c2, .46, .40, s * 1.12)
            B.part(f"Side radiator fans {LR[s]}")
            f2 = c2 + R2 @ np.array([0, .050, 0])
            B.slab(f2, (.44, .022, .38), R2, B.blk)
            for e in (-1, 1):
                g = f2 + R2 @ np.array([e * .105, .012, 0])
                ax = R2 @ np.array([0, 1.0, 0])
                B.bar(g, g + ax * .010, .093, B.dark, 28)
                B.bar(g + ax * .006, g + ax * .020, .026, B.blk, 18)
                for k in np.arange(7) * 2 * math.pi / 7:
                    d = R2 @ np.array([math.cos(k), 0, math.sin(k)])
                    B.bar(g + ax * .013 + d * .02, g + ax * .011 + d * .088, .009, B.blk, 6)
            B.part(f"Side radiator hoses {LR[s]}")
            p, q = c2 + R2 @ np.array([-.18, .0, .21]), c2 + R2 @ np.array([.18, 0, -.21])
            B.ribbed([p, p + [-s * .10, .02, .05], (s * .52, yr - .46, z0 + .50), (s * .36, yr - .44, z0 + .46)], .023)
            B.ribbed([q, q + [-s * .10, .02, -.02], (s * .50, yr - .40, z0 + .20), (s * .30, yr - .38, z0 + .22)], .023)
        B.part(f"Rear brake duct {LR[s]}")
        B.ribbed([(s * .60, yr - .34, zr + .02), (s * .58, yr - .20, zr + .05), (s * .64, yr - .10, zr + .04)], .042)
    # against the front bulkhead: pedal cylinders with their tanks, the steering column's joint, the battery on the floor
    zb_ = min(z0 + .46, roof(fire - .10) - .17)
    B.part("Brake and clutch cylinders")
    for k, x in enumerate((.20, .27, .34)):
        B.bar((x, fire - .02, zb_ - .10), (x, fire - .15, zb_ - .10), .017, B.alu, 14)
        B.bar((x, fire - .15, zb_ - .10), (x, fire - .17, zb_ - .10), .010, B.steel, 10)
        B.tank((x, fire - .10, zb_ - .055), .025, .065)
        B.tube([(x, fire - .12, zb_ - .115), (x - .02, fire - .20, zb_ - .16), (x - .10, yf + .22, z0 + .22)], .0045, B.steel, 6)
    B.part("Steering column")
    B.bar((.28, fire - .02, zb_ - .02), (.16, yf - .06, zf + .02), .011, B.steel, 12)
    B.bar((.165, yf - .05, zf + .015), (.155, yf - .09, zf - .005), .020, B.alu, 12)
    if not front:
        B.part("Battery")
        B.slab((-.16, yf + .20, z0 + .19), (.24, .17, .16), EYE, B.blk)
        B.slab((-.16, yf + .20, z0 + .275), (.25, .18, .016), EYE, B.cast)
        for x in (-.24, -.08):
            B.bar((x, yf + .15, z0 + .28), (x, yf + .15, z0 + .30), .010, B.red if x < -.1 else B.steel, 10)
    B.part("Lines and wiring (front)")
    B.wires((-.36, fire - .18, zb_ - .16), (.36, fire - .04, zb_ - .02), 9)
    B.part("Fuel cell")
    B.slab((0, bulk - .16, z0 + .32), (.94, .24, .40), EYE, B.blk)
    B.slab((0, bulk - .16, z0 + .525), (.26, .16, .012), EYE, B.alu)
    for x in (-.09, -.03, .03, .09):
        B.fitting((x, bulk - .16, z0 + .53), (0, .3, 1), .010)
    B.part("Fire extinguisher")
    B.bar((.30, fire + .30, z0 + .13), (.30, fire + .62, z0 + .13), .058, B.red, 22)
    B.part("Electronics boxes")
    B.slab((-.36, fire + .24, z0 + .15), (.22, .16, .07), EYE, B.blk)
    B.slab((-.36, fire + .44, z0 + .14), (.20, .18, .05), EYE, B.alu)
    B.part("Lines and wiring (cockpit)")
    B.wires((-.46, fire + .12, z0 + .12), (-.16, fire + .60, z0 + .22), 10)


def build(lo, hi, hubs, proto=False, name="", seed=1, roof=None, outside=None):
    """the parts as one Kit. outside: [(points, triangles)] of the bodywork, to stay inside of."""
    FIT[0] = Fit(outside) if outside else None
    B = Parts(seed)
    hubs = [np.array(h, float) for h in hubs]
    yf, yr = np.mean([h[1] for h in hubs if h[1] < 0]), np.mean([h[1] for h in hubs if h[1] > 0])
    zf, zr = np.mean([h[2] for h in hubs if h[1] < 0]), np.mean([h[2] for h in hubs if h[1] > 0])
    nose, tail, z0 = yf - lo[1], hi[1] - yr, lo[2]
    if proto:
        # the tub: a narrow carbon boat, its bulkheads, the nose box with the splitter's pillars
        S = [(yf - .32, z0 + .31, .40, .36), (yf - .05, z0 + .33, .50, .42), (yf + .45, z0 + .33, .74, .46), (yf + .95, z0 + .32, .96, .46), (yr - 1.15, z0 + .34, .98, .50), (yr - 1.02, z0 + .36, .80, .56)]
        B.part("Carbon tub")
        B.loft(S, B.cf)
        y = np.linspace(0, 1, 9)
        B.part("Nose box")
        B.loft([(yf - .32 - q * (.86 * nose - .32), z0 + .30 - .02 * q, .36 - .16 * q, .30 - .12 * q) for q in y][::-1], B.cf)
        B.slab((0, yf - .325, z0 + .30), (.40, .014, .34), EYE, B.alu)
        for s in (-1, 1):
            B.part(f"Splitter pillar {LR[s]}")
            B.slab((s * .13, yf - .72 * nose, z0 + .15), (.010, .20, .16), EYE, B.cf)
            B.part(f"Radiator {LR[s]}")
            B.radiator((s * .66, yf + 1.55, z0 + .30), .46, .36, s * .95, -.25)
            B.tube([(s * .60, yf + 1.75, z0 + .20), (s * .52, yr - .95, z0 + .22), (s * .30, yr - .80, z0 + .24)], .024, B.alu, 12)
        _engine(B, yr - 1.00, yr - .42, z0 + .30, .92)
        _gearbox(B, yr - .42, yr + .32, z0 + .30, .30)
        B.part("Rear crash box")
        _can(B, 0, yr + .33, yr + .80 * tail, z0 + .31, .20, .13, B.cf)
        B.slab((0, yr + .80 * tail + .02, z0 + .31), (.24, .035, .16), EYE, B.cf)
        B.part("Plank")
        B.slab((0, (yf + yr) / 2, z0 + .035), (.98, (yr - yf) * .92, .014), EYE, B.cf)
        xi = {-1: .27, 1: .19}
    else:
        front, back = bool(soft.FRONT_ENGINE.search(name)), bool(soft.REAR_ENGINE.search(name)) and not soft.FRONT_ENGINE.search(name)
        fire, bulk = yf + (.72 if front else .42), yr - (.25 if front else .75 if not back else .55)
        legf, legr = zf + .06, zr + .08
        mono = roof is not None and re.search(r"mclaren|720|car_m", name, re.I) is not None
        # tub
        if mono:
            monocage(B, fire, bulk, yr, z0, roof, legf)
        for s in () if mono else (-1, 1):
            B.part("Carbon tub")
            _leg(B, _fill([(s * .60, fire - .02, z0 + .16, .75), (s * .70, fire + .22, z0 + .16, 1), (s * .70, bulk - .20, z0 + .17, 1), (s * .60, bulk, z0 + .22, .85)]), .16, .22, B.cf)
            _leg(B, _fill([(s * .60, bulk, z0 + .22, .85), (s * .47, bulk + .10, legr, .55)]), .16, .22, B.cf)
        if not mono:
            B.part("Carbon tub")
            B.slab((0, (fire + bulk) / 2, z0 + .075), (1.30, bulk - fire, .020), EYE, B.cf)
            B.plate([(-.60, z0 + .09), (.60, z0 + .09), (.62, z0 + .34), (.48, z0 + .52), (-.48, z0 + .52), (-.62, z0 + .34)], fire - .01, .018, B.cf)
            B.plate([(-.62, z0 + .09), (.62, z0 + .09), (.62, z0 + .50), (.44, z0 + .66), (-.44, z0 + .66), (-.62, z0 + .50)], bulk, .018, B.cf)
            _leg(B, _fill([(0, fire, z0 + .15, 1), (0, bulk, z0 + .15, 1)]), .22, .15, B.cf)
        # front frame
        y_can, y_beam = yf - .40 * nose, yf - .66 * nose
        for s in (-1, 1):
            B.part(f"Front frame leg {LR[s]}")
            _leg(B, _fill([(s * .47, fire, legf + .03, 1.12), (s * .39, yf + .22, legf + .01, 1), (s * .38, yf - .22, legf, 1), (s * .40, y_can, legf - .01, .92)]), .062, .115, B.alu)
            B.part(f"Front lower frame leg {LR[s]}")
            _leg(B, _fill([(s * .42, fire, zf - .15, 1), (s * .35, yf + .18, zf - .16, 1), (s * .34, yf - .26, zf - .16, 1)]), .045, .060, B.alu)
            B.part(f"Front frame posts {LR[s]}")
            for q, y in ((.12, yf + .20), (.02, yf - .24)):
                _leg(B, _fill([(s * .345, y, zf - .15, 1), (s * .385, y + .001, legf - .04, 1)]), .040, .050, B.alu)
            B.part(f"Front crash can {LR[s]}")
            _can(B, s * .40, y_can - .012, y_beam + .035, legf - .01, .085, .070, B.alu)
            B.part(f"Front strut tower {LR[s]}")
            _leg(B, _fill([(s * .38, yf - .10, legf + .04, .9), (s * .36, yf, zf + .34, 1), (s * .38, yf + .12, legf + .05, .9)], .03), .055, .055, B.alu)      # strut tower
            B.part(f"Front strut brace {LR[s]}")
            B.rod(np.linspace((s * .36, yf, zf + .34), (s * .30, fire, z0 + .50), 6), .016, B.steel, 10)
        x = np.linspace(-.60, .60, 25)
        B.part("Front crash beam")
        _leg(B, np.c_[x, y_beam + .13 * (np.abs(x) / .6) ** 2.2, np.full(25, legf - .01), np.ones(25)], .050, .105, B.alu)
        end = "Front"
        for k, (y, z, w) in enumerate(((yf - .20, zf - .16, .34), (yf + .16, zf - .16, .35), (yf, zf + .335, .36), (yf + .30, legf + .02, .40)), 1):
            B.part(f"{end} crossmember {k}")
            _leg(B, np.c_[np.linspace(-w, w, 9), np.full(9, y), np.full(9, z), np.ones(9)], .045, .045, B.alu)
        B.part("Steering rack")
        B.bar((-.27, yf - .115, zf - .035), (.27, yf - .115, zf - .035), .024, B.alu, 16)       # rack
        B.part("Front roll bar")
        P = [(-.44, yf + .16, zf - .02), (-.36, yf + .26, zf + .03), (.36, yf + .26, zf + .03), (.44, yf + .16, zf - .02)]
        B.tube(P, .012, B.red, 10)                               # roll bar
        # rear frame
        y_can, y_beam = yr + .36 * tail, yr + .66 * tail
        for s in (-1, 1):
            B.part(f"Rear frame leg {LR[s]}")
            _leg(B, _fill([(s * .47, bulk + .10, legr, 1.15), (s * .43, yr - .22, legr + .02, 1), (s * .42, yr + .20, legr + .02, 1), (s * .42, y_can, legr, .92)]), .062, .115, B.alu)
            B.part(f"Rear lower frame leg {LR[s]}")
            _leg(B, _fill([(s * .46, bulk + .02, z0 + .13, 1), (s * .40, yr - .20, zr - .15, 1), (s * .39, yr + .24, zr - .15, 1)]), .045, .060, B.alu)
            B.part(f"Rear frame posts {LR[s]}")
            for y in (yr - .20, yr + .22):
                _leg(B, _fill([(s * .395, y, zr - .14, 1), (s * .425, y + .001, legr - .03, 1)]), .040, .050, B.alu)
            B.part(f"Rear crash can {LR[s]}")
            _can(B, s * .42, y_can + .012, y_beam - .035, legr, .085, .070, B.alu)
            B.part(f"Rear strut brace {LR[s]}")
            B.rod(np.linspace((s * .42, yr - .02, zr + .33), (s * .46, bulk, z0 + .60), 6), .016, B.steel, 10)
            B.part(f"Rear strut tower {LR[s]}")
            _leg(B, _fill([(s * .425, yr - .12, legr + .04, .9), (s * .41, yr - .02, zr + .33, 1), (s * .425, yr + .10, legr + .05, .9)], .03), .055, .055, B.alu)
        B.part("Rear crash beam")
        _leg(B, np.c_[x * .95, y_beam - .10 * (np.abs(x) / .6) ** 2.2, np.full(25, legr), np.ones(25)], .050, .100, B.alu)
        end = "Rear"
        for k, (y, z, w) in enumerate(((yr + .23, zr - .15, .39), (yr - .02, zr + .325, .41)), 1):
            B.part(f"{end} crossmember {k}")
            _leg(B, np.c_[np.linspace(-w, w, 9), np.full(9, y), np.full(9, z), np.ones(9)], .045, .045, B.alu)
        if mono:
            engine_bay(B, bulk, yr, zr + .10, zr, y_can, roof)
            _gearbox(B, yr - .19, yr + .30, zr + .02, .28)
        elif front:
            _engine(B, yf - .12, fire - .06, zf + .06, .95, False)
            _gearbox(B, yr - .28, yr + .26, zr + .03, .28)
            B.part("Propshaft tube")
            B.bar((0, fire, z0 + .17), (0, yr - .28, zr + .02), .045, B.cf, 18)
        elif back:
            _gearbox(B, yr - .42, yr + .04, zr + .03, .30)
            _engine(B, yr + .05, yr + .60 * tail, zr + .06, 1.0, False)
        else:
            _engine(B, bulk + .10, yr - .16, zr + .10, .95)
            _gearbox(B, yr - .16, yr + .30, zr + .06, .28)
        xi = {-1: .40, 1: .44}
        if roof is not None:                                     # everything else: radiators, battery, coolers, hoses, brake ducts, fuel cell
            coolers(B, lo, hi, yf, yr, zf, zr, fire, bulk, z0, roof, seed, front)
    for h in hubs:
        _corner(B, h, xi[-1 if h[1] < 0 else 1], h[1] < 0, .33)
    if not proto and roof is not None:
        import detail
        detail.brackets(B, hubs, xi)
        detail.frame_bits(B, yf, yr, zf, zr, fire, bulk, yf - lo[1], hi[1] - yr, zf + .06, zr + .08)
    if FIT[0] is not None:                                       # whatever still looks out goes just under the skin
        n = 0
        for v, at in zip(B.v, B.block):
            if at.startswith(("Tow eye",)):
                continue
            for i in np.flatnonzero((v[:, 2] > z0 + .30) | (np.abs(v[:, 0]) > .6)):
                q = FIT[0].inside(v[i], .012)
                if np.abs(q - v[i]).max() > 1e-4:
                    v[i] = q
                    n += 1
        print(f"frame: {n} points tucked in under the bodywork", flush=True)
    return B
