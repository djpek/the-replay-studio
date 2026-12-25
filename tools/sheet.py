"""A car's skin in a crash, worked out as sheet: nodes ~2.5 cm apart all over the outside of the car, stiff strips and hinges
between them (native/sheet.c) that buckle, crease and rip. What it's fastened to is the car's structure as soft.py found it
moving; what hits it is the same wall. The car's own meshes, whatever they're made of, then follow the skin."""
import ctypes, math, os, re, time
import numpy as np
import bpy, bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import carparts, native, soft, wheelcrash

HZ = 480                                                       # how often a second the structure's movement is handed over
NOT_SKIN = re.compile(r"_int_|^int_|cockpit|seat|belt|driver|helmet|hans|cable|connector|cage|safetynet|swheel|hud|decal|mirror_in|windowsin|glo|flare|beam|"
                      r"engine|susp|spindle|rim|tire|tyre|disc|lmu_seam|plate|led|panel_|wiper|aerial|antenna", re.I)


class Par(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in "nn ne nh ns nt nk rec steps_per_sample threads nw nf".split()] + \
               [(k, ctypes.c_float) for k in "dt ke ey cdamp kb thy kc mu floor_z h tyre_r tyre_h rail_half rail_wave box_x box_y box_top vmax".split()]


def _tris(o, p):
    me = o.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def _fine(p, t, h):
    """triangles cut down to sides of about h: (points, triangles)"""
    v = p[t]
    side = np.linalg.norm(v - np.roll(v, 1, 1), axis=2).max(1)
    n = np.clip(np.ceil(side / h).astype(int), 1, 60)
    P, T, W, at = [], [], [], 0
    for k in np.unique(n):
        q = v[n == k]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        ok = i + j <= k
        idx = -np.ones((k + 1, k + 1), int)
        idx[ok] = np.arange(ok.sum())
        w = np.c_[i[ok], j[ok]] / k
        pts = q[:, None, 0] * (1 - w.sum(1))[None, :, None] + q[:, None, 1] * w[None, :, :1] + q[:, None, 2] * w[None, :, 1:]
        a = [(idx[x, y], idx[x + 1, y], idx[x, y + 1]) for x in range(k) for y in range(k - x)]
        a += [(idx[x + 1, y], idx[x + 1, y + 1], idx[x, y + 1]) for x in range(k) for y in range(k - x - 1)]
        a = np.array(a)
        m = ok.sum()
        P.append(pts.reshape(-1, 3))
        T.append((a[None] + (np.arange(len(q)) * m)[:, None, None] + at).reshape(-1, 3))
        at += len(q) * m
        W.append(np.repeat(np.flatnonzero(n == k), len(a)))
    return np.concatenate(P), np.concatenate(T), np.concatenate(W)


def _normals(x, t):
    k = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    out = np.zeros_like(x)
    for c in range(3):
        for a in range(3):
            out[:, a] += np.bincount(t[:, c], k[:, a], len(x))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Skin:
    def __init__(self, S, body, h=.026, seed=5, wheels=(), apart=(), frame=None):
        """S: [(object, its places in the car's axes, matrix)], wheels: [(middle, radius, half its width)], apart: names of objects that
        are a panel each, frame: (points, triangles) of what's hard behind the skin"""
        self.wheels = np.array([[*w[0], w[1], w[2]] for w in wheels], np.float32).reshape(-1, 5)
        self.h, self.body = h, body
        rng = self.rng = np.random.default_rng(seed)
        parts = [(o, p, _tris(o, p)) for o, p, _m in S if (o.name in apart or not NOT_SKIN.search(o.name) and len(o.data.polygons) > 60)]
        n0 = np.cumsum([0] + [len(p) for _o, p, _t in parts])
        allp, allt = np.concatenate([p for _o, p, _t in parts]), np.concatenate([t + a for (_o, _p, t), a in zip(parts, n0)])
        tree = BVHTree.FromPolygons(allp.tolist(), allt.tolist(), all_triangles=True)
        # which panel of the body everything belongs to: between two of them there's only clips
        panel, more = [], 1
        for o, p, t in parts:
            lab = np.zeros(len(t), int)
            if o.name in apart:
                lab += more
                more += 1
            elif re.search(r"body", o.name, re.I) and len(o.data.polygons) > 4000:
                fl, info = carparts.panels(o, world=(p,))
                w = np.empty(len(o.data.loop_triangles), np.int32)
                o.data.loop_triangles.foreach_get("polygon_index", w)
                _u, fl = np.unique(fl, return_inverse=True)
                lab = fl.ravel()[w] + more
                more += len(_u)
                self.panels = len(_u)
            panel.append(lab)
        panel = np.concatenate(panel)
        P, T, src = _fine(allp, allt, h * .8)
        src = panel[src]
        lo, hi = body.lo, body.hi
        c = P[T].mean(1)
        ok = ((c > lo - .05) & (c < hi + .05)).all(1) & (c[:, 2] > lo[2] + .05)
        T, src = T[ok], src[ok]
        # one node per cell, then moved to the middle of what it stands for
        key = np.floor((P - lo + 1) / h).astype(np.int64)
        key = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
        used = np.zeros(len(P), bool)
        used[T] = True
        _u, w = np.unique(key[used], return_inverse=True)
        who = -np.ones(len(P), int)
        who[used] = w
        N = w.max() + 1
        cen = lambda who, N: np.stack([np.bincount(who[used], P[used][:, a], N) for a in range(3)], 1) / np.maximum(np.bincount(who[used], minlength=N), 1)[:, None]
        X = cen(who, N)
        for _ in range(2):
            kd = KDTree(len(X))
            for i, x in enumerate(X):
                kd.insert(x, i)
            kd.balance()
            who[used] = [kd.find(x)[1] for x in P[used]]
            k, w = np.unique(who[used], return_inverse=True)
            who[used] = w
            X = cen(who, len(k))
        t = who[T]
        lab = np.bincount((t.ravel() * (panel.max() + 1) + np.repeat(src, 3)), minlength=len(X) * (panel.max() + 1)).reshape(len(X), -1)
        lab[:, 0] = np.minimum(lab[:, 0], 1)                     # (what's no panel counts only where nothing else is)
        node = lab.argmax(1)
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        s = np.sort(t, 1)
        _, i = np.unique(s, axis=0, return_index=True)
        t = t[i]
        k = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
        ar = np.linalg.norm(k, axis=1) / 2
        t, k, ar = t[ar > .06 * h * h], k[ar > .06 * h * h], ar[ar > .06 * h * h]
        # only what can be seen from outside
        nn = k / (2 * ar)[:, None]
        cc = X[t].mean(1)
        mid = (lo + hi) / 2
        out_ = np.sign(((cc - mid) / (hi - lo) * nn).sum(1))
        out_[out_ == 0] = 1
        nn = nn * out_[:, None]
        dirs = rng.normal(0, 1, (7, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        seen = np.zeros(len(t), int)
        for j in range(8):
            d = nn if j == 7 else nn * .8 + dirs[j][None] * .75
            d = d * [1, 1, .9] + [0, 0, .12]
            for i in np.flatnonzero(seen < 2):
                if tree.ray_cast(Vector(cc[i] + d[i] * .035), Vector(d[i]), 5)[0] is None:
                    seen[i] += 1
        see = seen >= 2                                          # (one that's hidden between two that aren't belongs to them)
        ek = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        _u, ek = np.unique(ek[:, 0] * (len(X) + 1) + ek[:, 1], return_inverse=True)
        ek = ek.reshape(3, -1).T
        for _ in range(4):
            c_ = np.bincount(ek[see].ravel(), minlength=len(_u))
            see = see | ((c_[ek] > 0).sum(1) >= 2)
        t, ar = t[see], ar[see]
        # specks don't count
        lab = np.arange(len(X))
        for _ in range(200):
            m = lab[t].min(1)
            new = lab.copy()
            for c_ in range(3):
                np.minimum.at(new, t[:, c_], m)
            new = new[new]
            if (new == lab).all():
                break
            lab = new
        big = np.bincount(lab[t[:, 0]], minlength=len(X))
        t = t[big[lab[t[:, 0]]] > 40]
        k, w = np.unique(t, return_inverse=True)
        self.X0 = X = X[k].astype(np.float32)
        self.panel = node = node[k]
        self.t = t = w.reshape(-1, 3)
        N = len(X)
        # strips and hinges
        ed = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        opp = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        tri = np.tile(np.arange(len(t)), 3)
        o = np.lexsort((ed[:, 1], ed[:, 0]))
        ed, opp, tri = ed[o], opp[o], tri[o]
        first = np.r_[True, (ed[1:] != ed[:-1]).any(1)]
        st = np.flatnonzero(first)
        cnt = np.diff(np.r_[st, len(ed)])
        self.E = ed[st].astype(np.int32)
        two = st[cnt >= 2]
        self.H = np.c_[ed[two], opp[two], opp[two + 1]].astype(np.int32)
        self.Ht = np.c_[tri[two], tri[two + 1]]
        eid = {}
        self.te = np.empty((len(t), 3), int)                     # a triangle's three strips
        gid = np.cumsum(first) - 1
        c_ = np.empty(len(ed), int)
        c_[o] = np.arange(len(ed))
        self.te[:] = gid[c_].reshape(3, -1).T
        L = np.linalg.norm(X[self.E[:, 0]] - X[self.E[:, 1]], axis=1)
        self.L00, self.L0 = L.astype(np.float32), L.astype(np.float32).copy()
        self.edge_free = cnt == 1
        # noise that varies over a hand's width or two: no two panels are fixed or fail alike
        kk = rng.normal(0, 1, (9, 3)) * 9
        ph = rng.uniform(0, 6.28, 9)
        noise = lambda q, s=1.0: np.sin(q @ kk.T * s + ph).sum(1) / 3
        em = (X[self.E[:, 0]] + X[self.E[:, 1]]) / 2
        self.brk = np.clip(.42 + .16 * noise(em, 2.2) + rng.normal(0, .02, len(em)), .16, 1.0).astype(np.float32)
        seam = (node[self.E[:, 0]] != node[self.E[:, 1]]) & (node[self.E] > 0).all(1)
        self.brk[seam] = np.clip(self.brk[seam] * .30, .05, .16)      # clips and quick-release fasteners
        self.seam = seam
        self.torn = np.zeros(len(self.E), np.uint8)
        a, b, c, d = (X[self.H[:, i]] for i in range(4))
        e = b - a
        n1, n2 = np.cross(e, c - a), np.cross(d - a, e)
        le = np.linalg.norm(e, axis=1)
        l1, l2 = np.linalg.norm(n1, axis=1), np.linalg.norm(n2, axis=1)
        il = 1 / np.maximum(l1 * l2, 1e-12)
        th = np.arctan2((np.cross(n1, n2) * e).sum(1) * il / le, (n1 * n2).sum(1) * il)
        self.th0, self.thr = th.astype(np.float32), th.astype(np.float32).copy()
        self.kbh = np.where(np.abs(th) < 2.6, 14.0 * np.minimum(3 * le ** 2 / np.maximum((l1 + l2) / 2, 1e-9), 4.5), 0).astype(np.float32)
        self.kbh[(node[self.H[:, 0]] != node[self.H[:, 1]]) | (node[self.H[:, 2]] != node[self.H[:, 3]])] *= .12      # a gap is no stiff joint
        A = np.bincount(t.ravel(), np.repeat(np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1) / 6, 3), N)
        self.m = np.clip(A * 3.4, .0024, .02).astype(np.float32)
        n = _normals(X, t)
        # which way is in: away from where one looks at it from outside
        s = np.sign(((X - mid) / (hi - lo) * n).sum(1))
        s[s == 0] = 1
        self.nin = (-n * s[:, None]).astype(np.float32)
        fast = 1 + .75 * noise(X, .8) + .35 * noise(X, 2.5)      # ribs and brackets here, nothing behind it there
        rim = np.zeros(N, bool)
        rim[self.E[self.edge_free]] = True
        rim[self.E[seam]] = True
        self.km = (2600 * np.clip(fast, .12, 3)).astype(np.float32)
        self.fm = (22 * np.clip(fast, .15, 2.6)).astype(np.float32)
        self.eb = np.clip(.10 + .035 * noise(X, 1.3), .04, .2).astype(np.float32)
        self.gap = np.clip(.035 + .02 * noise(X, .9), .012, .08).astype(np.float32)
        # what's behind each place: the first of the frame's surfaces that way
        self.fi, self.fx = -np.ones(N, np.int32), np.zeros((0, 3), np.float32)
        if frame is not None and len(frame[1]):
            ft = BVHTree.FromPolygons(np.asarray(frame[0]).tolist(), np.asarray(frame[1]).tolist(), all_triangles=True)
            got = []
            for i in range(N):
                a_ = Vector(X[i]) - Vector(self.nin[i]) * .012
                h_ = ft.ray_cast(a_, Vector(self.nin[i]), .60)
                if h_[0] is not None:
                    self.fi[i] = len(got)
                    got.append(h_[0][:])
            if got:
                self.fx = np.array(got, np.float32)
        self.held = np.ones(N, np.uint8)
        self.edge = rim.astype(np.uint8)
        self.off = np.zeros((N, 3), np.float32)
        self.x = X + rng.normal(0, 2.5e-4, X.shape).astype(np.float32)
        self.v = np.zeros_like(X)
        self.pos = {}                                            # frame -> where the nodes are
        self.tyres = {}                                          # frame -> where the wheels are
        # how far a wheel can go before it's hard up against the cockpit: the gap behind it, and what's in between folds up
        self.room = []
        for w in self.wheels.astype(float):
            d = (X - w[:3]) * [1, -1 if w[1] > 0 else 1, 1]
            r_ = np.hypot(d[:, 1], d[:, 2])
            k = (np.abs(d[:, 0]) < w[4]) & (d[:, 1] > w[3] * .6) & (np.abs(d[:, 2]) < w[3] * .75) & (r_ > w[3] * .97)
            self.room.append(float(np.clip((np.percentile(r_[k], 3) - w[3] if k.sum() > 20 else .08) + .06, .08, .20)))
        self.seconds = 0.0

    # ------------------------------------------------------------ one hit
    def hit(self, R, wall, fps, at):
        """R, wall: from soft.collide; at: where on the car it was hit"""
        F = R["fine"]
        ns, N = len(F["p"]), len(self.X0)
        L = native.lib("sheet")
        if L is None:
            return False
        t0 = time.time()
        U = np.stack([soft.spread(self.body, d, self.X0) for d in F["d"]]).astype(np.float32)
        q, p = F["q"], F["p"]
        inv = q * [1, -1, -1, -1]
        dts = F["dt"]
        a = np.gradient(np.gradient(p, dts, axis=0), dts, axis=0)
        k = np.hanning(max(3, int(.02 / dts) | 1) + 2)[1:-1]
        a = np.stack([np.convolve(np.pad(a[:, c], len(k) // 2, mode="edge"), k / k.sum(), "valid") for c in range(3)], 1)
        a += [0, 0, 9.81]
        g = np.linalg.norm(a, axis=1, keepdims=True)
        a *= np.minimum(1, 45 * 9.81 / np.maximum(g, 1e-6))
        a = soft._rot(inv, a).astype(np.float32)
        far = np.abs(U).max(axis=(0, 2))
        near = np.linalg.norm(self.X0 - at, axis=1)
        act = np.zeros(N, bool)
        for w in self.wheels.astype(float):                      # and round the wheels that may be shoved about
            if np.linalg.norm((w[:3] - at)[:2]) < 1.6:
                act |= np.linalg.norm((self.X0 - w[:3])[:, 1:], axis=1) < w[3] + .42
        act &= np.abs(self.X0[:, 0]) > .35
        act |= (near < 1.35) | (far > .004) | (np.linalg.norm(self.x - self.X0, axis=1) > .01)
        for _ in range(4):                                       # and a hand's width around it
            e = act[self.E]
            act[self.E[e.any(1)]] = True
        ids = np.flatnonzero(act)
        new = -np.ones(N, int)
        new[ids] = np.arange(len(ids))
        es, hs = np.flatnonzero(act[self.E].all(1)), np.flatnonzero(act[self.H].all(1))
        rim = np.zeros(N, bool)
        e = act[self.E]
        rim[self.E[e.any(1) & ~e.all(1)]] = True
        rim = rim[ids]
        A = dict(X0=self.X0[ids], x=self.x[ids], v=self.v[ids], m=self.m[ids], E=new[self.E[es]].astype(np.int32), L00=self.L00[es], L0=self.L0[es], brk=self.brk[es], torn=self.torn[es],
                 H=new[self.H[hs]].astype(np.int32), kbh=self.kbh[hs], th0=self.th0[hs], thr=self.thr[hs], km=np.where(rim, 3e4, self.km[ids]).astype(np.float32),
                 fm=np.where(rim, 1e9, self.fm[ids]).astype(np.float32), eb=np.where(rim, 99, self.eb[ids]).astype(np.float32), off=self.off[ids], held=np.where(rim, 1, self.held[ids]).astype(np.uint8), edge=self.edge[ids], nin=self.nin[ids], gap=self.gap[ids], fi=self.fi[ids])
        A = {k: np.ascontiguousarray(z).copy() for k, z in A.items()}
        P = Par(nn=len(ids), ne=len(es), nh=len(hs), ns=ns, rec=F["per"], threads=native.THREADS, dt=2.8e-5, ke=4.0e5, ey=.007, cdamp=2.2, kb=0,
                thy=.10, kc=6.0e4, mu=.35, floor_z=float(self.body.lo[2] - .06), h=self.h, tyre_r=.30, tyre_h=.105, rail_half=0, rail_wave=0, box_x=0, box_y=0, box_top=.75, vmax=70)
        P.steps_per_sample = max(1, int(round(dts / P.dt)))
        P.dt = dts / P.steps_per_sample
        T, Nr, BC, BR = (np.zeros((ns, 3), np.float32) for _ in range(4))
        W = F["wall"]
        car = lambda w: soft._rot(inv[:, None], w - p[:, None]).astype(np.float32)
        if isinstance(wall, soft.Tyres):
            T = car(np.asarray(W))
            P.nt = T.shape[1]
        elif isinstance(wall, soft.Rail):
            u = np.asarray(W)
            T = car(wall.X0[None] - wall.nw[None, None] * [1, 1, 0] * u[..., None])
            Nr = soft._rot(inv, np.repeat((wall.nw * [1, 1, 0])[None], ns, 0))
            Nr[:, 2] = 0
            Nr = (Nr / np.linalg.norm(Nr, axis=1, keepdims=True)).astype(np.float32)
            P.nk, P.rail_half, P.rail_wave = T.shape[1], wall.half, 0.0 if wall.solid else .045
        else:
            c, r = W
            BC = car(np.asarray(c)[:, None])[:, 0]
            ax = np.stack([soft._rot(inv, soft._rot(np.asarray(r), np.repeat(np.eye(3)[i][None], ns, 0))) for i in range(3)], 2)      # columns: its axes in ours
            BR = ax.reshape(ns, 9).astype(np.float32)
            P.box_x, P.box_y = .97, 2.32
        nr = (ns - 1 + P.rec - 1) // P.rec + 1
        res = np.zeros((nr, len(ids), 3), np.float32)
        ptr = lambda z: z.ctypes.data_as(ctypes.c_void_p)
        self.wheel = wheelcrash.work_out(wall, F, [(w[:3], w[3], w[4]) for w in self.wheels.astype(float)], self.room)
        WH = np.repeat(self.wheels[None], ns, 0) if len(self.wheels) else np.zeros((ns, 1, 5), np.float32)
        for k, w in enumerate(self.wheel):
            WH[:, k, :3] += w["u"]
            WH[:, k, 4] = w["hw"] * np.cos(w["yaw"]) + w["R"] * .55 * np.abs(np.sin(w["yaw"]))
        keep = [np.ascontiguousarray(z, np.float32) for z in (U[:, ids], a, T, Nr, BC, BR, WH)]
        P.nw = len(self.wheels)
        P.nf = len(self.fx)
        FU = np.stack([soft.spread(self.body, d, self.fx) for d in F["d"]]).astype(np.float32) if P.nf else np.zeros((1, 3), np.float32)
        fx = np.ascontiguousarray(self.fx if P.nf else np.zeros((1, 3), np.float32), np.float32)
        n_ = L.sheet_run(ctypes.byref(P), *[ptr(A[k]) for k in "X0 x v m E L00 L0 brk torn H kbh th0 thr km fm eb off held edge nin gap".split()], *[ptr(z) for z in keep], ptr(A["fi"]), ptr(fx), ptr(FU), ptr(res))
        for k in ("x", "off", "held", "edge"):
            getattr(self, k)[ids] = A[k]
        self.L0[es], self.torn[es], self.th0[hs] = A["L0"], A["torn"], A["th0"]
        out = np.repeat(self.x[None], nr, 0)
        out[:, ids] = res
        self.part = len(ids)
        for f, z in zip(R["frames"], out):
            self.pos[int(f)] = z
        for j, f in enumerate(R["frames"]):
            i = min(ns - 1, j * F["per"])
            self.tyres[int(f)] = [(s["c"], s["R"], s["hw"], s["u"][i], float(s["yaw"][i]), float(s["lean"][i]), float(s["rim"][i] + s["tyre"][i]), s["way"]) for s in self.wheel if s["hit"]]
        self.last = out[-1]
        self.v[:] = 0
        self.seconds += time.time() - t0
        self.ok = n_ > 0
        return self.ok

    # ------------------------------------------------------------ and what follows it
    def finish(self, D):
        """after the last hit. D: how far the structure's masses have moved on every frame"""
        self.D = D
        self.frames = np.array(sorted(self.pos))
        t = self.t
        self.live = ~self.torn.astype(bool)[self.te].any(1)
        T = t[self.live]
        self.T = T
        self.tree = BVHTree.FromPolygons(self.X0.tolist(), T.tolist(), all_triangles=True)
        self.n0 = _normals(self.X0.astype(float), T)
        e = self.E[~self.torn.astype(bool)]
        self.near_ = np.r_[e, e[:, ::-1]]
        # pieces that came away altogether and flew off inside this sum: they're folded up out of sight (the loose ones are crash.py's)
        lab = np.arange(len(self.X0))
        for _ in range(400):
            m = lab[T].min(1)
            new = lab.copy()
            for c in range(3):
                np.minimum.at(new, T[:, c], m)
            new = new[new]
            if (new == lab).all():
                break
            lab = new
        held = np.zeros(len(lab), bool)
        np.logical_or.at(held, lab, self.held.astype(bool) | (np.linalg.norm(self.last - self.X0, axis=1) < .02))
        size = np.bincount(lab, minlength=len(lab))
        self.gone = ~held[lab] & (size[lab] > 1)
        self._r = {}

    def turns(self, f):
        """how every node's surroundings have turned by frame f (3x3 each)"""
        if f in self._r:
            return self._r[f]
        x, X = self.pos[f].astype(float), self.X0.astype(float)
        a, b = self.near_.T
        dx, dX = x[b] - x[a], X[b] - X[a]
        n = _normals(x, self.T)
        C = np.zeros((len(X), 9))
        for i in range(3):
            for j in range(3):
                C[:, 3 * i + j] = np.bincount(a, dx[:, i] * dX[:, j], len(X)) + 2 * self.h ** 2 * n[:, i] * self.n0[:, j]
        u, _s, vt = np.linalg.svd(C.reshape(-1, 3, 3))
        d = np.sign(np.linalg.det(u @ vt))
        u[:, :, 2] *= d[:, None]
        R = u @ vt
        if len(self._r) > 40:
            self._r.clear()
        self._r[f] = R
        return R

    def attach(self, p, by=None, reach=.07):
        """which triangle of the skin each place p goes with: (its three nodes, their shares, how much it listens to the skin)"""
        q = p if by is None else by
        N = len(q)
        tri, share, k = np.zeros((N, 3), int), np.zeros((N, 3)), np.zeros(N)
        lo, hi = self.X0.min(0) - reach, self.X0.max(0) + reach
        X = self.X0.astype(float)
        idx = np.flatnonzero(((q > lo) & (q < hi)).all(1))
        g, fn = np.zeros((N, 3)), self.tree.find_nearest
        for i in idx:
            loc, _n, j, d = fn(Vector(q[i]), reach)
            if loc is None:
                continue
            tri[i] = self.T[j]
            g[i] = loc
            k[i] = d
        on = tri.any(1)
        a, b, c = (X[tri[on, i]] for i in range(3))
        v0, v1, v2 = b - a, c - a, g[on] - a
        d00, d01, d11, d20, d21 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1), (v2 * v0).sum(1), (v2 * v1).sum(1)
        de = np.maximum(d00 * d11 - d01 ** 2, 1e-14)
        v = (d11 * d20 - d01 * d21) / de
        w = (d00 * d21 - d01 * d20) / de
        s = np.clip(np.c_[1 - v - w, v, w], 0, 1)
        s = s * s * (3 - 2 * s) + 1e-6
        share[on] = s / s.sum(1, keepdims=True)
        z = np.clip((reach - k) / (reach * .55), 0, 1)
        k = np.where(on, z * z * (3 - 2 * z), 0)
        return tri, share, k

    def move(self, p, f, at=None):
        """how far the places p (car's axes) have moved on frame f, clear of the wheels"""
        d = self._move(p, f, at)
        if len(self.frames) and f >= self.frames[0]:
            for W in self.tyres.get(int(self.frames[np.searchsorted(self.frames, f, "right") - 1]), ()):
                d = wheelcrash.outside(p + d, p, W) - p
        return d

    def _move(self, p, f, at=None):
        base = soft.spread(self.body, self.D[f].astype(float), p)
        if not len(self.frames) or f < self.frames[0]:
            return base
        f = int(self.frames[np.searchsorted(self.frames, f, "right") - 1])
        tri, share, k = at if at is not None else self.attach(p)
        on = np.flatnonzero(k > 0)
        if not len(on):
            return base
        R, x, X = self.turns(f), self.pos[f].astype(float), self.X0.astype(float)
        to = np.zeros((len(on), 3))
        for c in range(3):
            i = tri[on, c]
            to += share[on, c][:, None] * (x[i] + np.einsum("nij,nj->ni", R[i], p[on] - X[i]))
        out = base.copy()
        out[on] = base[on] * (1 - k[on])[:, None] + (to - p[on]) * k[on][:, None]
        away = self.gone[tri[on]].any(1) & (np.linalg.norm(out[on], axis=1) > .30)
        out[on[away]] = [0, 0, 0] - p[on[away]] + [0, 0, .35]
        return out

    def knots(self, first, last, most=14, err=.004):
        """the frames whose shapes, faded from one to the next, tell it all within err"""
        fr = [f for f in range(first, last + 1)]
        some = np.random.default_rng(1).choice(len(self.X0), min(len(self.X0), 6000), replace=False)
        fs = self.frames
        g = [self.pos[int(fs[max(0, np.searchsorted(fs, f, "right") - 1)])][some] if f >= fs[0] else self.X0[some] for f in fr]
        A = np.array(g).reshape(len(fr), -1)
        use = [0, len(fr) - 1]
        while len(use) < most:
            use.sort()
            worst, who = err, None
            for a, b in zip(use[:-1], use[1:]):
                if b - a < 2:
                    continue
                w = (np.arange(a + 1, b) - a)[:, None] / (b - a)
                d = np.abs(A[a + 1:b] - (A[a] * (1 - w) + A[b] * w))
                e = np.partition(d, -30, axis=1)[:, -30]
                if e.max() > worst:
                    worst, who = float(e.max()), a + 1 + int(e.argmax())
            if who is None:
                break
            use.append(who)
        return [fr[i] for i in sorted(set(use))]


def _normals_kept(me):
    nr = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nr)
    at = me.attributes.new("lmu_sn", "FLOAT_VECTOR", "CORNER")
    at.data.foreach_set("vector", nr)


def _normals_back(me):
    at = me.attributes.get("lmu_sn")
    nr = np.empty(len(me.loops) * 3, np.float32)
    at.data.foreach_get("vector", nr)
    me.attributes.remove(at)
    nr = nr.reshape(-1, 3)
    nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-6)
    if len(nr):
        me.normals_split_custom_set(nr.tolist())


def follow(S, skin, n, animate, in_car_points, stiff=()):
    """S: [(object, its places in the car's axes, matrix)]. Every mesh gets the skin's shapes, finer where big faces have to bend, cut
    where the skin has ripped."""
    big = np.abs(skin.D).reshape(n, -1).max(1)
    live = np.flatnonzero(big > 1e-4)
    first = int(min(live[0] if len(live) else n - 1, skin.frames[0])) if len(skin.frames) else 0
    ch = np.flatnonzero(np.abs(np.diff(skin.D[first:].reshape(n - first, -1), axis=0)).max(1) > 1e-5)
    last = int(min(n - 1, max(first + (ch[-1] + 1 if len(ch) else 0), skin.frames[-1])))
    first = max(0, first - 1)
    kn = skin.knots(first, last)
    done = 0
    for o, p, m in S:
        me = o.data
        if not len(me.polygons):
            continue
        if me.users > 1:
            me = o.data = me.copy()
        at = skin.attach(p) if not (o.name.startswith("lmu_frame") or o.name in stiff) else (np.zeros((len(p), 3), int), np.zeros((len(p), 3)), np.zeros(len(p)))
        end = np.max([np.linalg.norm(skin.move(p, f, at), axis=1) for f in kn[1:]], 0)
        if end.max() < 1.5e-3:
            continue
        inv = np.linalg.inv(m[:3, :3]).T
        if not me.shape_keys and not (o.name.startswith("lmu_frame") or o.name in stiff):
            # big faces that have to bend are cut finer
            ed = np.empty(len(me.edges) * 2, np.int32)
            me.edges.foreach_get("vertices", ed)
            ed = ed.reshape(-1, 2)
            q = p
            cut = False
            for _ in range(4):
                L = np.linalg.norm(q[ed[:, 0]] - q[ed[:, 1]], axis=1)
                long_ = np.flatnonzero((L > .042) & (np.maximum(end[ed[:, 0]], end[ed[:, 1]]) > .012))
                if len(long_) < 1 or len(long_) > 60000:
                    break
                if not cut:
                    _normals_kept(me)
                    cut = True
                bm = bmesh.new()
                bm.from_mesh(me)
                bm.edges.ensure_lookup_table()
                if any(len(f.verts) > 3 for f in bm.faces):
                    pass
                bmesh.ops.subdivide_edges(bm, edges=[bm.edges[i] for i in long_], cuts=1, use_grid_fill=False)
                bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
                bm.to_mesh(me)
                bm.free()
                q = in_car_points(o, m)
                at = skin.attach(q)
                end = np.max([np.linalg.norm(skin.move(q, f, at), axis=1) for f in kn[1:]], 0)
                ed = np.empty(len(me.edges) * 2, np.int32)
                me.edges.foreach_get("vertices", ed)
                ed = ed.reshape(-1, 2)
            # faces across a rip go with one side of it
            d = skin.move(q, kn[-1], at)
            L = np.linalg.norm(q[ed[:, 0]] - q[ed[:, 1]], axis=1)
            L1 = np.linalg.norm((q + d)[ed[:, 0]] - (q + d)[ed[:, 1]], axis=1)
            bad = np.flatnonzero((L1 > 1.45 * L) & (L1 - L > .007))
            lone = None
            if len(bad):
                if not cut:
                    _normals_kept(me)
                    cut = True
                bm = bmesh.new()
                bm.from_mesh(me)
                bm.edges.ensure_lookup_table()
                lay = bm.faces.layers.int.new("lmu_rip")
                fs = {f for i in bad for f in bm.edges[i].link_faces}
                for f in fs:
                    f[lay] = 1
                bmesh.ops.split_edges(bm, edges=list({e for f in fs for e in f.edges}))
                bm.to_mesh(me)
                bm.free()
                q = in_car_points(o, m)
                at = skin.attach(q)
                r = np.empty(len(me.polygons), np.int32)
                me.attributes["lmu_rip"].data.foreach_get("value", r)
                me.attributes.remove(me.attributes["lmu_rip"])
                ls, lt = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32)
                me.polygons.foreach_get("loop_start", ls)
                me.polygons.foreach_get("loop_total", lt)
                lv = np.empty(len(me.loops), np.int32)
                me.loops.foreach_get("vertex_index", lv)
                c = np.empty(len(me.polygons) * 3, np.float32)
                me.polygons.foreach_get("center", c)
                c = c.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
                w = np.flatnonzero(r)
                by = skin.attach(c[w])
                fv = np.repeat(np.arange(len(w)), lt[w])
                vs = lv[np.concatenate([np.arange(s, s + k) for s, k in zip(ls[w], lt[w])])]
                for a_, b_ in zip(at, by):
                    a_[vs] = b_[fv]
            if cut:
                _normals_back(me)
            p = q
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        if not me.shape_keys:
            o.shape_key_add(name="Basis", from_mix=False)
        for j, f in enumerate(kn[1:], 1):
            d = skin.move(p, f, at)
            sk = o.shape_key_add(name=f"skin_{j}", from_mix=False)
            sk.data.foreach_set("co", (co + d @ inv).astype(np.float32).ravel())
            sk.slider_min, sk.slider_max = 0, 1
            fr = np.arange(n)
            v = np.interp(fr, [kn[j - 1], f, kn[j + 1] if j + 1 < len(kn) else f + 1], [0, 1, 0 if j + 1 < len(kn) else 1])
            if j + 1 == len(kn):
                v[f:] = 1
            animate(me.shape_keys, f'key_blocks["{sk.name}"].value', [v.tolist()], np.arange(1, n + 1, dtype=np.float32))
        done += 1
    return done
