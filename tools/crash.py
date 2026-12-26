"""Crashes. The replay has the car's true way through a hit; everything it doesn't have is worked out here: bodywork crushed
flat along what it hit, pieces torn off that fly, bounce and skid, a tyre squashed against the wall and flat afterwards with its
wheel knocked askew, and a barrier pushed in.  LMU_CRASH scales it (0 = off).
Car axes: x across, -y forwards, z up."""
import math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

import soft

NOT_BODY = re.compile(r"COCKPIT|DRIVER|HELMET|WHEEL|[LR][FR](TIRE|TYRE|SPINDLE)|DISPLAYPANEL|SEAT", re.I)
LAMP = re.compile(r"light|lamp|glo_", re.I)
SOFT = re.compile(r"ty[ri]e|tire|barrier|armco|rail|guard|tecpro|foam|hay", re.I)


# ------------------------------------------------------------------ small maths (many at once)
def qmul(a, b):
    w, x, y, z = np.moveaxis(a, -1, 0)
    W, X, Y, Z = np.moveaxis(b, -1, 0)
    return np.stack([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W], -1)


def qrot(q, v):
    t = 2 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


CONJ = np.array([1, -1, -1, -1.0])


def _curves(idb):
    import car_life
    return car_life.curves(idb)


def path_of(root, n):
    """where the car is and how it stands, every frame"""
    P, Q = np.zeros((n, 3)), np.tile([1.0, 0, 0, 0], (n, 1))
    P[:], Q[:] = root.location, root.rotation_quaternion
    for f in _curves(root):
        a = P if f.data_path == "location" else Q if f.data_path == "rotation_quaternion" else None
        if a is not None:
            a[:, f.array_index] = [f.evaluate(i + 1) for i in range(n)]
    return P, Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)


def give(i, f, fps, t1=.085):
    """0 before the hit, 1 once everything has gone as far as it goes"""
    a = np.clip((i - f + .5) / max(1.5, t1 * fps), 0, 1)
    return a * (2 - a)


# ------------------------------------------------------------------ finding the hits
def find_hits(P, fps):
    """[(frame, change of velocity, speed before)]: harder than tyres and brakes manage"""
    n = len(P)
    w = max(1, int(round(.10 * fps)))
    if n < 6 * w:
        return []
    d = np.diff(P[:, :2], axis=0) * fps
    c = np.concatenate([np.zeros((1, 2)), np.cumsum(d, axis=0)])
    mean = (c[w:] - c[:-w]) / w                              # mean[i]: velocity over frames i .. i+w
    gap = max(1, int(round(.03 * fps)))
    dv = np.zeros((n, 2))
    lo, hi = w + gap, n - w - gap - 1
    for i in range(lo, hi):
        dv[i] = mean[i + gap] - mean[i - gap - w]
    s = np.linalg.norm(dv, axis=1)
    bad = np.flatnonzero(np.linalg.norm(d, axis=1) > 115)
    for i in bad:
        s[max(0, i - 2 * w):i + 2 * w + 2] = 0
    need = 34 * (w + 2 * gap) / fps + 1.2                    # about 3.5 g of tyres, and a bit
    out, i = [], 0
    while i < n:
        if s[i] > need:
            e = min(n, i + int(.6 * fps))
            m = i + int(s[i:e].argmax())
            out.append((m, np.array([*dv[m], 0.0]), float(np.linalg.norm(mean[max(0, m - gap - w)]))))
            i = e
        else:
            i += 1
    return out


class Walls:
    """what stands up beside the road, near the cars"""

    def __init__(self, track_objs):
        self.parts = []
        for o in track_objs:
            try:
                if o is None or o.type != "MESH" or not len(o.data.polygons) or o.hide_render or o.name.startswith(("lmu_", "car_", "fx_")):
                    continue
                b = np.array([o.matrix_world @ Vector(c) for c in o.bound_box])
            except ReferenceError:
                continue
            self.parts.append([b.min(0), b.max(0), o, None])
        self.box = np.array([[*q[0], *-q[1]] for q in self.parts], float).reshape(-1, 6)      # lowest corner, minus the highest

    def near(self, p, r):
        if len(self.parts):
            x, y, z = float(p[0]), float(p[1]), float(p[2])
            for i in np.flatnonzero((self.box < (x + r, y + r, z + r, r - x, r - y, r - z)).all(1)):
                part = self.parts[i]
                lo, hi, o, t = part
                if t is None:
                    me = o.data
                    me.calc_loop_triangles()
                    M = np.array(o.matrix_world)
                    v = np.empty(len(me.vertices) * 3, np.float32)
                    me.vertices.foreach_get("co", v)
                    v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                    f = np.empty(len(me.loop_triangles) * 3, np.int32)
                    me.loop_triangles.foreach_get("vertices", f)
                    f = f.reshape(-1, 3)
                    k = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                    a = np.linalg.norm(k, axis=1)
                    c = v[f].mean(1)
                    big = np.ptp(v[f], axis=1).max(1)
                    up = (np.abs(k[:, 2]) < .45 * np.maximum(a, 1e-9)) & (np.linalg.norm(c - p, axis=1) < 260 + big)
                    part[3] = t = BVHTree.FromPolygons(v.tolist(), f[up].tolist(), all_triangles=True) if up.any() else False
                if t:
                    yield o, t

    def around(self, p, r):
        return [o for o, t in list(self.near(np.asarray(p), r)) if t.find_nearest(Vector(p), r)[0] is not None]

    def nearest(self, p, r):
        best = None
        for o, t in self.near(np.asarray(p), r):
            h = t.find_nearest(Vector(p), r)
            if h[0] is not None and (best is None or h[3] < best[1]):
                best = (np.array(h[0]), h[3], np.array(h[1]), o)
        return best

    def ray(self, p, d, r):
        best = None
        for o, t in self.near(np.asarray(p), r):
            h = t.ray_cast(Vector(p), Vector(d), r)
            if h[0] is not None and (best is None or h[3] < best[1]):
                best = (np.array(h[0]), h[3], np.array(h[1]), o)
        return best


# ------------------------------------------------------------------ the car's outside
def in_car(o, root):
    m = np.eye(4)
    while o and o != root:
        m = np.array(o.matrix_parent_inverse @ o.matrix_basis if o.parent else o.matrix_basis) @ m
        o = o.parent
    return m


def skin(root, objs):
    """[(object, its vertices in the car's axes, matrix)] of all that can bend"""
    out = []
    for o in objs:
        if o.type != "MESH" or not len(o.data.vertices) or o.name.startswith("fx_"):
            continue
        up, bad = o, False
        while up and up != root:
            bad |= bool(NOT_BODY.match(up.name))
            up = up.parent
        if bad or (o.hide_render and not _curves(o)):
            continue
        m = in_car(o, root)
        v = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", v)
        p = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        if np.abs(p).max() < 4:
            out.append((o, p, m))
    return out


def hull(S):
    """a few hundred points spread over the outside of the body, below the roof"""
    p = np.concatenate([a for _, a, _ in S])
    lo, hi = np.percentile(p, .2, 0), np.percentile(p, 99.8, 0)
    p = p[(p[:, 2] > lo[2] + .08) & (p[:, 2] < lo[2] + 1.0) & (p >= lo - .02).all(1) & (p <= hi + .02).all(1)]
    an = np.arctan2(p[:, 0] / max(.1, hi[0]), p[:, 1] / max(.1, hi[1]))
    key = np.floor((an + math.pi) / (2 * math.pi) * 90).astype(int) * 6 + np.clip(((p[:, 2] - lo[2]) / .18).astype(int), 0, 5)
    r = np.hypot(p[:, 0] / hi[0], p[:, 1] / hi[1])
    o = np.lexsort((-r, key))
    return p[o[np.unique(key[o], return_index=True)[1]]], lo, hi


def crush(p, at, nrm, depth, lo, seed):
    """How far each place on the car moves when a flat thing with normal `nrm` (into the car) has gone in `depth` at `at`:
    squeezed towards the car over a zone, folding as it goes."""
    n = nrm
    s = (p - at) @ n                                          # 0 = the outermost skin where it was hit, + = further in
    zone = .22 + 2.6 * depth
    t1 = np.cross([0, 0, 1.0], n)
    t1 /= max(1e-6, np.linalg.norm(t1))
    a, b = (p - at) @ t1, p[:, 2] - at[2]
    wide = np.exp(-(np.maximum(0, np.abs(a) - .35 - 1.6 * depth) / (.18 + .5 * depth)) ** 2)      # further along it only brushes past
    high = np.exp(-(np.maximum(0, np.abs(b) - .40) / .30) ** 2)
    s0 = np.maximum(s, -.9)
    new = zone - (zone - s0) * zone / (zone + depth)
    move = np.where(s0 < zone, new - s0 + 0.0, 0.0)
    move = np.clip(move, 0, None)
    # the outermost skin ends on the wall: `depth` further in than it was
    u = move * wide * high
    rng = np.random.default_rng(seed)
    k = rng.uniform(5, 15, (6, 3)) * rng.choice([-1, 1], (6, 3))
    ph = rng.uniform(0, 6.28, 6)
    fold = np.sin(p @ k.T + ph)                               # sharp creases rather than waves
    fold = (np.sign(fold) * np.abs(fold) ** .5).sum(1) / 6
    fold2 = np.sin(p @ (k[::-1] * 1.7).T + ph + 1).sum(1) / 6
    f = np.clip(u, 0, .25)
    out = u[:, None] * n + (fold * f * .30)[:, None] * n + (fold2 * f * .28)[:, None] * t1
    out[:, 2] += fold2 * f * .22 + f * .10                     # a bonnet pushed back rides up
    low = p[:, 2] + out[:, 2] < lo[2] + .01
    out[low, 2] = np.maximum(0, lo[2] + .01 - p[low, 2])
    return out


def _key(sk, me, vals, n, animate):
    sk.slider_min, sk.slider_max = -2, 2
    animate(me.shape_keys, f'key_blocks["{sk.name}"].value', [list(map(float, vals))], np.arange(1, n + 1, dtype=np.float32))


def bend(S, field, vals, name, n, animate):
    """the same push on every part, so nothing comes apart at the joints"""
    done = 0
    for o, p, m in S:
        d = field(p)
        if np.abs(d).max() < 1.5e-3:
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        if not me.shape_keys:
            o.shape_key_add(name="Basis", from_mix=False)
        sk = o.shape_key_add(name=name, from_mix=False)
        sk.data.foreach_set("co", (co.reshape(-1, 3) + d @ np.linalg.inv(m[:3, :3]).T).astype(np.float32).ravel())
        _key(sk, me, vals, n, animate)
        done += 1
    return done


# ------------------------------------------------------------------ pieces of bodywork
def _part(o, faces, name):
    """a copy of o with only these faces, its shading as it was"""
    import bmesh
    c = o.copy()
    c.data = o.data.copy()
    c.name = name
    if c.data.shape_keys:
        c.shape_key_clear()
    c.animation_data_clear()
    for col in o.users_collection:
        col.objects.link(c)
    _keep(c, faces)
    return c


def _keep(o, faces):
    import bmesh
    me = o.data
    nr = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nr)
    at = me.attributes.new("lmu_nrm", "FLOAT_VECTOR", "CORNER")
    at.data.foreach_set("vector", nr)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    keep = np.zeros(len(bm.faces), bool)
    keep[faces] = True
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(~keep)], context="FACES")
    bm.to_mesh(me)
    bm.free()
    at = me.attributes.get("lmu_nrm")
    nr = np.empty(len(me.loops) * 3, np.float32)
    at.data.foreach_get("vector", nr)
    me.attributes.remove(at)
    if len(me.loops):
        me.normals_split_custom_set(nr.reshape(-1, 3).tolist())


def tear(S, hits, rng):
    """Choose patches of the outside near the hits and cut them out: [(object with the patch as it was, hit number, [pieces])].
    The hole stays covered by the patch until the hit."""
    out = []
    for h, hit in enumerate(hits):
        if hit["v"] < 5.5:
            continue
        want = int(np.clip((hit["v"] - 4) * .9, 2, 14))
        cand = []
        for o, p, m in S:
            me = o.data
            if len(me.polygons) < 30 or o.name.startswith("lmu_") or re.search(r"glass|window|light|lamp|cage|chassis|engine|susp|floor", o.name, re.I):
                continue
            c = np.empty(len(me.polygons) * 3, np.float32)
            me.polygons.foreach_get("center", c)
            c = c.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
            nn = np.empty(len(me.polygons) * 3, np.float32)
            me.polygons.foreach_get("normal", nn)
            nn = nn.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            s = (c - hit["at"]) @ hit["n"]
            t = np.linalg.norm(np.cross(c - hit["at"], hit["n"]), axis=1)
            ok = (s < .16 + hit["depth"]) & (t < .55 + 1.5 * hit["depth"]) & (nn @ hit["n"] < .1)
            if ok.sum() > 6:
                cand.append((o, np.flatnonzero(ok), c, m))
        if not cand:
            continue
        cand.sort(key=lambda x: -len(x[1]))
        o, f, c, m = cand[0]                                    # the panel that took most of it
        k = min(want, max(1, len(f) // 5))
        seeds = c[f][rng.choice(len(f), k, replace=False)]
        d = np.linalg.norm(c[f][:, None] - seeds[None], axis=2) * rng.uniform(.8, 1.25, k)
        size = np.where(rng.random(k) < .3, rng.uniform(.16, .30, k), rng.uniform(.06, .16, k))
        if hit["v"] > 11:                                       # a whole corner of the bumper in one piece
            size[0] = rng.uniform(.34, .55)
            d[:, 0] *= .7
        who = d.argmin(1)
        who[d.min(1) > size[who]] = -1
        groups = [f[who == j] for j in range(k) if (who == j).sum() >= 2]
        if not groups:
            continue
        pieces = [_part(o, g, f"lmu_shard_{h}_{j}") for j, g in enumerate(groups)]
        gone = np.concatenate(groups)
        cover = _part(o, gone, f"lmu_cover_{h}")
        rest = np.ones(len(o.data.polygons), bool)
        rest[gone] = False
        if o.data.users > 1:
            o.data = o.data.copy()
        keys = o.data.shape_keys
        act = keys.animation_data.action if keys and keys.animation_data else None
        if keys:                                                # the movements it already had go along with what's left and the cover
            import bmesh
            for ob, sel in ((o, rest),):
                _cut_with_keys(ob, sel)
        else:
            _keep(o, np.flatnonzero(rest))
        out.append((o, cover, h, pieces, m))
    return out


def panel_boxes(W, lo, hi):
    """Where a car's panels are, from where its wheels sit: name -> (lowest corner, highest corner, how far its mounts let it be
    pushed before it goes, which way its skin looks or None). Car axes: x across, -y forwards, z up."""
    fr = [w for w in W.values() if w[1][1] < 0]
    re_ = [w for w in W.values() if w[1][1] >= 0]
    if not fr or not re_:
        return {}
    yf, yr = np.mean([w[1][1] for w in fr]), np.mean([w[1][1] for w in re_])
    R = np.mean([w[2] for w in W.values()])
    hub = np.mean([w[1][2] for w in W.values()])
    big = 9.0
    x = hi[0]
    out = {
        "front bumper": ((-big, -big, -big), (big, yf - 1.12 * R, hub + .30), .15, None),
        "rear bumper": ((-big, yr + 1.12 * R, -big), (big, big, hub + .42), .15, None),
        "bonnet": ((-.62 * x, yf - 1.02 * R, hub + .12), (.62 * x, yf + 1.35 * R, hub + .75), .20, "up"),
        "boot lid": ((-.62 * x, yr + .25 * R, hub + .42), (.62 * x, big, hub + .95), .22, "up")}
    for nm, s_ in (("left", 1), ("right", -1)):
        a = lambda u, v: (min(s_ * u, s_ * v), max(s_ * u, s_ * v))
        (x0, x1), (x2, x3) = a(.62 * x, big), a(.70 * x, big)
        out[nm + " front wing"] = ((x0, yf - 1.10 * R, hub + .06), (x1, yf + 1.10 * R, hub + .75), .17, None)
        out[nm + " door"] = ((x2, yf + 1.35 * R, hub - .12), (x3, yf + 1.35 * R + 1.05, hub + .36), .20, None)
        out[nm + " sill"] = ((x2, yf + 1.20 * R, -big), (x3, yr - 1.20 * R, hub - .12), .16, None)
    return out


REAL = {"front bumper": r"^(nose|splitter|dive plane)", "bonnet": r"^bonnet", "rear bumper": r"^rear bumper", "boot lid": r"^rear deck", "left door": r"^door( blade)? left|^door left", "right door": r"^door( blade)? right",
        "left front wing": r"^front fender left", "right front wing": r"^front fender right", "left sill": r"^side skirt left", "right sill": r"^side skirt right", "left rear corner": r"^rear (corner|louvre) left", "right rear corner": r"^rear (corner|louvre) right"}


def real_panels(S, skin_, n, rng, hard=10.0, most=6):
    """The body's own panels (carparts.py) that lost their fasteners in the crash: [(name, frame, [(object, cover, piece, matrix)])]"""
    import carparts
    body_ = next(((o, p, m) for o, p, m in S if re.search(r"body", o.name, re.I) and len(o.data.polygons) > 4000), None)
    if body_ is None:
        return None
    o, p, m = body_
    lab, info = carparts.panels(o, world=(p,))
    at = skin_.wheels[:, :3].mean(0) - [0, 0, .295]               # (names go by where things are from the wheels)
    nm = carparts.name_gt({k: (a_, l_ - at, h_ - at, c_ - at) for k, (a_, l_, h_, c_) in info.items()})
    if not any(v.startswith("Bonnet") for v in nm.values()) or not any(v.startswith("Nose") for v in nm.values()):
        print("crash: no telling its panels apart: " + ", ".join(sorted(nm.values())[:12]), flush=True)
        return None                                              # (not a body whose panels can be told apart)
    _u, inv = np.unique(lab, return_inverse=True)                # the skin counts them in this order, from 1
    end = np.linalg.norm(skin_.last - skin_.X0, axis=1)
    cand = []
    for name, rx in REAL.items():
        who = [k for k, q in enumerate(_u) if re.search(rx, nm[int(q)], re.I)]
        if not who:
            continue
        on = np.isin(skin_.panel, [k + 1 for k in who])
        if on.sum() < 12:
            continue
        loose, far = float((skin_.held[on] == 0).mean()), float(np.sort(end[on])[-max(4, on.sum() // 3):].mean())      # (the third of it that was hit hardest)
        seam = skin_.seam & (on[skin_.E[:, 0]] != on[skin_.E[:, 1]])
        open_ = float(skin_.torn[seam].mean()) if seam.any() else 1.0
        score = loose * .9 + open_ * .6 + min(far / .24, 1.15) * .72
        cand.append((score, name, who, on, loose, open_, far))
    print("crash: panels " + ", ".join(f"{c[1]} {c[0]:.2f} (off its mounts {c[4]:.0%}, gap open {c[5]:.0%}, moved {c[6] * 100:.0f} cm)" for c in sorted(cand, reverse=True)[:6]), flush=True)
    out = []
    go = [c for c in sorted(cand, reverse=True) if c[0] > np.clip(1.0 - .037 * hard, .30, .80)][:most]      # (the harder it was hit, the less it takes)
    if not go:
        return out
    if o.data.users > 1:
        o.data = o.data.copy()
    left = inv.ravel().copy()
    for score, name, who, on, *_ in go:
        mv = {f: float(np.median(np.linalg.norm(x[on] - skin_.X0[on], axis=1))) for f, x in skin_.pos.items()}
        top = max(mv.values())
        f = min((f for f, d in mv.items() if d > .55 * top), default=max(mv)) + 1
        sel = np.flatnonzero(np.isin(left, who))
        if len(sel) < 8:
            continue
        a, b = p[_corners(o, sel)].min(0), p[_corners(o, sel)].max(0)
        piece, cover = _part(o, sel, f"lmu_panel_{name.replace(' ', '_')}"), _part(o, sel, f"lmu_cover_{name.replace(' ', '_')}")
        rest = np.ones(len(o.data.polygons), bool)
        rest[sel] = False
        _keep(o, np.flatnonzero(rest))
        left = left[rest]
        got = [(o, cover, piece, m)]
        S2 = [(q, _car_points(q, k), k) for q, _p, k in S]
        got += _bits_in(S2, a, b, name)
        out.append((name, int(np.clip(f, 1, n - 3)), got))
        p = _car_points(o, m)
    return out


def _corners(o, faces):
    from bodywork import _polys
    ls, lt, _m, lv = _polys(o.data)
    k = np.zeros(len(ls), bool)
    k[faces] = True
    return lv[np.repeat(k, lt)]


def _bits_in(S, a, b, name):
    """what's fixed to a panel goes with it: lamps, grilles, tow loops, stickers: whole pieces that lie inside it"""
    from bodywork import _islands, _polys
    out = []
    a, b = np.asarray(a) - .02, np.asarray(b) + .02
    for o, p, m in S:
        if not len(o.data.polygons) or re.search(r"glass|window|cage|engine|susp|int_|rwing|_wing|frame|wiper|driver|belt|seat", o.name, re.I) or re.search(r"body", o.name, re.I) and len(o.data.polygons) > 4000:
            continue
        if not ((p > a) & (p < b)).all(1).any():
            continue
        ls, lt, _mi, lv = _polys(o.data)
        f = np.repeat(np.arange(len(ls)), lt)
        lab = _islands(p, ls, lt, lv, np.ones(len(ls), bool))
        lo, hi = np.full((len(ls), 3), 99.0), np.full((len(ls), 3), -99.0)
        np.minimum.at(lo, lab[f], p[lv])
        np.maximum.at(hi, lab[f], p[lv])
        if "bumper" in name:
            on = ((lo > a) & (hi < b)).all(1)
        else:                                                    # a lid: only what sits right on it
            on = ((lo > a) & (hi < b)).all(1) & (hi[:, 2] - lo[:, 2] < .06)
        sel = np.flatnonzero(on[lab])
        if not len(sel) or len(sel) == len(ls) and len(ls) > 3000:
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        piece, cover = (_part(o, sel, f"lmu_{w}_{name.replace(' ', '_')}_bits") for w in ("panel", "cover"))
        _keep(o, np.setdiff1d(np.arange(len(ls)), sel))
        out.append((o, cover, piece, m))
    return out


def panels(S, body, D, W, lo, hi, n, rng, most=5, skin_=None, hard=10.0):
    """Whole panels whose mounts gave way: cut out along straight lines. [(name, frame, [(object, cover, piece, matrix)])]"""
    import bmesh
    if skin_ is not None:
        try:
            got = real_panels(S, skin_, n, rng, hard)
            if got is not None:
                return got
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"crash: real panels: {type(e).__name__} {e}", flush=True)
    out = []
    X = body.X0
    for name, (a, b, give_, way) in panel_boxes(W, lo, hi).items():
        a, b = np.array(a), np.array(b)
        on = ((X > a - .05) & (X < b + .05)).all(1) & ~body.core
        if on.sum() < 6:
            continue
        push = np.linalg.norm(D[:, on], axis=2)
        far = np.sort(push, axis=1)[:, -max(4, on.sum() // 3):].mean(1)       # (the third of it that was hit hardest)
        lim = give_ * rng.uniform(.85, 1.25)
        if far.max() < lim or len(out) >= most:
            continue
        f = int(np.argmax(far > lim))
        got = []
        for o, p, m in S:
            if re.search(r"glass|window|light|lamp|led|cage|chassis|engine|susp|floor|aerial|wiper|rwing|_wing|plate|cable|tow", o.name, re.I) or LAMP.search(o.name) or len(o.data.polygons) < 12:
                continue
            inside = ((p > a) & (p < b)).all(1)
            if inside.sum() < 4:
                continue
            me = o.data
            if me.users > 1:
                me = o.data = me.copy()
            nr = np.empty(len(me.loops) * 3, np.float32)
            me.corner_normals.foreach_get("vector", nr)
            at = me.attributes.new("lmu_cn", "FLOAT_VECTOR", "CORNER")
            at.data.foreach_set("vector", nr)
            bm = bmesh.new()
            bm.from_mesh(me)
            inv = np.linalg.inv(m)
            N_ = m[:3, :3].T                                      # (a plane's normal, from the car's axes to the mesh's)
            for ax in range(3):
                for lim_, sg in ((a[ax], 1.0), (b[ax], -1.0)):
                    if abs(lim_) > 8:
                        continue
                    q = np.zeros(3)
                    q[ax] = lim_
                    k = np.zeros(3)
                    k[ax] = sg
                    e = np.eye(3)[ax]
                    # only faces that reach the box are cut
                    geom = []
                    for fc in bm.faces:
                        c = np.array([m[:3, :3] @ np.array(v.co) + m[:3, 3] for v in fc.verts])
                        if (c.max(0) > a).all() and (c.min(0) < b).all() and c[:, ax].min() < lim_ < c[:, ax].max():
                            geom.append(fc)
                    if geom:
                        g = set(geom)
                        for fc in geom:
                            g.update(fc.edges)
                            g.update(fc.verts)
                        bmesh.ops.bisect_plane(bm, geom=list(g), dist=1e-5, plane_co=Vector((inv @ np.r_[q, 1])[:3]), plane_no=Vector(N_ @ k).normalized())
            sel = []
            bm.faces.ensure_lookup_table()
            for i, fc in enumerate(bm.faces):
                c = m[:3, :3] @ np.array(fc.calc_center_median()) + m[:3, 3]
                if (c > a).all() and (c < b).all():
                    if way == "up":
                        w_ = np.linalg.inv(m[:3, :3]).T @ np.array(fc.normal)
                        if w_[2] < .45 * np.linalg.norm(w_):
                            continue
                    sel.append(i)
            bm.to_mesh(me)
            bm.free()
            at = me.attributes.get("lmu_cn")
            nr = np.empty(len(me.loops) * 3, np.float32)
            at.data.foreach_get("vector", nr)
            me.attributes.remove(at)
            nr = nr.reshape(-1, 3)
            nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-6)
            me.normals_split_custom_set(nr.tolist())
            if len(sel) < 4:
                continue
            sel = np.array(sel)
            piece = _part(o, sel, f"lmu_panel_{name.replace(' ', '_')}")
            cover = _part(o, sel, f"lmu_cover_{name.replace(' ', '_')}")
            rest = np.ones(len(me.polygons), bool)
            rest[sel] = False
            _keep(o, np.flatnonzero(rest))
            got.append((o, cover, piece, m))
        if got and sum(len(g[2].data.polygons) for g in got) > 30:
            if "bumper" in name:
                got += _lamps_in(S, a, b, name)
            out.append((name, f, got))
            S = [(o, _car_points(o, m), m) for o, _p, m in S]
    return out


def _lamps_in(S, a, b, name):
    """the lamps that sit in that panel: they go with it, whole ones only"""
    from bodywork import _islands, _polys
    out = []
    a, b = (a - .05, b + .05) if "rear" in name else (a, b)
    for o, _p, m in S:
        if not LAMP.search(o.name) or not len(o.data.polygons):
            continue
        p = _car_points(o, m)
        if not ((p > a) & (p < b)).all(1).any():
            continue
        ls, lt, _mi, lv = _polys(o.data)
        f = np.repeat(np.arange(len(ls)), lt)
        lab = _islands(p, ls, lt, lv, np.ones(len(ls), bool))
        lo, hi = np.full((len(ls), 3), 99.0), np.full((len(ls), 3), -99.0)
        np.minimum.at(lo, lab[f], p[lv])
        np.maximum.at(hi, lab[f], p[lv])
        c = (lo + hi) / 2
        sel = np.flatnonzero(((c > a) & (c < b)).all(1)[lab])
        if not len(sel):
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        piece, cover = (_part(o, sel, f"lmu_{w}_{name.replace(' ', '_')}_lamp") for w in ("panel", "cover"))
        _keep(o, np.setdiff1d(np.arange(len(ls)), sel))
        out.append((o, cover, piece, m))
    return out


def _car_points(o, m):
    v = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", v)
    return v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def shape_of(pts, tris):
    """What a loose panel really is to the road: sheets of one weight. pts: its corners, tris: its triangles -> (middle of its weight, its
    own axes as rows, inertia per kg about them, 16 points it can touch down on: the ones that stick out the furthest)"""
    T = pts[tris]
    a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) + 1e-9
    a /= a.sum()
    mid = (T.mean(1) * a[:, None]).sum(0)
    c = np.concatenate([T[:, 0] + T[:, 1], T[:, 1] + T[:, 2], T[:, 2] + T[:, 0]]) / 2 - mid      # (exact for flat triangles)
    w = np.tile(a, 3) / 3
    ax = np.linalg.eigh((c * w[:, None]).T @ c)[1].T[::-1]
    if np.linalg.det(ax) < 0:
        ax[2] *= -1
    l = c @ ax.T
    m2 = (l ** 2 * w[:, None]).sum(0)
    L = (pts - mid) @ ax.T
    k = np.arange(400) + .5                                     # its outline: the furthest point each way
    ph, th = np.arccos(1 - 2 * k / 400), math.pi * (1 + 5 ** .5) * k
    E = L[np.unique((L @ np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)])).argmax(0))]
    got = [int(np.linalg.norm(E, axis=1).argmax())]
    d = np.linalg.norm(E - E[got[0]], axis=1)
    while len(got) < 16:
        got.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(E - E[got[-1]], axis=1))
    return mid, ax, m2.sum() - m2 + 1e-4, E[got]


def fly_panels(B, P_, moved_, ci, P, Q, dl, good, vel, n, fps, rng):
    """hangs each panel on a thing of its own, bent as it was when its mounts went"""
    from bodywork import unplugged
    for name, f, got in P_:
        f = int(np.clip(f, 1, n - 3))
        pts, parts, tris = [], [], []
        for o, cover, pc, m in got:
            _hide(cover, f, True)
            c = _car_points(pc, m)
            c = c + moved_(c, f)
            pc.data.calc_loop_triangles()
            t_ = np.empty(len(pc.data.loop_triangles) * 3, np.int32)
            pc.data.loop_triangles.foreach_get("vertices", t_)
            tris.append(t_.reshape(-1, 3) + sum(map(len, pts)))
            pts.append(c)
            parts.append((pc, c))
        A, tris = np.concatenate(pts), np.concatenate(tris)
        if len(tris):                                            # (a cut-out piece still has the rest of the car's points, in no face)
            u_, tris = np.unique(tris, return_inverse=True)
            A, tris = A[u_], tris.reshape(-1, 3)
        lid = name in ("bonnet", "boot lid")
        mid, half, qc = (A.min(0) + A.max(0)) / 2, np.maximum(np.ptp(A, axis=0) / 2, .02) * [.96, .96, .9], np.array([1.0, 0, 0, 0])
        ax = np.eye(3)
        if not lid and len(tris):                                # a bumper is an open shell, not a crate: it stands on its edges and goes over
            mid, ax, in_, foot = shape_of(A, tris)
            half = np.maximum(np.ptp(foot, axis=0) / 2, .02)
            qc = np.array(tuple(Matrix(ax.T.tolist()).to_quaternion()))
            B.setdefault("shape", {})[len(B["ob"])] = (foot, in_, min(good, key=lambda h: abs(h["f"] - f))["nw"])
        e = bpy.data.objects.new(f"lmu_off_{name.replace(' ', '_')}", None)
        bpy.context.scene.collection.objects.link(e)
        for pc, c in parts:
            pc.data.vertices.foreach_set("co", ((c - mid) @ ax.T).astype(np.float32).ravel())
            pc.data.update()
            pc.parent = e
            pc.matrix_parent_inverse = Matrix.Identity(4)
            pc.matrix_basis = Matrix.Identity(4)
            pc.modifiers.clear()
            thick(pc, 3)
            unplugged(pc)                                         # (its cable's torn: no lamp in it burns any more)
            _hide(pc, f, False)
        h = min(good, key=lambda h: abs(h["f"] - f))
        B["ride"][len(B["ob"])] = (ci, mid, qc, False)
        area = float(np.sort(half)[1:].prod() * 4)
        kg = max(1.5, 6.0 * area)
        add(B, e, P[f] + dl[f] + qrot(Q[f], mid), qmul(Q[f], qc), half, .01, f, h, vel, P, Q, mid, rng, .8, sail=.6 * area / kg)
        # as in real crashes: the bonnet is thrown up, higher than the fence, and sails back down for some seconds; doors and wings
        # go out sideways and flap over; a bumper is torn off low down, its lower edge catches the road and it goes over and over
        E = min(h["v"], 26.0)
        across = qrot(Q[f], np.array([1.0, 0, 0]))
        up_ = rng.uniform(.62, .95) * E if lid else rng.uniform(.16, .36) * E if "bumper" not in name else rng.uniform(.03, .10) * E
        if "bumper" in name:
            B.setdefault("low", []).append(len(B["ob"]) - 1)
        V = B["v"][-1]
        V[2] = float(np.clip(up_, .3, 17.0))
        turn = np.sign(mid[1]) or 1.0
        if lid:                                                   # (it comes open at the end that was hit and goes over backwards)
            V[:2] *= .55
            B["w"][-1] = across * turn * -rng.uniform(2.5, 7.0) + rng.normal(0, 1.1, 3)
        else:
            out_ = qrot(Q[f], np.array([np.sign(mid[0]), 0, 0]))
            if "bumper" not in name and out_ @ h["nw"] > -.4:
                V += out_ * rng.uniform(.05, .22) * E
            B["w"][-1] = B["w"][-1] * .35 + across * rng.normal(0, 2.0)
            if "bumper" in name:                                  # (the way it's going, about its own length)
                roll = float(np.cross([0, 0, 1.0], V) @ across)
                B["w"][-1] = B["w"][-1] * .5 + across * (np.sign(roll) or 1) * rng.uniform(3.5, 7.5)


def _cut_with_keys(o, keep):
    """as _keep, for a mesh with shape keys (bmesh carries those along)"""
    _keep(o, np.flatnonzero(keep))


def thick(o, mm=2.5):
    m = o.modifiers.new("lmu_thick", "SOLIDIFY")
    m.thickness = mm / 1000 / max(1e-6, o.matrix_world.to_scale()[0] or 1)
    m.offset = -1


def carbon_material():
    m = bpy.data.materials.get("lmu_carbon_bits")
    if m is None:
        m = bpy.data.materials.new("lmu_carbon_bits")
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.012, .012, .013, 1), .38
    return m


def crumb_mesh(rng, i, mat):
    """a splinter of carbon: a flat torn sheet, a little bent"""
    k = rng.integers(4, 7)
    an = np.sort(rng.uniform(0, 2 * math.pi, k))
    r = rng.uniform(.35, 1, k)
    p = np.c_[np.cos(an) * r, np.sin(an) * r * rng.uniform(.3, .9), np.zeros(k)]
    p[:, 2] = .12 * p[:, 0] ** 2 * rng.uniform(-1, 1)
    t = .05
    v = np.concatenate([p + [0, 0, t], p - [0, 0, t]])
    f = [list(range(k)), list(range(2 * k - 1, k - 1, -1))] + [[j, j + k, (j + 1) % k + k, (j + 1) % k] for j in range(k)]
    me = bpy.data.meshes.new(f"lmu_crumb_{i}")
    me.from_pydata(v.tolist(), [], f)
    me.materials.append(mat)
    return me, np.ptp(v, axis=0) / 2


# ------------------------------------------------------------------ flying, bouncing, skidding
def simulate(x, q, v, w, half, drag, born, n, fps, ground, walls, cars, seed=0, ring=None, sail=None, low=None, shape=None):
    """Loose boxes: positions and turns per frame. ground(x, y, z) -> height; cars: [(P, Q, hx, hy)] that kick what lies in their way.
    sail: for sheets (bonnet, torn bodywork), how many square metres catch the air per kg (0: something compact): the air pushes across the
    sheet, and in front of its middle, so it flutters, tumbles and sails instead of dropping like a stone."""
    m = len(x)
    X, R = np.repeat(x[None], n, 0), np.repeat(q[None], n, 0)
    x, q, v, w = x.copy(), q.copy(), v.copy(), w.copy()
    corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    an = np.arange(8) * math.pi / 4
    disc = np.concatenate([np.c_[np.cos(an), np.sin(an), np.full(8, z)] for z in (-1, 1)])
    ring = np.zeros(m, bool) if ring is None else ring
    loc = np.where(ring[:, None, None], disc[None], np.concatenate([corners, corners])[None]) * half[:, None]     # (tyres roll)
    shape = shape or {}                                           # {which: (points it touches down on, inertia per kg, away from the wall it hit)}: what isn't a box
    grip = np.full((m, 1), .48)
    for k, (foot, _i, _n) in shape.items():
        loc[k], grip[k] = foot, .68                                # torn edges catch
    sail = np.zeros(m) if sail is None else np.asarray(sail, float)
    low = np.zeros(m, bool) if low is None else np.asarray(low, bool)      # a whole bumper is long and heavy: it rolls over and over, it doesn't leap
    up_, spin = np.where(low, 2.6, 99.0), np.where(low, 16.0, 70.0)[:, None]
    thin = np.eye(3)[half.argmin(1)]
    size = np.where(thin > 0, 0, half)                             # (half its length each way, along the sheet)
    I = np.stack([half[:, 1] ** 2 + half[:, 2] ** 2, half[:, 0] ** 2 + half[:, 2] ** 2, half[:, 0] ** 2 + half[:, 1] ** 2], 1) / 3 + 1e-5     # per kg
    for k, (_f, in_, _n) in shape.items():
        I[k] = in_
    sub = max(1, int(math.ceil(480 / fps)))
    dt = 1 / fps / sub
    gz = np.array([ground(*p) for p in x])
    seen = x.copy()
    inside = {}                                                  # what comes off while the barrier is pushed in starts behind where that
    for k, (_f, _i, nw) in shape.items() if walls is not None else ():      # stands: it comes out with it before it can hit it
        at, d = x[k], 0.0
        while d < 1.7:
            h = walls.ray(at + nw * d, nw, 1.7 - d)
            if h is None:
                break
            d += float((h[0] - at - nw * d) @ nw) + .02
            inside[k] = (float(at @ nw) + d + .30, nw)
    rng = np.random.default_rng(seed)
    still = np.zeros(m, int)
    kicked = np.full(m, -10**6)
    for i in range(int(born.min()), n - 1):
        live = (born <= i)
        go = live & (still < 12)
        if go.any():
            for j in np.flatnonzero(go & (np.linalg.norm(x[:, :2] - seen[:, :2], axis=1) > .12)):
                z = ground(*x[j])
                if abs(z - gz[j]) < .8:
                    gz[j] = z
                seen[j] = x[j]
            a = np.flatnonzero(go)
            xo = x[a].copy()
            for _ in range(sub):
                sp = np.linalg.norm(v[a], axis=1, keepdims=True)
                v[a] += dt * (np.array([0, 0, -9.81]) - np.minimum(drag[a, None] * sp, .5 / dt) * v[a])
                w[a] *= 1 - min(.5, dt * .25)
                fl = a[(sail[a] > 0) & (sp[:, 0] > .3)]
                if len(fl):                                        # a sheet in the air
                    s_ = np.linalg.norm(v[fl], axis=1)
                    nn = qrot(q[fl], thin[fl])
                    vn_ = (v[fl] * nn).sum(1)
                    k_ = .5 * 1.2 * 1.9 * sail[fl]
                    F = -np.minimum(k_ * s_, .5 / dt)[:, None] * (vn_[:, None] * nn + .03 * v[fl])
                    along = qrot(q[fl] * CONJ, v[fl] - vn_[:, None] * nn)
                    al = np.linalg.norm(along, axis=1, keepdims=True)
                    along = along / np.maximum(al, 1e-6)
                    lead = along * (np.abs(along) * size[fl]).sum(1, keepdims=True) * (.5 * (1 - np.abs(vn_) / s_))[:, None]
                    v[fl] += dt * F
                    lf = np.cross(lead, qrot(q[fl] * CONJ, F)) / I[fl]
                    wl = qrot(q[fl] * CONJ, w[fl]) + dt * lf
                    L_ = size[fl].max(1)
                    c_ = np.minimum(.5, dt * .30 * k_ * (s_ + L_ * np.linalg.norm(w[fl], axis=1)))[:, None]
                    wl *= 1 - c_ * (1 - thin[fl])
                    w[fl] = qrot(q[fl], wl)
                r = qrot(q[a][:, None], loc[a])
                p = x[a][:, None] + r
                pen = gz[a][:, None] - p[..., 2]
                for _it in range(3):
                    vc = v[a][:, None] + np.cross(w[a][:, None], r)
                    hit = (pen > 0) & (vc[..., 2] < 0)
                    if not hit.any():
                        break
                    cnt = np.maximum(1, hit.sum(1, keepdims=True))
                    qi = q[a] * CONJ
                    def solve(dirn):                            # 1 / effective mass along dirn at each corner
                        c = np.cross(r, dirn)
                        cb = qrot(qi[:, None], c)
                        return 1 + (cb ** 2 / I[a][:, None]).sum(-1)
                    up = np.array([0, 0, 1.0])
                    e = np.where(vc[..., 2] < -.6, .28, 0.0)
                    jn = np.where(hit, -(1 + e) * vc[..., 2] / solve(np.broadcast_to(up, r.shape)), 0) / cnt
                    vt = vc.copy()
                    vt[..., 2] = 0
                    st = np.linalg.norm(vt, axis=-1)
                    td = vt / np.maximum(st, 1e-6)[..., None]
                    jt = np.minimum(np.where(hit, st / solve(td), 0) / cnt, grip[a] * jn)
                    J = jn[..., None] * up - jt[..., None] * td
                    v[a] += J.sum(1)
                    L = np.cross(r, J).sum(1)
                    w[a] += qrot(q[a], qrot(qi, L) / I[a])
                x[a, 2] += np.clip(pen.max(1), 0, None) * .35
                wn = np.linalg.norm(w[a], axis=1, keepdims=True)
                w[a] *= np.minimum(1, spin[a] / np.maximum(wn, 1e-6))
                v[a, 2] = np.minimum(v[a, 2], up_[a])
                x[a] += v[a] * dt
                q[a] += .5 * dt * qmul(np.concatenate([np.zeros((len(a), 1)), w[a]], 1), q[a])
                q[a] /= np.linalg.norm(q[a], axis=1, keepdims=True)
            # walls: what would have gone through comes back
            for k, j in enumerate(a):
                if j in inside:
                    lim, nw = inside[j]
                    if x[j] @ nw < lim:
                        v[j] += nw * max(0.0, 3.0 - v[j] @ nw) * min(1.0, 25 / fps)
                        continue
                    del inside[j]
                step = x[j] - xo[k]
                L = float(np.linalg.norm(step))
                if L < .004 or walls is None:
                    continue
                h = walls.ray(xo[k], step / L, L + .02)
                if h is not None:
                    nr = h[2] if h[2] @ step < 0 else -h[2]
                    x[j] = h[0] + nr * .03
                    vn = v[j] @ nr
                    if vn < 0:
                        v[j] -= 1.3 * vn * nr
                        v[j] *= .7
                        w[j] += rng.normal(0, 4, 3)
            for P, Q, own, hx, hy in cars:
                if i + 1 >= n or np.isnan(P[i]).any():
                    continue
                cv_ = (P[i + 1] - P[i]) * fps
                if np.linalg.norm(cv_) < 4:
                    continue
                near = np.flatnonzero(go & (np.linalg.norm(x - P[i], axis=1) < 3.2) & (i - kicked > .3 * fps) & ((born < i - .35 * fps) | (own is None)))
                for j in near:
                    c = qrot(Q[i] * CONJ, x[j] - P[i])
                    if abs(c[0]) < hx and abs(c[1]) < hy:
                        v[j] = cv_ * rng.uniform(.25, .75) + np.array([*rng.normal(0, 2.0, 2), rng.uniform(.5, 4)])
                        w[j] = rng.normal(0, 18, 3)
                        kicked[j] = i
                        still[j] = 0
            quiet = (np.linalg.norm(v, axis=1) < .06) & (np.linalg.norm(w, axis=1) < .5)
            still = np.where(live & quiet, still + 1, 0) if len(still) else still
        # lying pieces wake when a car comes over them
        for P, Q, own, hx, hy in cars:
            if i + 1 < n and not np.isnan(P[i]).any() and np.linalg.norm(P[i + 1] - P[i]) * fps > 4:
                wake = (still >= 12) & (np.linalg.norm(x - P[i], axis=1) < 3.2) & (i - kicked > .3 * fps)
                still[wake] = 0
        X[i + 1:, live], R[i + 1:, live] = x[live], q[live]
    return X, R


def key_free(ob, X, R, animate, first=None):
    n = len(X)
    ob.rotation_mode = "QUATERNION"
    s = np.cumprod(np.r_[1.0, np.where((R[1:] * R[:-1]).sum(1) < 0, -1.0, 1.0)])
    fr = np.arange(1, n + 1, dtype=np.float32)
    animate(ob, "location", X.T.tolist(), fr)
    animate(ob, "rotation_quaternion", (R * s[:, None]).T.tolist(), fr)
    if first is not None:
        ob.hide_render = ob.hide_viewport = True
        for p in ("hide_render", "hide_viewport"):
            ob.keyframe_insert(p, frame=1)
        ob.hide_render = ob.hide_viewport = False
        for p in ("hide_render", "hide_viewport"):
            ob.keyframe_insert(p, frame=first + 1)


# ------------------------------------------------------------------ tyres
def tyre_nodes():
    """A turning tyre deformed in the axes of its still hub, the way it does on a real car: where the tread would be in the road the
    whole wall gives, from nothing at the rim to all of it at the tread; the walls bulge, most halfway up; what is on the ground
    is dragged sideways and wound up round the rim.  Values: x how far it's flattened, y how far a wall presses it in, z sideways
    pull (all m), and a second one x: wound up (rad)."""
    g = bpy.data.node_groups.get("lmu_soft_tyre")
    if g:
        return g
    g = bpy.data.node_groups.new("lmu_soft_tyre", "GeometryNodeTree")
    I = g.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for nm in ("Hub", "How much", "Wound"):
        I.new_socket(nm, in_out="INPUT", socket_type="NodeSocketObject")
    for nm in ("Radius", "Rim"):
        I.new_socket(nm, in_out="INPUT", socket_type="NodeSocketFloat")
    I.new_socket("Wall", in_out="INPUT", socket_type="NodeSocketVector")
    I.new_socket("Fine", in_out="INPUT", socket_type="NodeSocketInt")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes.new, g.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")

    class V:
        """a number in the node tree"""

        def __init__(self, o):
            self.o = o

        def _(self, op, *a):
            m = N("ShaderNodeMath")
            m.operation = op
            for i, x in enumerate((self,) + a):
                if isinstance(x, V):
                    L(x.o, m.inputs[i])
                else:
                    m.inputs[i].default_value = x
            return V(m.outputs[0])

        def __add__(self, b): return self._("ADD", b)
        def __radd__(self, b): return self._("ADD", b)
        def __sub__(self, b): return self._("SUBTRACT", b)
        def __rsub__(self, b): return (self * -1.0) + b
        def __mul__(self, b): return self._("MULTIPLY", b)
        def __rmul__(self, b): return self._("MULTIPLY", b)
        def __truediv__(self, b): return self._("DIVIDE", b)
        def __neg__(self): return self * -1.0
        def pos(self): return self._("MAXIMUM", 0.0)
        def low(self, b): return self._("MINIMUM", b)
        def high(self, b): return self._("MAXIMUM", b)

    def split(o):
        n = N("ShaderNodeSeparateXYZ")
        L(o, n.inputs[0])
        return [V(x) for x in n.outputs]

    def info(name):
        n = N("GeometryNodeObjectInfo")
        n.transform_space = "RELATIVE"
        L(gi.outputs[name], n.inputs["Object"])
        return n

    def point(p, m):
        n = N("FunctionNodeTransformPoint")
        L(p, n.inputs[0])
        L(m, n.inputs[1])
        return n.outputs[0]
    hub = info("Hub")
    inv = N("FunctionNodeInvertMatrix")
    L(hub.outputs["Transform"], inv.inputs[0])
    x, y, z = split(point(N("GeometryNodeInputPosition").outputs[0], inv.outputs[0]))
    # (the amounts are where two empties hang on the hub, ten times as big)
    flat, side, pull = (v / 10.0 for v in split(point(info("How much").outputs["Location"], inv.outputs[0])))
    wound = split(point(info("Wound").outputs["Location"], inv.outputs[0]))[0] / 10.0
    R, rim = V(gi.outputs["Radius"]), V(gi.outputs["Rim"])
    wx, wy, wz = split(gi.outputs["Wall"])
    r_ = (y * y + z * z)._("SQRT").high(.01)
    wall = R - rim                                              # how high the sidewall is
    up = ((r_ - rim) / wall).pos().low(1.06)                    # 0 at the rim, 1 at the tread
    out = R / r_                                                # this place carried out to the tread
    sink = (-(z * out) - (R - flat)).pos()                      # how far the tread there is in the road
    z1 = z + sink * up
    m = .5 - up
    bulge = (.5 - m * m * 2.0).pos() * sink * .95
    x1 = x + x._("SIGN") * bulge
    foot = ((-z - rim) / wall).pos() * up                       # what's below the rim goes with the road
    x1 = x1 + pull * foot
    a = wound * foot
    y1 = y - a * z
    z1 = z1 + a * y
    # pressed by a barrier from the side it lies on
    d = ((y * out) * wy + (z * out) * wz + x * wx - (R - side)).pos() * up
    x1, y1, z1 = x1 - d * wx, y1 - d * wy, z1 - d * wz
    # nothing below the road
    z1 = z1.high(-(R - flat) - .004)
    co = N("ShaderNodeCombineXYZ")
    for i, v in enumerate((x1, y1, z1)):
        L(v.o, co.inputs[i])
    sd = N("GeometryNodeSubdivideMesh")
    L(gi.outputs["Geometry"], sd.inputs[0])
    L(gi.outputs["Fine"], sd.inputs["Level"])
    s = N("GeometryNodeSetPosition")
    L(sd.outputs[0], s.inputs["Geometry"])
    L(point(co.outputs[0], hub.outputs["Transform"]), s.inputs["Position"])
    L(s.outputs[0], go.inputs[0])
    return g


TYRES = {}                                                      # tyre's name -> how it is deformed


def hub_track(t, root, n):
    """the middle of the wheel in the car's axes, every frame"""
    up = np.eye(4)
    if t.parent:
        up = (in_car(t.parent, root) if t.parent != root else np.eye(4)) @ np.array(t.matrix_parent_inverse)
    at = np.tile(np.array(t.location, float), (n, 1))
    d = np.tile(np.array(t.delta_location, float), (n, 1))
    for f in _curves(t):
        a = at if f.data_path == "location" else d if f.data_path == "delta_location" else None
        if a is not None:
            a[:, f.array_index] = [f.evaluate(k + 1) for k in range(n)]
    return (at + d) @ up[:3, :3].T + up[:3, 3]


def soft_tyre(root, tag, t, R, rim, n, animate):
    T = TYRES.get(t.name)
    if T:
        return T
    if t.data.users > 1:                                       # (a modifier works on the object: the mesh can stay shared)
        pass
    hb = bpy.data.objects.new(f"lmu_hub_{root.name}_{tag}", None)
    am = bpy.data.objects.new(f"lmu_soft_{root.name}_{tag}", None)
    tw = bpy.data.objects.new(f"lmu_wound_{root.name}_{tag}", None)
    for ob in (hb, am, tw):
        bpy.context.scene.collection.objects.link(ob)
        ob.hide_render = True
        ob.empty_display_size = .05
    hb.parent = root
    am.parent = tw.parent = hb
    md = t.modifiers.new("lmu_soft_tyre", "NODES")
    md.node_group = tyre_nodes()
    T = TYRES[t.name] = dict(hb=hb, am=am, tw=tw, wound=np.zeros(n), md=md, R=R, rim=rim, flat=np.zeros(n), side=np.zeros(n), pull=np.zeros(n), wall=(0.0, -1.0, 0.0), hub=hub_track(t, root, n))
    return T


def set_tyre(T, n, animate):
    fr = np.arange(1, n + 1, dtype=np.float32)
    animate(T["hb"], "location", T["hub"].T.tolist(), fr)
    animate(T["am"], "location", [(T["flat"] * 10).tolist(), (T["side"] * 10).tolist(), (T["pull"] * 10).tolist()], fr)
    animate(T["tw"], "location", [(T["wound"] * 10).tolist(), [0.0] * n, [0.0] * n], fr)
    md = T["md"]
    ids = {s.name: s.identifier for s in md.node_group.interface.items_tree if s.in_out == "INPUT"}
    for k_, val in (("Hub", T["hb"]), ("How much", T["am"]), ("Wound", T["tw"]), ("Radius", T["R"]), ("Rim", T["rim"] + .04 * (T["R"] - T["rim"])),
                     ("Wall", T["wall"]), ("Fine", 1)):
        try:
            getattr(md.properties.inputs, ids[k_]).value = val            # (Blender 5.3 on)
        except AttributeError:
            md[ids[k_]] = val


def tyres_work(root, objs, n, fps, animate, speed, side, fwd, loads=None):
    """Tyres under load, from the forces on them (N): weight, the air pushing the car down, what cornering and braking move from
    wheel to wheel. side: acceleration to the right, fwd: forwards (m/s2), per frame. loads: frames x 4 (left front, right
    front, left rear, right rear) if the replay has them, else worked out."""
    K = float(os.environ.get("LMU_TYRES", "1"))
    if K <= 0:
        return 0
    k = 0
    M, h, track, base = 1300.0, .45, 1.65, 2.70
    W = wheels(root, objs, n)
    F = {}
    for tag, (t, hub, R, rim, L) in W.items():
        left, front = hub[0] > 0, hub[1] < 0
        f = M * 9.81 / 4 * (.93 if front else 1.07) + .5 * (.92 if front else 1.08) * speed ** 2
        f = f + (.5 if left else -.5) * M * side * h / track + (-.5 if front else .5) * M * fwd * h / base
        if loads is not None:
            f = loads[:, (0 if left else 1) + (0 if front else 2)]
        F[tag] = np.maximum(f, 150.0)
    total = np.maximum(sum(F.values()), 1000.0) if F else 1
    for tag, (t, hub, R, rim, L) in W.items():
        front = hub[1] < 0
        f = F[tag]
        flat = np.clip(K * f / 2.7e5, .002, .05)                  # how stiff a racing slick is up and down,
        T = soft_tyre(root, tag, t, R, rim, n, animate)
        T["flat"] = flat
        T["pull"] = np.clip(-K * f * M * side / total / 2.4e5, -.045, .045)      # sideways (the car's right is -x)
        T["wound"] = np.clip(-K * f * M * np.where(fwd > 0, fwd * (0 if front else 2.0), fwd) / total / 3.8e5 / R, -.10, .10)      # and round the rim
        # the wheel sinks as far as the tyre gives: it was set down with 4 mm of it
        fr = np.arange(1, n + 1, dtype=np.float32)
        for o in L:
            if o.parent is not None and any(o.parent == p for p in L):
                continue
            up = np.eye(4)
            if o.parent:
                up = (in_car(o.parent, root) if o.parent != root else np.eye(4)) @ np.array(o.matrix_parent_inverse)
            d = np.zeros((n, 3))
            d[:, 2] = -(flat - .004)
            animate(o, "delta_location", (d @ np.linalg.inv(up[:3, :3]).T).T.tolist(), fr)
        T["hub"] = hub_track(t, root, n)
        set_tyre(T, n, animate)
        k += 1
    return k


def wheels(root, objs, n):
    """{(left, front): (tyre, hub in the car, radius, parts that belong to the wheel)}"""
    got = {}
    for o in objs:
        if o.type != "MESH" or not len(o.data.vertices):
            continue
        up, tag = o, None
        while up and up != root:
            k = re.match(r"([LR][FR]|[FR][LR])(TIRE|TYRE|SPINDLE)", up.name, re.I)
            tag = tag or (k and k[1].upper())
            up = up.parent
        if tag:
            got.setdefault(tag, []).append(o)
    out = {}
    for tag, L in got.items():
        t = next((o for o in L if re.search(r"tire|tyre", o.name, re.I)), None)
        if t is None:
            continue
        v = np.empty(len(t.data.vertices) * 3, np.float32)
        t.data.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        ax = int(np.argmin(np.ptp(v, axis=0)))
        r = np.hypot(*np.delete(v, ax, 1).T)
        m = in_car(t, root)
        R = float(r.max())
        out[tag] = (t, m[:3, 3].copy(), R, max(float(np.percentile(r, 3)), R - .115), L)            # (some have the rim in the same mesh)
    return out


def damage_wheel(root, tag, W, hit, n, fps, animate, known=False):
    """the wheel nearest the hit: pressed in, then flat and askew"""
    t, hub, R, rim, L = W[tag]
    f, v = hit["f"], hit["v"]
    i = np.arange(n)
    bad = float(np.clip((v - 4) / 12, 0, 1))
    squeeze = bad
    if known:                                                    # the replay says which wheels go flat or come off: this one didn't
        bad *= .07
    ease = np.clip((i - f + 1) / max(1.0, .05 * fps), 0, 1)
    ease = ease * ease * (3 - 2 * ease)
    # askew: turned about the upright, leaning, pushed in and back
    sgn = 1.0 if hub[0] > 0 else -1.0
    toe, lean, back = math.radians(16) * bad, math.radians(11) * bad, .10 * bad
    side = hit["n"] @ np.array([sgn, 0, 0])
    qd = Quaternion((0, 0, 1), sgn * toe * (1 if hit["n"][1] > 0 else -1)) @ Quaternion((0, 1, 0), sgn * lean)
    push = hit["n"] * np.array([.8, 1, 0]) * back
    T = soft_tyre(root, tag, t, R, rim, n, animate)
    side_h = R - rim
    flat = .80 * side_h * np.clip(.25 + bad, 0, 1) * np.clip((i - f) / max(1.0, .10 * fps), 0, 1) if bad > .08 else np.zeros(n)
    peak = .85 * side_h * min(1, .3 + squeeze)
    sink = np.maximum(0, flat - T["flat"])                       # (half of it is the car going down on that corner: run())
    T["flat"] = np.maximum(T["flat"], flat)
    T["side"] = np.maximum(T["side"], peak * np.exp(-((i - f) / max(1.0, .045 * fps)) ** 2))
    T["pull"] = T["pull"] * (1 - .7 * np.clip(flat / .05, 0, 1))
    T["wall"] = tuple(map(float, -hit["n"] / max(1e-6, np.linalg.norm(hit["n"]))))
    qs = [Quaternion().slerp(qd, float(k)) for k in ease]
    fr = np.arange(1, n + 1, dtype=np.float32)
    for o in L:
        chain = o
        if o.parent is not None and any(o.parent == p for p in L):
            continue                                              # it goes along with its parent
        # in the axes its own place is given in
        up = np.eye(4)
        if o.parent:
            up = in_car(o.parent, root) @ np.array(o.matrix_parent_inverse) if o.parent != root else np.array(o.matrix_parent_inverse)
        B = up[:3, :3]
        s = np.linalg.norm(B, axis=0)
        qb = Matrix((B / s).tolist()).to_quaternion()
        at = in_car(o, root)[:3, 3]
        dl = np.array([np.array(q.to_matrix()) @ (at - hub) - (at - hub) + push * k for q, k in zip(qs, ease)])
        dl[:, 2] -= .5 * sink
        dl = dl @ np.linalg.inv(B).T
        if o.rotation_mode != "QUATERNION":
            q0 = o.matrix_basis.to_quaternion()
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = q0
        dq = np.array([tuple(qb.inverted() @ q @ qb) for q in qs])
        for c in _curves(o):
            if c.data_path == "delta_location":
                dl[:, c.array_index] += [c.evaluate(k + 1) for k in range(n)]
        animate(o, "delta_location", dl.T.tolist(), fr)
        animate(o, "delta_rotation_quaternion", dq.T.tolist(), fr)
    T["hub"] = hub_track(t, root, n)
    set_tyre(T, n, animate)
    return float(sink.max())


def shove_wheel(root, tag, W, sim, hit, n, fps, animate, known=False):
    """a wheel that was in the way (wheelcrash.py): shoved, turned and leant as worked out, its rim bent flat on that side, the tyre
    off its seat there"""
    import wheelcrash
    t, hub, R, rim, L = W[tag]
    f0, per, m_ = sim["f0"], sim["per"], sim["n"]
    at = np.clip(np.arange(n) - f0, 0, m_ - 1) * per
    at = np.clip(at, 0, len(sim["yaw"]) - 1)
    on = (np.arange(n) >= f0)
    u, yaw, lean = sim["u"][at] * on[:, None], sim["yaw"][at] * on, sim["lean"][at] * on
    bent = sim["rim"][at] * on
    deep = float(sim["rim"][-1])
    T = soft_tyre(root, tag, t, R, rim, n, animate)
    flat = np.zeros(n)
    if deep > .02 and not known or deep > .05:                    # it's off the bead: no air in it
        flat = .75 * (R - rim) * np.clip((np.arange(n) - hit["f"]) / max(1.0, .08 * fps), 0, 1)
    sink = np.maximum(0, flat - T["flat"])
    T["flat"] = np.maximum(T["flat"], flat)
    T["side"] = np.maximum(T["side"], np.minimum(sim["tyre"][at] * on, .9 * (R - rim)))
    T["wall"] = tuple(map(float, sim["way"] / max(1e-6, np.linalg.norm(sim["way"]))))
    qs = [Quaternion((0, 0, 1), float(a)) @ Quaternion((0, 1, 0), float(b)) for a, b in zip(yaw, lean)]
    fr = np.arange(1, n + 1, dtype=np.float32)
    # the rim and the tyre bend where they are at that moment of their turning
    if deep > .004:
        for o in L:
            if o.type != "MESH" or not re.search(r"rim|spoke|tire|tyre", o.name, re.I) or not len(o.data.polygons):
                continue
            M = at_frame(o, root, hit["f"])[:3, :3]
            if o.data.users > 1:
                o.data = o.data.copy()
            v = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", v)
            v = v.reshape(-1, 3)
            ax = int(np.argmin(np.ptp(v, axis=0)))
            d = np.linalg.inv(M) @ sim["way"]
            Ro = float(np.hypot(*np.delete(v, ax, 1).T).max())
            tyre = bool(re.search(r"tire|tyre", o.name, re.I))
            if not tyre and not o.data.shape_keys and len(o.data.polygons) > 400:
                gone = wheelcrash.crack(o, v, ax, d, Ro, deep, seed=hit["seed"])
                if len(gone):
                    keep = np.ones(len(o.data.polygons), bool)
                    keep[gone] = False
                    _keep(o, np.flatnonzero(keep))
                    v = np.empty(len(o.data.vertices) * 3, np.float32)
                    o.data.vertices.foreach_get("co", v)
                    v = v.reshape(-1, 3)
            D_ = wheelcrash.flatten(v, ax, d, Ro, deep + (.03 if tyre else 0), seed=hit["seed"], rim=not tyre)
            if not o.data.shape_keys:
                o.shape_key_add(name="Basis", from_mix=False)
            sk = o.shape_key_add(name="lmu_bent", from_mix=False)
            sk.data.foreach_set("co", (v + D_).astype(np.float32).ravel())
            animate(o.data.shape_keys, 'key_blocks["lmu_bent"].value', [(bent / deep).tolist()], fr)
    for o in L:
        if o.parent is not None and any(o.parent == p for p in L):
            continue
        up = np.eye(4)
        if o.parent:
            up = in_car(o.parent, root) @ np.array(o.matrix_parent_inverse) if o.parent != root else np.array(o.matrix_parent_inverse)
        B = up[:3, :3]
        s = np.linalg.norm(B, axis=0)
        qb = Matrix((B / s).tolist()).to_quaternion()
        a_ = in_car(o, root)[:3, 3]
        dl = np.array([np.array(q.to_matrix()) @ (a_ - hub) - (a_ - hub) for q in qs]) + u
        dl[:, 2] -= .5 * sink
        dl = dl @ np.linalg.inv(B).T
        if o.rotation_mode != "QUATERNION":
            q0 = o.matrix_basis.to_quaternion()
            o.rotation_mode = "QUATERNION"
            o.rotation_quaternion = q0
        dq = np.array([tuple(qb.inverted() @ q @ qb) for q in qs])
        for c in _curves(o):
            if c.data_path == "delta_location":
                dl[:, c.array_index] += [c.evaluate(k + 1) for k in range(n)]
        animate(o, "delta_location", dl.T.tolist(), fr)
        animate(o, "delta_rotation_quaternion", dq.T.tolist(), fr)
    T["hub"] = hub_track(t, root, n)
    set_tyre(T, n, animate)
    return float(sink.max())


# ------------------------------------------------------------------ the barrier
def cut_wall(o, at, nrm, reach, only=None):
    """Cuts the metres round the hit out of the wall's mesh and makes them fine enough to bend: (object, its points in the world,
    world -> its own axes). only: just what lies within this distance of the surface that was hit (adverts stuck on it)."""
    import bmesh
    M = np.array(o.matrix_world)
    me = o.data
    c = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    t1 = np.array([-nrm[1], nrm[0], 0.0])
    L = np.stack([(c - at) @ t1, (c - at) @ nrm, c[:, 2] - at[2]], 1)       # along, out of the wall, up
    lo_, hi_ = np.array([-reach, -2.6, -1.6]), np.array([reach, .5, 2.2])
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    if not len(ls):
        return None
    P_ = L[vi]
    mx, mn = np.maximum.reduceat(P_, ls, axis=0), np.minimum.reduceat(P_, ls, axis=0)
    nr = np.empty(len(ls) * 3, np.float32)
    me.polygons.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
    nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
    sel = (mx > lo_).all(1) & (mn < hi_).all(1) & ~((np.abs(nr[:, 2]) > .85) & (mx[:, 2] < -.2))
    if only is not None:
        sel &= np.maximum(np.abs(mx[:, 1]), np.abs(mn[:, 1])) < only + .15
    sel = np.flatnonzero(sel)
    if not len(sel) or len(sel) > 30000:
        return None
    cut = _part(o, sel, "lmu_hit_wall")
    rest = np.ones(len(ls), bool)
    rest[sel] = False
    if me.users > 1:
        o.data = me.copy()
    _keep(o, np.flatnonzero(rest))
    inv = np.linalg.inv(M[:3, :3])
    bm = bmesh.new()
    bm.from_mesh(cut.data)
    for _ in range(16):
        E = []
        for e in bm.edges:
            a, b = (M[:3, :3] @ np.array(x.co) + M[:3, 3] - at for x in e.verts)
            ln = np.linalg.norm(b - a)
            if ln > .19:
                s0, s1 = sorted((a @ t1, b @ t1))
                if s0 < reach and s1 > -reach and min(a[2], b[2]) < 2.2:
                    E.append(e)
        if not E or len(bm.faces) > 60000:
            break
        bmesh.ops.subdivide_edges(bm, edges=E, cuts=1, use_grid_fill=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=2e-4)
    bm.to_mesh(cut.data)
    bm.free()
    if cut.data.attributes.get("custom_normal"):               # (its old shading doesn't fit the new faces)
        cut.data.attributes.remove(cut.data.attributes["custom_normal"])
    cut.data.polygons.foreach_set("use_smooth", np.ones(len(cut.data.polygons), bool))
    cut.data.set_sharp_from_angle(angle=math.radians(38))
    v = np.empty(len(cut.data.vertices) * 3, np.float32)
    cut.data.vertices.foreach_get("co", v)
    return cut, v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], inv


# ------------------------------------------------------------------ loose tyres
def tyre_mesh():
    me = bpy.data.meshes.get("lmu_old_tyre")
    if me:
        return me
    R, r0, w = .31, .20, .095
    prof = [(r0, -.75 * w), (r0 + .015, -.95 * w), (.26, -w), (.295, -.88 * w), (R, -.62 * w), (R, 0), (R, .62 * w), (.295, .88 * w), (.26, w), (r0 + .015, .95 * w), (r0, .75 * w),
            (r0 + .02, .6 * w), (.28, .55 * w), (.285, 0), (.28, -.55 * w), (r0 + .02, -.6 * w)]
    n, m = 40, len(prof)
    v = [(p[0] * math.cos(a), p[0] * math.sin(a), p[1]) for a in np.arange(n) * 2 * math.pi / n for p in prof]
    f = [(i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m) for i in range(n) for j in range(m)]
    me = bpy.data.meshes.new("lmu_old_tyre")
    me.from_pydata(v, [], f)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    mt = bpy.data.materials.new("lmu_old_tyre")
    mt.use_nodes = True
    b = mt.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.022, .021, .021, 1), .82
    me.materials.append(mt)
    return me


def loose_tyres(B, h, fps, n, rng, most=9):
    """tyres of the stack that got away: from the moment they leave it they fly on as whole tyres"""
    R, W = h["sim"], h["obst"]
    if R is None or not h["tyres"]:
        return
    M_ = R["wall"]
    fr = R["frames"]
    v = np.gradient(M_, axis=0) * fps if len(M_) > 2 else np.zeros_like(M_)
    away = (M_[:, :, 2] > .42) | ((np.linalg.norm(M_, axis=2) > 1.0) & (np.linalg.norm(v, axis=2) > 3))
    who = np.flatnonzero(away.any(0))
    who = who[np.argsort(-np.linalg.norm(M_, axis=2).max(0)[who])][:most]
    me = tyre_mesh()
    for k in who:
        j = int(away[:, k].argmax())
        ob = bpy.data.objects.new("lmu_loose_tyre", me)
        bpy.context.scene.collection.objects.link(ob)
        q = np.r_[1, rng.normal(0, .12, 3)]
        vk = v[j, k]
        B["ob"].append(ob)
        B["x"].append(W.X0[k] + M_[j, k])
        B["q"].append(q / np.linalg.norm(q))
        B["v"].append(vk * min(1.0, 13 / max(1e-6, np.linalg.norm(vk))))
        B["w"].append(np.cross([0, 0, 1.0], vk) * rng.uniform(.2, .9) + rng.normal(0, 1.5, 3))
        B["half"].append([.31, .31, .095])
        B["drag"].append(.008)
        B["born"].append(int(fr[j]))
        B["ring"].append(True)
    h["flew"] = len(who)


HITS = []
MOVED = {}                                                      # car id -> how far it is off the replay's path, frames x 3


def _tri(o, p):
    me = o.data
    me.calc_loop_triangles()
    f = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", f)
    return p, f.reshape(-1, 3)


PROTO = re.compile(r"a424|alpine|499p|963|9x8|gr010|v-?lmdh|v-?series|cadillac|bmw_?m_?hybrid|m_?lmdh|sc63|valkyrie|genesis|gmr|isotta|vanwall|glickenhaus|007|oreca|ligier|ginetta|duqueine|lmp|adess", re.I)


def soft_hits(S, good, P, Q, paths, n, fps, ground, walls, W=None, name="", close=True, frame=None):
    """The soft bodies of one car's hits (soft.py). Returns the body, how far each of its masses has moved on every frame, and how
    far the whole car is off the replay's path."""
    pts = np.concatenate([p for _o, p, _m in S])
    if len(pts) > 300000:
        pts = pts[np.random.default_rng(1).choice(len(pts), 300000, replace=False)]
    hubs = [w[1] for w in W.values()] if W and len(W) == 4 else None
    proto = bool(PROTO.search(name))
    body = soft.Body(pts, members=soft.frame(np.percentile(pts, .1, 0), np.percentile(pts, 99.9, 0), hubs, proto, name) if hubs else None)
    skin_ = None
    if close and hubs and float(os.environ.get("LMU_SHEET", "1")) > 0:      # the bodywork as sheet, worked out
        try:
            import native
            import sheet
            if native.lib("sheet") is not None:
                half = {k: max(.12, float(np.ptp(_car_points(w[0], in_car(w[0], good[0]["root"]))[:, 0])) / 2) for k, w in W.items()}
                skin_ = sheet.Skin(S, body, seed=good[0]["seed"], wheels=[(w[1], w[2], half[k]) for k, w in W.items()], frame=frame)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"crash: no sheet ({type(e).__name__} {e}): the simpler way", flush=True)
            skin_ = None
    D = np.zeros((n, len(body.X0), 3), np.float32)
    back = np.zeros((n, 3))
    upto = -1
    good.sort(key=lambda h: h["f"])
    for h in good:
        h["sim"] = None
        if h["f"] <= upto:                                       # still in the same contact
            continue
        t1 = np.array([-h["nw"][1], h["nw"][0], 0.0])
        gz = float(ground(*(h["at_w"] + [0, 0, .3])))
        if h["what"] is None:
            wall = soft.Car2(*paths[h["other"]], fps)
        else:
            top = .5
            for z in np.arange(.3, 1.9, .15):
                k = walls.nearest(np.array([h["wall"][0], h["wall"][1], gz + z]) + h["nw"] * .1, .3)
                if k is not None:
                    top = max(top, z)
            at = np.array([h["wall"][0], h["wall"][1], gz])
            span = [0.0, 0.0]                                     # how far the wall goes on to both sides: many hits are at an end of one
            for e, sg in enumerate((-1, 1)):
                for s in np.arange(.6, 8.6, .6):
                    if not any(walls.nearest(at + t1 * sg * s + [0, 0, z], .85) is not None for z in (.35, .7)):
                        break
                    span[e] = sg * float(s)
            h["span"] = span
            wall = soft.Tyres(at, t1, h["nw"], gz, gz + min(top, 1.35), span=span) if h["tyres"] else \
                soft.Rail(at, t1, h["nw"], gz, gz + min(top, 1.3), not h["soft"], span=span)
        R = soft.collide(body, wall, P, Q, fps, h["f"] - max(2, int(.03 * fps)), h["f"] + int(1.3 * fps), h["nw"] if h["what"] is not None else None, hz=480 if skin_ is not None and h["v"] > 2.5 else 0)
        if R.get("fine"):
            if skin_.hit(R, wall, fps, h["at"]):
                h["wheels"] = {k: dict(s, per=R["fine"]["per"], f0=int(R["frames"][0]), n=len(R["frames"])) for k, s in zip(W, skin_.wheel) if s["hit"]}
            else:
                print("crash: the sheet blew up, the simpler way", flush=True)
                skin_ = None
        fr = R["frames"]
        D[fr] = R["car"]
        D[fr[-1]:] = R["car"][-1]
        back[fr] -= h["nw"][None] * R["back"][:, None]
        k = np.arange(n - fr[-1])
        back[fr[-1]:] = -h["nw"][None] * (R["back"][-1] * np.exp(-k / (.12 * fps)))[:, None]
        upto = fr[-1]
        h["sim"], h["obst"] = R, wall
        h["depth"] = float(np.sort(np.linalg.norm(R["car"][-1], axis=1))[-8:].mean())
        M_ = R["wall"].reshape(-1, 3) if R["wall"].size else np.zeros((1, 3))
        M_ = M_[(M_[:, 2] < .30) & (np.linalg.norm(M_, axis=1) < 1.7)]
        h["wall_in"] = float(max(0, (-(M_ @ h["nw"])).max())) if len(M_) else 0.0
        h["g"] = float(R["force"].max() / body.mass / 9.81)
    if skin_ is not None:
        if skin_.pos:
            skin_.finish(D)
            print(f"crash: skin {len(skin_.X0)} nodes in {getattr(skin_, 'panels', 0)} panels, {int(skin_.torn.sum())} strips torn, {int((skin_.held == 0).sum())} nodes off their mounts, {skin_.seconds:.0f} s", flush=True)
        else:
            skin_ = None
    return body, D, back, skin_


def bend_soft(S, body, D, good, n, animate):
    """the masses' movements onto the car's meshes: a few shapes whose strengths change from frame to frame, and fine creases"""
    big = np.abs(D).reshape(n, -1).max(1)
    live = np.flatnonzero(big > 1e-4)
    if not len(live):
        return 0
    a, b = live[0], live[-1]
    ch = np.flatnonzero(np.abs(np.diff(D[a:b + 1].reshape(b - a + 1, -1), axis=0)).max(1) > 1e-5)
    e = a + (ch[-1] + 1 if len(ch) else 0)
    done = 0
    for j, (w, shape) in enumerate(soft.modes(D[a:e + 1].astype(float))):
        v = np.zeros(n)
        v[a:e + 1] = w
        v[e:] = w[-1]
        done = max(done, bend(S, lambda p: soft.spread(body, shape, p), v, f"soft_{j}", n, animate))
    end = D[-1].astype(float)
    grow = big / max(1e-6, big.max())
    rng = np.random.default_rng(good[0]["seed"] if good else 3)
    k = rng.uniform(6, 17, (6, 3)) * rng.choice([-1, 1], (6, 3))
    ph = rng.uniform(0, 6.28, 6)
    nr = good[0]["n"] if good else np.array([0, 1.0, 0])

    def crease(p):
        m = np.clip(np.linalg.norm(soft.spread(body, end, p), axis=1) - .02, 0, .22)
        f = np.sin(p @ k.T + ph)
        f = (np.sign(f) * np.abs(f) ** .5).sum(1) / 6
        g = np.sin(p @ (k[::-1] * 1.6).T + ph + 1).sum(1) / 6
        t = np.cross([0, 0, 1.0], nr)
        return (f * m * .22)[:, None] * nr + (g * m * .18)[:, None] * t + (g * m * .15)[:, None] * [0, 0, 1.0]
    bend(S, crease, grow, "soft_creases", n, animate)
    return done


def push_barrier(o, h, n, animate, only=None):
    """The barrier's masses onto its mesh."""
    R, W = h["sim"], h["obst"]
    if not R["wall"].size or np.abs(R["wall"]).max() < .01:
        return False
    X0 = W.X0
    M_ = R["wall"].copy()
    if h["tyres"]:                                              # tyres that jumped out don't take the cover with them
        fly = (M_[:, :, 2] > .35) | (np.linalg.norm(M_, axis=2) > 1.7)
        M_[fly] *= .35
        M_[:, :, 2] = np.clip(M_[:, :, 2], -.25, .25)
    fr = R["frames"]

    def field(shape):
        def f(p):
            out = np.zeros_like(p)
            for s in range(0, len(p), 20000):
                q = p[s:s + 20000]
                d = (q[:, None] - X0[None]) * [1, 1, 1.0 if h["tyres"] else .15]
                w = np.exp(-(d ** 2).sum(2) / (2 * .30 ** 2)) + 1e-9
                k = np.clip(w.sum(1) / .35, 0, 1)
                out[s:s + 20000] = (w @ shape) / w.sum(1, keepdims=True) * k[:, None]
            return out
        return f
    cut = cut_wall(o, h["wall"], h["nw"], float(np.abs(W.s0 if h["tyres"] else W.s).max()) - .6, only)
    if cut is None:
        return False
    ob, p, inv = cut
    v = np.empty(len(p) * 3, np.float32)
    ob.data.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    ob.shape_key_add(name="Basis", from_mix=False)
    # at the ends of the piece that was cut out it stays where it was
    s = np.abs((p - h["wall"]) @ np.array([-h["nw"][1], h["nw"][0], 0]))
    edge = np.clip((float(np.abs(W.s0 if h["tyres"] else W.s).max()) - .6 - s) / 1.0, 0, 1)[:, None]
    for j, (w, shape) in enumerate(soft.modes(M_)):
        d = field(shape)(p) * edge
        if np.abs(d).max() < 2e-3:
            continue
        sk = ob.shape_key_add(name=f"push_{j}", from_mix=False)
        sk.data.foreach_set("co", (v + d @ inv.T).astype(np.float32).ravel())
        y = np.zeros(n)
        y[fr] = w
        y[fr[-1]:] = w[-1]
        _key(sk, ob.data, y, n, animate)
    names = lambda q: q.name + " " + " ".join(m.name for m in q.data.materials if m)
    if o != h["what"] and re.search(r"canvas|cover|banner|belt", names(h["what"]), re.I) and not re.search(r"canvas|cover|banner|belt|_?ad_?\d", names(o), re.I):
        # the tyres behind a cover: each bends over its own faces, so they'd come through it here and there. A little further back
        near = np.clip(1 - np.abs((p - h["wall"]) @ h["nw"]) / .9, 0, 1)[:, None]
        sk = ob.shape_key_add(name="behind", from_mix=False)
        sk.data.foreach_set("co", (v - h["nw"][None] * .09 * near * edge @ inv.T).astype(np.float32).ravel())
        big = np.zeros(n)
        big[fr] = np.abs(M_).reshape(len(fr), -1).max(1)
        big[fr[-1]:] = big[fr[-1]]
        _key(sk, ob.data, np.clip(big / .02, 0, 1), n, animate)
    return ob


# ------------------------------------------------------------------ what the replay says has come off
def wing_parts(root, objs):
    node = [o for o in objs if re.sub(r"\.\d+$", "", o.name).upper() == "RWING"]
    out = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        up, yes = o, False
        while up and up != root:
            yes |= up in node or bool(re.search(r"(^|_)r_?(ear)?_?wing", up.name, re.I))
            up = up.parent
        if yes:
            out.append(o)
    return out


def at_frame(o, root, f):
    """where o is in the car's axes on a frame, from its own keys"""
    loc, rot, sc, dl, dq = list(o.location), None, list(o.scale), list(o.delta_location), list(o.delta_rotation_quaternion)
    q = list(o.rotation_quaternion) if o.rotation_mode == "QUATERNION" else list(o.rotation_euler.to_quaternion())
    for c in _curves(o):
        t = {"location": loc, "rotation_quaternion": q, "scale": sc, "delta_location": dl, "delta_rotation_quaternion": dq}.get(c.data_path)
        if t is not None:
            t[c.array_index] = c.evaluate(f + 1)
    R = (Quaternion(dq).normalized().to_matrix() @ Quaternion(q).normalized().to_matrix())
    m = np.eye(4)
    m[:3, :3] = np.array(R) * np.array(sc)[None]
    m[:3, 3] = np.array(loc) + dl
    up = np.eye(4)
    if o.parent and o.parent != root:
        up = at_frame(o.parent, root, f)
    return up @ np.array(o.matrix_parent_inverse) @ m if o.parent else m


def _hide(o, f0, to):
    """to: hidden (True) or shown from frame index f0 on, the other way round before"""
    for v, fr in ((not to, 1), (to, max(2, f0 + 1))):
        o.hide_render = o.hide_viewport = v
        for p in ("hide_render", "hide_viewport"):
            o.keyframe_insert(p, frame=fr)


def loose_part(B, ci, src, root, mid, qc, f, half, drag, ring, v, w, copy):
    """hangs the meshes `src` on a thing of their own that rides along with the car until frame f and then flies"""
    e = bpy.data.objects.new(f"lmu_off_{root.name}", None)
    bpy.context.scene.collection.objects.link(e)
    e.hide_render = False
    T = np.eye(4)
    T[:3, :3] = np.array(Quaternion(qc).to_matrix())
    T[:3, 3] = mid
    inv = np.linalg.inv(T)
    for o in src:
        m = at_frame(o, root, f)
        ob = o
        if copy:                                                 # (a wheel turns on its own until then: a still copy takes over)
            ob = o.copy()
            for col in o.users_collection:
                col.objects.link(ob)
            ob.animation_data_clear()
            _hide(o, f, True)
            _hide(ob, f, False)
        ob.parent = e
        ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.delta_location, ob.delta_rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
        ob.matrix_basis = Matrix((inv @ m).tolist())
    B["ride"][len(B["ob"])] = (ci, np.asarray(mid, float), np.asarray(qc, float), copy)
    B["ob"].append(e)
    B["half"].append(half)
    B["drag"].append(drag)
    B["born"].append(f)
    B["ring"].append(ring)
    B["v"].append(v)
    B["w"].append(w)
    return e


def recorded_wing(root, parts, path, car, P, Q, f, n, animate, moved):
    """The replay has the way it really went: four places a second. In between it flies on smoothly."""
    on, A = path
    pt = []
    for o in parts:
        if o.animation_data and any(c.data_path == "hide_render" for c in _curves(o)):
            o.animation_data_clear()
        o.hide_render = o.hide_viewport = False
        m = in_car(o, root)
        pt += [m[:3, :3] @ np.array(c) + m[:3, 3] for c in o.bound_box]
    pt = np.array(pt)
    mid = (pt.min(0) + pt.max(0)) / 2
    on = mid if on is None else on
    B = dict(ob=[], x=[], q=[], v=[], w=[], half=[], drag=[], born=[], ring=[], ride={})
    e = loose_part(B, 0, parts, root, mid, np.array([1.0, 0, 0, 0]), f, np.ones(3), 0, False, np.zeros(3), np.zeros(3), False)
    i = np.arange(n, dtype=float)
    push = np.zeros((n, 3)) if moved is None else moved
    if f > 0:                                                    # from its place on the car
        g = min(n - 1, f)
        A = np.r_[[np.r_[float(f), P[g] + qrot(Q[g], on) + push[g], Q[g]]], A[A[:, 0] > f + .5]]
    T, X, R = A[:, 0], A[:, 1:4], A[:, 4:8].copy()
    for k in range(1, len(R)):
        if R[k] @ R[k - 1] < 0:
            R[k] = -R[k]
    d = np.diff(X, axis=0) / np.maximum(np.diff(T), 1e-3)[:, None]
    m = np.r_[d[:1], (d[1:] + d[:-1]) / 2, d[-1:] * 0]
    still = np.linalg.norm(d, axis=1) < .004
    m[:-1][still] = 0
    m[1:][still] = 0
    k = np.clip(np.searchsorted(T, i, "right") - 1, 0, len(T) - 2)
    h = np.maximum(T[k + 1] - T[k], 1e-3)[:, None]
    u = np.clip((i - T[k])[:, None] / h, 0, 1)
    x = (2 * u ** 3 - 3 * u ** 2 + 1) * X[k] + (u ** 3 - 2 * u ** 2 + u) * h * m[k] + (3 * u ** 2 - 2 * u ** 3) * X[k + 1] + (u ** 3 - u ** 2) * h * m[k + 1]
    x[:, 2] = np.maximum(x[:, 2], np.minimum(X[k, 2], X[k + 1, 2]) - .02)      # (not through the ground on a bounce)
    c = np.clip((R[k] * R[k + 1]).sum(1), -1, 1)[:, None]
    th = np.arccos(c)
    s = np.sin(th)
    q = np.where(s < 1e-3, R[k] * (1 - u) + R[k + 1] * u, (np.sin((1 - u) * th) * R[k] + np.sin(u * th) * R[k + 1]) / np.maximum(s, 1e-3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x = x + qrot(q, np.repeat((mid - on)[None], n, 0))
    b = i < f
    x[b] = P[b] + qrot(Q[b], np.repeat(mid[None], int(b.sum()), 0)) + push[b]
    q[b] = Q[b]
    key_free(e, x, q, animate, None)
    return f"rear wing off at frame {f + 1}, the way the replay has it" if f > 0 else "rear wing already off, where the replay has it"


def come_off(B, root, objs, car, ci, P, Q, n, fps, rng, animate, moved=None):
    """The rear wing and the wheels, when the replay says they're gone; flat tyres. A line about it for the log."""
    H_ = car.get("health")
    if not H_:
        return ""
    said = []
    off = H_["off"]
    vel = np.gradient(P, axis=0) * fps if n > 2 else np.zeros((n, 3))
    W = None
    now = 0
    for f, bits in off:
        new = bits & ~now
        now = bits
        f = int(np.clip(f, 0, n - 1))
        if not new:
            continue
        flying = f > 0 and f < n - 3
        g = min(n - 1, f + max(1, int(.05 * fps)))
        def world(mid):
            return P[f] + qrot(Q[f], mid) + (0 if moved is None else moved[f])
        spin = vel[min(n - 1, f)] * .5 + vel[g] * .5
        if new & 32:
            parts = wing_parts(root, objs)
            if parts and H_.get("wing") is not None and H_["wing"][1][-1, 0] > 2:
                said.append(recorded_wing(root, parts, H_["wing"], car, P, Q, f if flying else 0, n, animate, moved))
            elif parts and not flying:
                for o in parts:
                    o.animation_data_clear() if o.animation_data and any(c.data_path == "hide_render" for c in _curves(o)) else None
                    o.hide_render = True
                said.append("rear wing already gone")
            elif parts:
                pt = []
                for o in parts:
                    m = in_car(o, root)
                    pt += [m[:3, :3] @ np.array(c) + m[:3, 3] for c in o.bound_box]
                pt = np.array(pt)
                mid, half = (pt.min(0) + pt.max(0)) / 2, np.maximum(np.ptp(pt, axis=0) / 2, .03)
                fw = qrot(Q[f], np.array([0, -1.0, 0]))
                loose_part(B, ci, parts, root, mid, np.array([1.0, 0, 0, 0]), f, half * [1, .8, .7], .022, False,
                           spin * rng.uniform(.6, .9) - fw * rng.uniform(0, 2) + [*rng.normal(0, 1.2, 2), rng.uniform(1.8, 4.2)], rng.normal(0, 4.5, 3), False)
                B["x"].append(world(mid))
                B["q"].append(Q[f].copy())
                said.append(f"rear wing off at frame {f + 1}")
        for k, tag in enumerate(("LF", "RF", "LR", "RR")):
            if not new & (1 << k):
                continue
            W = W or wheels(root, objs, n)
            w_ = next((W[t] for t in (tag, tag[::-1]) if t in W), None)
            if w_ is None:
                continue
            t, hub, R, rim, L = w_
            src = []
            for o in L:
                up, yes = o, False
                while up and up != root:
                    yes |= bool(re.search(r"tire|tyre|rim|wheel", up.name, re.I))
                    up = up.parent
                if yes and not o.hide_render:
                    src.append(o)
            if not src:
                continue
            if not flying:
                for o in src:
                    o.hide_render = True
                said.append(f"{tag} wheel already gone")
                continue
            sgn = 1.0 if hub[0] > 0 else -1.0
            mid = hub_track(t, root, n)[f]
            qc = np.array(tuple(Vector((sgn, 0, 0)).to_track_quat("Z", "Y")))
            side = qrot(Q[f], np.array([sgn, 0, 0]))
            ax = qrot(Q[f], np.array([1.0, 0, 0]))
            s_ = float(np.linalg.norm(spin))
            loose_part(B, ci, src, root, mid, qc, f, np.array([R, R, .15]), .004, True,
                       spin * rng.uniform(.85, 1.1) + side * rng.uniform(1.5, 4.5) + [0, 0, rng.uniform(.8, 3.5)], ax * (s_ / R) * .8 + rng.normal(0, 2, 3), True)
            B["x"].append(world(mid))
            B["q"].append(qmul(Q[f], qc))
            said.append(f"{tag} wheel off at frame {f + 1}")
    fl = []
    for k, a, b, ratio in H_["flat"]:
        W = W or wheels(root, objs, n)
        tag = ("LF", "RF", "LR", "RR")[k]
        w_ = next(((t, W[t]) for t in (tag, tag[::-1]) if t in W), None)
        if w_ is None or a >= n:
            continue
        tg, (t, hub, R, rim, L) = w_
        i = np.arange(n)
        d = min(R * (1 - 1 / ratio), .85 * (R - rim)) * np.clip((i - a) / max(1, .5 * fps), 0, 1) * (i <= b)      # (this much smaller is how it rolls)
        T = soft_tyre(root, tg, t, R, rim, n, animate)
        T["flat"] = np.maximum(T["flat"], d)
        T["hub"] = hub_track(t, root, n)
        set_tyre(T, n, animate)
        fl.append(tag)
    if fl:
        said.append("flat " + ", ".join(fl))
    return "; ".join(said)


def dust(h, n, fps, seed=0, wind=(.6, .3)):
    """The burst of a hit, two clouds of bits [(born, places, sizes, how thick)]: pale (tyre and paint dust, straight up in puffs)
    and brown (dirt from under the barrier, low and wide)."""
    rng = np.random.default_rng(seed + h["f"])
    t1 = np.cross([0, 0, 1.0], h["nw"])
    k = float(np.clip((h["v"] - 4) / 14, 0, 1.4))
    if k <= 0:
        return [], []
    out = []
    for kind in (0, 1):
        L = []
        spots = [rng.normal(0, .9) for _ in range(3)]            # it comes up in a few places, not evenly
        for _ in range(int((70, 110)[kind] * (.4 + k))):
            born = h["f"] + int(abs(rng.normal(0, (.05, .10)[kind])) * fps)
            life = int(fps * rng.uniform(1.6, 3.6))
            m = min(life, n - born)
            if m < 4:
                continue
            s = spots[rng.integers(3)] + rng.normal(0, (.25, .8)[kind])
            x0 = h["wall"] if h["wall"] is not None else h["at_w"]
            x0 = np.array([x0[0], x0[1], h["ground"] + rng.uniform(.05, (.9, .4)[kind])]) + t1 * s
            up = rng.uniform(1, 7.5) if kind == 0 else abs(rng.normal(0, 3.0)) + .4
            v = h["nw"] * abs(rng.normal(0, (1.6, 4.0)[kind])) * (.5 + k) + t1 * rng.normal(0, (.7, 2.6)[kind]) + [0, 0, up * (.6 + .5 * k)]
            v = v + .10 * h["after"]
            t = np.arange(m) / fps
            tau = rng.uniform(.22, .5)
            C = x0 + v * (tau * (1 - np.exp(-t / tau)))[:, None]
            C[:, 0] += wind[0] * t * (1 - np.exp(-t))
            C[:, 1] += wind[1] * t * (1 - np.exp(-t))
            C[:, 2] += (.35 if kind == 0 else .12) * t
            C[:, 2] = np.maximum(C[:, 2], h["ground"] + .1)
            z = rng.uniform(.10, .20) + (rng.uniform(.45, .95)) * (1 - np.exp(-t / .55)) + .14 * t
            u = t / (life / fps)
            fade = np.minimum(1, (np.arange(m) + 1) / 2.0) * (1 - u) ** 1.3 * (.6 + .6 * k)
            L.append((born, C.astype(np.float32), z.astype(np.float32), fade.astype(np.float32)))
        out.append(L)
    return out


# ------------------------------------------------------------------ all of it
def run(cars, n, fps, track_objs, ground, animate, cam=None, near=140.0):
    """cars: [(root, its objects, car)]. ground(x, y, z) -> height of the road there. Returns a line for the log, or None."""
    K = float(os.environ.get("LMU_CRASH", "1"))
    HITS.clear()
    MOVED.clear()
    if K <= 0 or n < 12:
        return None
    paths = [path_of(r, n) for r, _, _ in cars]
    walls = Walls(track_objs)
    jobs = []
    for ci, (root, objs, car) in enumerate(cars):
        P, Q = paths[ci]
        hits, known = find_hits(P, fps), []
        for c in sorted(((car.get("health") or {}).get("touch") or []), key=lambda q: -q[4]):      # the replay's own contacts, the worst first
            if c[4] > 300 and all(abs(c[0] - q[0]) > .3 * fps for q in known) and 2 < c[0] < n - 3:
                known.append(c)
        for c in known:
            if c[4] > 900 and all(abs(c[0] - q[0]) > .4 * fps for q in hits):      # one that hardly changed where it was going
                e = float(np.clip((abs(c[3]) - 1.25) / .8, 0, 1))
                u = np.array([-math.copysign(1 - .8 * e, c[1]), math.copysign(.12 + e, c[3]), 0])
                f = int(c[0])
                hits.append((f, qrot(Q[f], u / np.linalg.norm(u)) * min(c[4] / 170, 12.0), float(np.linalg.norm(P[min(n - 1, f + 1)] - P[max(0, f - 1)]) * fps / 2)))
        hits.sort(key=lambda q: q[0])
        if not hits:
            continue
        S = skin(root, objs)
        if not S:
            continue
        H, lo, hi = hull(S)
        good = []
        for f, dv, speed in hits[:6]:
            u = dv / max(1e-6, np.linalg.norm(dv))
            best = None
            for g in range(max(0, f - int(.12 * fps)), min(n, f + int(.12 * fps) + 1), max(1, int(fps / 60))):
                W = P[g] + qrot(np.repeat(Q[g][None], len(H), 0), H)
                face = (W - P[g]) @ u < .2                       # the side that was pushed
                D = np.full(len(H), 9.0)
                T = [None] * len(H)
                for j in np.flatnonzero(face):
                    h = walls.nearest(W[j], 1.6)
                    if h is not None:
                        D[j], T[j] = h[1], h
                j = int(D.argmin())
                if D[j] < 9 and (best is None or D[j] < best[0] - .01):
                    best = (float(D[j]), g, W, D, T)
            other = None
            for cj, (P2, Q2) in enumerate(paths):
                if cj == ci:
                    continue
                g = min(n - 1, f)
                rel = qrot(Q2[g] * CONJ, P[g] + qrot(np.repeat(Q[g][None], len(H), 0), H) - P2[g])
                out = np.linalg.norm(np.maximum(0, np.abs(rel) - [1.0, 2.35, 9]), axis=1)
                if out.min() < .7 and (other is None or out.min() < other[0]):
                    other = (float(out.min()), cj, out, g)
            c = min((q for q in known if abs(q[0] - f) < .25 * fps), key=lambda q: -q[4], default=None)
            if c is not None:                                    # what it was, says the replay
                if c[5] >= 0 and other is not None and cars[other[1]][2].get("id") == c[5]:
                    best = None
                elif c[5] < 0 and best is not None:
                    other = None
            if best is None and other is None:
                print(f"crash: car {car.get('id')} slowed hard at frame {f} but nothing was near", flush=True)
                continue
            if best is not None and (other is None or best[0] <= other[0] + .15):
                _, g, W, D, T = best
                sel = D < D.min() + .22
                wgt = np.exp(-(D[sel] - D.min()) / .08)
                at_w = (W[sel] * wgt[:, None]).sum(0) / wgt.sum()
                h = T[int(D.argmin())]
                nr = h[2] * [1, 1, 0]
                nr = nr / max(1e-6, np.linalg.norm(nr))
                nr = nr if nr @ dv > 0 else -nr
                what, wall_at = h[3], h[0]
            else:
                _, cj, out, g = other
                W = P[g] + qrot(np.repeat(Q[g][None], len(H), 0), H)
                sel = out < out.min() + .15
                at_w = W[sel].mean(0)
                nr, what, wall_at = u, None, None
            vn = abs(float(dv @ nr))
            if vn < 2.0:
                continue
            nc = qrot(Q[g] * CONJ, nr)
            nc[2] = 0
            nc /= max(1e-6, np.linalg.norm(nc))
            at = qrot(Q[g] * CONJ, at_w - P[g])
            if c is not None:                                    # and where on the car
                w_ = np.array([c[1], -c[3]]) - at[:2]
                w_ -= (w_ @ nc[:2]) * nc[:2]
                at[:2] += np.clip(w_, -1.2, 1.2)
            # the crushed plane starts at the outermost skin there
            t = np.linalg.norm(np.cross(H - at, nc)[:, :], axis=1)
            at = at + nc * (((H - at) @ nc)[t < .8].min() if (t < .8).any() else 0)
            gives = bool(what is not None and SOFT.search(what.name + " " + " ".join(m.name for m in what.data.materials if m)))
            tyres = gives and bool(re.search(r"ty[ri]e|tire", what.name + " " + " ".join(m.name for m in what.data.materials if m), re.I))
            wall_in = 0.0 if not gives else float(np.clip(.0024 * vn ** 2, 0, .95) if tyres else np.clip(.0009 * vn ** 2, 0, .35)) * K
            depth = float(np.clip(.0022 * vn ** 2 * (.38 if tyres else .75 if gives else 1) * K, .012, .55))        # (the barrier takes its share)
            good.append(dict(fps=fps, tyres=tyres, wall_in=wall_in, f=int(g), v=vn, dv=dv, speed=speed, n=nc, nw=nr, at=at, at_w=at_w, depth=depth, what=what, wall=wall_at, soft=gives, other=None if what is not None else cj, seed=int(car.get("id") or 0) * 13 + f, root=root))
        if good:
            jobs.append((ci, root, objs, car, S, good, lo, hi))
    if not jobs and not any(c.get("health") for _r, _o, c in cars):
        return None
    rng = np.random.default_rng(11)
    B = dict(ob=[], x=[], q=[], v=[], w=[], half=[], drag=[], born=[], ring=[], ride={})
    n_bend = 0
    crumbs = None
    for ci, root, objs, car, S, good, lo, hi in jobs:
        P, Q = paths[ci]
        far = min((float(np.linalg.norm(P[min(n - 1, h["f"])] - cam[min(len(cam) - 1, h["f"])])) for h in good), default=0) if cam is not None else 0
        i = np.arange(n)
        name = f"{car.get('vehicle') or ''} {os.path.basename(car.get('model') or '')} {car.get('model') or ''}"
        W0 = wheels(root, objs, n)
        fr_ = None
        if far < near and float(os.environ.get("LMU_SHEET", "1")) > 0 and len(W0) == 4 and float(os.environ.get("LMU_FRAME", "1")) > 0:      # what's under the panels that come off
            try:
                import chassis
                out_ = [_tri(o, p) for o, p, _m in S if re.search(r"body|window|chassis", o.name, re.I) and not re.search(r"int_|_in|led", o.name, re.I)]
                pts_ = np.concatenate([p for p, _f in out_])
                zlo_ = float(np.percentile(np.concatenate([p for _o, p, _m in S])[:, 2], .1))
                fr_ = chassis.build(np.r_[np.percentile(pts_, .1, 0)[:2], zlo_], np.percentile(pts_, 99.9, 0), [w[1] for w in W0.values()], bool(PROTO.search(name)), name,
                                    int(car.get("id") or 0), chassis.roof_of(pts_), out_).make("lmu_frame", bpy.context.scene.collection, Matrix.Identity(4))
                fr_.parent = root
                fr_.matrix_parent_inverse = Matrix.Identity(4)
                fr_.matrix_basis = Matrix.Identity(4)
            except Exception as e:  # noqa: BLE001
                print(f"crash: no frame ({type(e).__name__} {e})", flush=True)
        body, D, back, skin_ = soft_hits(S, good, P, Q, paths, n, fps, ground, walls, W0, name, far < near, None if fr_ is None else _tri(fr_, _car_points(fr_, np.eye(4))))
        moved_ = (lambda p, f: skin_.move(p, f)) if skin_ is not None else (lambda p, f: soft.spread(body, D[f], p))
        if fr_ is not None:
            if skin_ is None:
                bpy.data.objects.remove(fr_)
            else:
                objs.append(fr_)
        off_ = panels(S, body, D, W0, lo, hi, n, rng, skin_=skin_, hard=max(h["v"] for h in good)) if far < near else []
        S = skin(root, objs)
        torn = tear(S, good, rng) if far < near else []
        S = skin(root, objs + [t[1] for t in torn] + [g[1] for p_ in off_ for g in p_[2]])
        if skin_ is not None:
            import sheet
            n_bend += sheet.follow(S, skin_, n, animate, _car_points)
        else:
            n_bend += bend_soft(S, body, D, good, n, animate)
        # the replay's car is stiff and stops at the wall: let the crushed nose reach it
        inside = cam is not None and min(np.linalg.norm(P[min(n - 1, k)] - cam[min(len(cam) - 1, k)]) for k in range(0, n, max(1, n // 50))) < 3
        dl, dq = np.zeros((n, 3)), np.tile([1.0, 0, 0, 0], (n, 1))
        health = car.get("health")
        dl += back
        MOVED[car.get("id")] = back
        W = wheels(root, objs, n)
        for h in good:
            for k, sim in (h.get("wheels") or {}).items():        # the ones that were hit themselves
                if k in W:
                    flat = shove_wheel(root, k, W, sim, h, n, fps, animate, known=health is not None)
                    h["wheel"] = f"{h.get('wheel') or ''} {k} (back {np.linalg.norm(sim['u'][-1]) * 100:.0f} cm, rim {sim['rim'][-1] * 1000:.0f} mm)".strip()
                    a = np.clip((i - h["f"]) / (.15 * fps), 0, 1)
                    dl[:, 2] -= flat * .25 * a
                    del W[k]
            if not W or h["v"] < 4.5 or h.get("wheels"):
                continue
            gap = {k: np.linalg.norm(np.maximum(0, np.abs((w_[1] - h["at"])[:2]) - [.15, w_[2]])) for k, w_ in W.items()}
            k = min(gap, key=gap.get)
            if gap[k] > .75 + h["depth"] or W[k] is None:
                continue
            flat = damage_wheel(root, k, W, h, n, fps, animate, known=health is not None)
            hub = W[k][1]
            down = flat
            a = np.clip((i - h["f"]) / (.15 * fps), 0, 1)
            dl[:, 2] -= down * .25 * a                            # that corner goes down by half, the ones next to it by a quarter
            qd = Quaternion((1, 0, 0), math.copysign(down * .125 / 1.35, -hub[1])) @ Quaternion((0, 1, 0), math.copysign(down * .125 / .82, hub[0]))
            # in the world: turned by the car's own heading
            for g in range(n):
                q0 = Quaternion(Q[g])
                qg = q0 @ Quaternion().slerp(qd, float(a[g])) @ q0.inverted()
                dq[g] = qmul(np.array(tuple(qg)), dq[g])
            h["wheel"] = k
            del W[k]
        fr = np.arange(1, n + 1, dtype=np.float32)
        animate(root, "delta_location", dl.T.tolist(), fr)
        animate(root, "delta_rotation_quaternion", dq.T.tolist(), fr)
        # pieces
        scene = bpy.context.scene
        vel = np.gradient(P, axis=0) * fps
        fly_panels(B, off_, moved_, ci, P, Q, dl, good, vel, n, fps, rng)
        if off_:
            print(f"crash: car {car.get('id')} loses " + ", ".join(f"{p_[0]} (frame {p_[1] + 1})" for p_ in off_), flush=True)
        for name, f_, _got in off_:                               # and the lamps in it light nothing any more
            s_ = {"front bumper": -1, "rear bumper": 1}.get(name)
            for o in objs if s_ else ():
                if (o.type == "LIGHT" or o.type == "MESH" and re.search(r"flare|beam", o.name, re.I)) and not o.hide_render and in_car(o, root)[1, 3] * s_ > .9 \
                        and not any(c.data_path == "hide_render" for c in _curves(o)):
                    _hide(o, int(np.clip(f_, 1, n - 3)), True)
        for o, cover, hi_, pieces, m in torn:
            f = min(n - 3, good[hi_]["f"] + int(round(.035 * fps)))     # it holds for a moment
            cover.hide_render = cover.hide_viewport = False
            for p in ("hide_render", "hide_viewport"):
                cover.keyframe_insert(p, frame=1)
            cover.hide_render = cover.hide_viewport = True
            for p in ("hide_render", "hide_viewport"):
                cover.keyframe_insert(p, frame=f + 1)
            for pc in pieces:
                me = pc.data
                v = np.empty(len(me.vertices) * 3, np.float32)
                me.vertices.foreach_get("co", v)
                c = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
                c = c + moved_(c, f)                                  # as bent as it was when it came off
                mid = (c.min(0) + c.max(0)) / 2
                # its own axes along the sheet
                ax = np.linalg.svd(c - c.mean(0), full_matrices=False)[2] if len(c) > 3 else np.eye(3)
                if np.linalg.det(ax) < 0:
                    ax[2] *= -1
                l = (c - mid) @ ax.T
                off = (l.min(0) + l.max(0)) / 2
                mid, l = mid + off @ ax, l - off
                nr = np.empty(len(me.loops) * 3, np.float32)
                me.corner_normals.foreach_get("vector", nr)
                me.vertices.foreach_set("co", l.astype(np.float32).ravel())
                me.normals_split_custom_set((nr.reshape(-1, 3) @ np.linalg.inv(m[:3, :3]) @ ax.T).tolist())
                me.update()
                pc.parent = None
                pc.matrix_world = Matrix.Identity(4)
                pc.modifiers.clear()
                thick(pc)
                half = np.maximum(np.ptp(l, axis=0) / 2, .004)
                qc = np.array(tuple(Matrix(ax.T.tolist()).to_quaternion()))
                fa = float(np.sort(half)[1:].prod() * 4)
                add(B, pc, P[f] + dl[f] + qrot(Q[f], mid), qmul(Q[f], qc), half, .02, f, good[hi_], vel, P, Q, mid, rng, 1.0, sail=.7 * fa / max(.03, 3.2 * fa))
        if crumbs is None:
            mat = carbon_material()
            crumbs = [crumb_mesh(rng, k, mat) for k in range(8)]
        for h in good:
            if far > near:
                continue
            f = min(n - 3, h["f"] + int(round(.02 * fps)))
            for _ in range(int(np.clip(5 * (h["v"] - 2), 4, 90))):
                me, hf = crumbs[rng.integers(8)]
                s = float(np.clip(rng.lognormal(-3.9, .55), .007, .09))
                ob = bpy.data.objects.new("lmu_crumb", me)
                scene.collection.objects.link(ob)
                ob.scale = (s,) * 3
                t1 = np.cross([0, 0, 1.0], h["n"])
                c = h["at"] + h["n"] * h["depth"] * rng.uniform(.2, 1) + t1 * rng.normal(0, .35) + [0, 0, rng.uniform(-.12, .30)]
                q = rng.normal(0, 1, 4)
                add(B, ob, P[f] + dl[f] + qrot(Q[f], c), q / np.linalg.norm(q), np.maximum(hf * s, .003), .03 + .0006 / s, f + int(rng.exponential(.04 * fps)), h, vel, P, Q, c, rng, 1.35)
        for h in good:
            if h["what"] is None or not h["soft"] or far > near:
                continue
            h["moved"] = 0
            for o in walls.around(h["wall"], 1.0):
                same = o == h["what"] or SOFT.search(o.name + " " + " ".join(m.name for m in o.data.materials if m))
                if re.search(r"fence|pole|post|tree|light|cable|bridge|building|concrete", o.name, re.I) and o != h["what"]:
                    continue
                if h.get("sim") is None:
                    continue
                cut = push_barrier(o, h, n, animate, None if same else .06)
                if cut:
                    track_objs.append(cut)
                    h["moved"] += 1
            if h["tyres"] and h["v"] > 8:
                loose_tyres(B, h, fps, n, rng)
        for h in good:
            if far < near:
                p = P[h["f"]]
                HITS.append(dict(h, car=car.get("id"), ground=float(ground(*p)), after=vel[min(n - 1, h["f"] + max(4, int(.08 * fps)))]))
        print(f"crash: car {car.get('id')} " + "; ".join(
            f"frame {h['f'] + 1}: {h['speed'] * 3.6:.0f} km/h, {h['v'] * 3.6:.0f} km/h into {h['what'].name if h['what'] is not None else 'another car'}"
            f"{f" (pushed {h['wall_in'] * 100:.0f} cm, {h.get('moved', 0)} meshes, {h.get('flew', 0)} tyres away)" if h['soft'] else ''}, {h.get('g', 0):.0f} g, crushed {h['depth'] * 100:.0f} cm, wheel {h.get('wheel')}" for h in good), flush=True)
    for ci, (root, objs, car) in enumerate(cars):
        P, Q = paths[ci]
        w = come_off(B, root, objs, car, ci, P, Q, n, fps, rng, animate, MOVED.get(car.get("id")))
        if w:
            print(f"crash: car {car.get('id')} in the replay: {w}", flush=True)
    if B["ob"]:
        A = {k: np.array(B[k], float) for k in ("x", "q", "v", "w", "half", "drag")}
        born = np.clip(np.array(B["born"], int), 0, n - 2)
        kick = [(P, Q, ci if any(j[0] == ci for j in jobs) else None, 1.0, 2.35) for ci, (P, Q) in enumerate(paths)]
        X, R = simulate(A["x"], A["q"], A["v"], A["w"], A["half"], A["drag"], born, n, fps, ground, walls, kick, ring=np.array(B["ring"], bool),
                        sail=np.array((B.get("sail", []) + [0.0] * len(B["ob"]))[:len(B["ob"])]), low=np.isin(np.arange(len(B["ob"])), B.get("low", [])), shape=B.get("shape"))
        for k, ob in enumerate(B["ob"]):
            if k in B["ride"]:                                     # on the car until then
                ci, mid, qc, hide = B["ride"][k]
                P, Q = paths[ci]
                b = born[k] + 1
                m_ = MOVED.get(cars[ci][2].get("id"))
                X[:b, k] = P[:b] + qrot(Q[:b], np.repeat(mid[None], b, 0)) + (0 if m_ is None else m_[:b])
                R[:b, k] = qmul(Q[:b], np.repeat(qc[None], b, 0))
                key_free(ob, X[:, k], R[:, k], animate, None)
                continue
            key_free(ob, X[:, k], R[:, k], animate, int(born[k]))
    return f"crash: {len(jobs)} cars, {n_bend} parts bent, {len(B['ob'])} pieces flying"


def add(B, ob, x, q, half, drag, born, h, vel, P, Q, at, rng, wild, sail=0.0):
    """one loose piece and how it leaves the car"""
    f = h["f"]
    n = len(vel)
    before, after = vel[max(0, f - 3)], vel[min(n - 1, f + max(4, int(.08 * h["fps"])))]
    k = rng.uniform(.15, .85)
    v = before * k + after * (1 - k)
    into = v @ h["nw"]
    if into < 0:                                                   # nothing flies on through the wall
        v = v - h["nw"] * into * rng.uniform(1.05, 1.45)
    e = h["v"]
    v = v + h["nw"] * abs(rng.normal(0, .16 * e)) * wild + rng.normal(0, .09 * e, 3) * wild
    v[2] = abs(rng.normal(0, .15 * e)) * wild + rng.uniform(0, 1.2)
    S = B.setdefault("sail", [])
    S += [0.0] * (len(B["ob"]) - len(S)) + [sail]
    B["ob"].append(ob)
    B["x"].append(np.asarray(x, float) + h["nw"] * .04)
    B["q"].append(q)
    B["v"].append(v)
    B["w"].append(rng.normal(0, min(32, 4 + 1.6 * e), 3))
    B["half"].append(half)
    B["drag"].append(drag)
    B["born"].append(born)
    B["ring"].append(False)
