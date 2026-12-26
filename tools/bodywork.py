"""Damage that stays on a car until its team takes it off again: dents from the knocks it had before the shot (car_health: dents), and
the new nose, tail or rear wing it gets at a stop where the replay kept it on its jacks much longer than for tyres (car_health: a
stop's sixth value).  Two people for each end, the way WEC teams do it: catches open, off with it, into the garage, the new one on.
LMU_REPAIR=0 leaves the change out, LMU_DENTS=0 the old dents."""
import math, os, re, types
import bpy
import numpy as np
from mathutils import Matrix, Vector

import crash
import parts
import performer as pf

PAINT = re.compile(r"CARBODY|(^|_)BODY|PAINT|LIVERY", re.I)
STUCK = re.compile(r"DECAL|STICKER|BADGE|LOGO", re.I)
INSIDE = re.compile(r"chassis(?!.?led)|engine|susp|floor|cage|cockpit|(^|_)int(_|$)|interior|wiper|aerial|antenna|exhaust|radiator|cable|gearbox|under|windows?_?in", re.I)
STAYS = re.compile(r"susp|cage|cockpit|(^|_)int(_|$)|interior|wiper|aerial|antenna|cable|gearbox|windows?_?in", re.I)


def _co(me):
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    return v.reshape(-1, 3)


def _attr(me, name, v=None):
    """a value per vertex that goes along when the mesh is cut"""
    a = me.attributes.get(name)
    if v is None:
        if a is None:
            return None
        v = np.empty(len(me.vertices) * 3, np.float32)
        a.data.foreach_get("vector", v)
        return v.reshape(-1, 3)
    if a is None:
        a = me.attributes.new(name, "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("vector", np.asarray(v, np.float32).ravel())


def _worth(me, name, v):
    a = me.attributes.get(name) or me.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(v, np.float32))


def scar(mat):
    """The paint shows what `lmu_scar` says at each place: scraped down to the carbon, and broken away where it's highest."""
    nt = mat.node_tree
    if nt is None or nt.nodes.get("lmu_scar"):
        return
    out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL" and x.is_active_output), None)
    P = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
    if P is None or out is None:
        return
    N, L = nt.nodes.new, nt.links.new

    def math_(op, a, b, clamp=False):
        n = N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    at = N("ShaderNodeAttribute")
    at.name, at.attribute_name = "lmu_scar", "lmu_scar"
    co = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 5.5)           # (scrapes run along the car)
    L(co.outputs["Object"], mp.inputs["Vector"])

    def noise(vec, scale, detail, rough=.6):
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        L(vec, n.inputs["Vector"])
        return n.outputs[0]
    fac = at.outputs["Fac"]
    streak = math_("ADD", math_("MULTIPLY", noise(mp.outputs[0], 7.0, 5.0, .72), .75), math_("MULTIPLY", noise(co.outputs["Object"], 3.1, 2.0), .45), False)
    bare = math_("MULTIPLY", math_("SUBTRACT", math_("ADD", math_("MULTIPLY", fac, .72), streak), 1.02), 9.0, True)
    bare = math_("MULTIPLY", bare, math_("MULTIPLY", fac, 6.0, True))
    hole = math_("MULTIPLY", math_("SUBTRACT", math_("ADD", math_("MULTIPLY", fac, .80), math_("MULTIPLY", noise(co.outputs["Object"], 9.0, 4.0, .55), .62)), 1.07), 60.0, True)

    def mix(name, value, f):
        s_ = P.inputs.get(name)
        if s_ is None:
            return
        color = s_.type == "RGBA"
        m = N("ShaderNodeMix")
        m.data_type = "RGBA" if color else "FLOAT"
        a, b = (m.inputs[6], m.inputs[7]) if color else (m.inputs[2], m.inputs[3])
        if s_.is_linked:
            L(s_.links[0].from_socket, a)
        else:
            a.default_value = s_.default_value
        b.default_value = value
        L(f, m.inputs[0])
        L(m.outputs[2 if color else 0], s_)
    mix("Base Color", (.028, .028, .030, 1), bare)
    mix("Roughness", .62, bare)
    mix("Metallic", 0.0, bare)
    mix("Coat Weight", 0.0, bare)
    mix("Alpha", 0.0, hole)
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"


def old_dents(cars):
    """[(root, its objects, car with its health)]: pushes in what earlier knocks pushed in. Returns how many cars."""
    if os.environ.get("LMU_DENTS", "1") == "0":
        return 0
    done = 0
    for root, objs, car in cars:
        L = (car.get("health") or {}).get("dents") or []
        if not L:
            continue
        S = crash.skin(root, objs)
        if not S:
            continue
        H, lo, _hi = crash.hull(S)
        F = []
        for left, fwd, _v, *place in L:
            dv = math.hypot(left, fwd)
            n = np.array([left, -fwd, 0]) / dv                   # (the car's axes: x to its left, y backwards)
            s = H @ n
            if place:                                            # the replay says where
                c = np.array([place[0], -place[1], 0])
                r_ = (H - c) - np.outer((H - c) @ n, n)
                r_[:, 2] = 0
                ok = np.linalg.norm(r_, axis=1) < .30
                if ok.sum() > 3:
                    s = np.where(ok, s, 9e9)
            near = H[s < s.min() + .10]
            at = near.mean(0)
            at = at + n * (s.min() - at @ n)
            F.append((at, n, float(np.clip(.0011 * dv ** 2, .02, .17)), int(car.get("id") or 0) * 13 + int(dv * 10)))
        rng = np.random.default_rng(int(car.get("id") or 0) + 5)
        spots = []                                               # where it touched, and a corner that's worse than the rest
        for at, n, dep, _s in F:
            t1 = np.array([-n[1], n[0], 0])
            c = at + t1 * rng.choice([-1, 1]) * rng.uniform(.35, .62) + [0, 0, rng.uniform(-.05, .08)]
            spots.append((at, n, np.clip(dep / .09, .35, 1.0), .55 + 2.2 * dep, c, .20 + 1.1 * dep, float(np.clip((dep - .06) / .08, 0, 1))))
        for o, p, m in S:
            d = sum(crash.crush(p, at, n, dep, lo, seed) for at, n, dep, seed in F)
            if np.abs(d).max() < 1.5e-3:
                continue
            if o.data.users > 1:
                o.data = o.data.copy()
            me = o.data
            co = _co(me)
            _attr(me, "lmu_new", co)                             # as it was made: the spare one looks like this
            me.vertices.foreach_set("co", (co + d @ np.linalg.inv(m[:3, :3]).T).astype(np.float32).ravel())
            me.update()
            hit = [x for x in me.materials if x and x.node_tree and (PAINT.search(x.name) or STUCK.search(x.name))]
            if not hit or INSIDE.search(o.name) and not any(STUCK.search(x.name) for x in hit):
                continue
            q = np.zeros(len(p))
            for at, n, k, wide, c, r_, bad in spots:
                s = (p - at) @ n
                far = np.linalg.norm((p - at) - np.outer(s, n), axis=1)
                q = np.maximum(q, k * .78 * np.clip(1.25 - far / wide, 0, 1) * np.clip(1.2 - s / .22, 0, 1))
                q = np.maximum(q, bad * np.clip(1.35 - np.linalg.norm((p - c) * [1, 1, 1.2], axis=1) / r_, 0, 1))
            _worth(me, "lmu_scar", q)
            for x in hit:
                scar(x)
        done += 1
        print(f"old damage: car {car.get('id')} " + ", ".join(f"{math.hypot(q[0], q[1]):.0f} m/s from {'ahead' if q[1] < -abs(q[0]) else 'behind' if q[1] > abs(q[0]) else 'the side'}" for q in L), flush=True)
    return done


# ------------------------------------------------------------------ taking the shell off
def solid(o, m):
    """where a piece is, in the car's axes: only the points its faces use"""
    lv = np.empty(len(o.data.loops), np.int32)
    o.data.loops.foreach_get("vertex_index", lv)
    return crash._car_points(o, m)[np.unique(lv)]


def _polys(me):
    n = len(me.polygons)
    ls, lt, mi = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    me.polygons.foreach_get("material_index", mi)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    return ls, lt, mi, lv


def _islands(p, ls, lt, lv, on):
    """a number for each face of `on`: faces that hang together have the same"""
    key = np.unique(np.round(p / 2e-4).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    f = np.repeat(np.arange(len(ls)), lt)
    k = on[f]
    f, v = f[k], key[lv[k]]
    lab = np.arange(len(ls))
    for _ in range(400):
        lo = np.full(key.max() + 1, len(ls))
        np.minimum.at(lo, v, lab[f])
        new = lab.copy()
        np.minimum.at(new, f, lo[v])
        if (new == lab).all():
            break
        lab = new
    return lab


def _slice(o, m, faces, y, ax=1):
    """cuts these faces along the plane across the car at y (ax=2: the level plane at that height); the shading stays"""
    import bmesh
    me = o.data
    nr = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", nr)
    me.attributes.new("lmu_cn", "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", nr)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    g = set()
    for i in faces:
        fc = bm.faces[i]
        g.add(fc)
        g.update(fc.edges)
        g.update(fc.verts)
    e = np.eye(3)[ax]
    at = np.linalg.inv(m) @ np.r_[e * y, 1.0]
    bmesh.ops.bisect_plane(bm, geom=list(g), dist=1e-5, plane_co=Vector(at[:3]), plane_no=Vector(m[:3, :3].T @ e).normalized())
    bm.to_mesh(me)
    bm.free()
    at = me.attributes.get("lmu_cn")
    nr = np.empty(len(me.loops) * 3, np.float32)
    at.data.foreach_get("vector", nr)
    me.attributes.remove(at)
    nr = nr.reshape(-1, 3)
    me.normals_split_custom_set((nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-6)).tolist())


def _now(o, f):
    """its vertices as a crash in this shot has left them on frame f"""
    sk = o.data.shape_keys
    if not sk:
        return None
    base = np.empty(len(o.data.vertices) * 3, np.float32)
    sk.key_blocks[0].data.foreach_get("co", base)
    out = base.copy()
    val = {c.data_path: c.evaluate(f + 1) for c in crash._curves(sk)}
    for k in sk.key_blocks[1:]:
        w = val.get(f'key_blocks["{k.name}"].value', k.value)
        if abs(w) > 1e-4:
            co = np.empty_like(base)
            k.data.foreach_get("co", co)
            out += w * (co - base)
    return out.reshape(-1, 3)


def _reach(p, ls, lv, cut, sgn, ax=1):
    """how far each face is beyond the cut: at least, at most, in the middle"""
    q = (p[:, ax] - cut) * sgn
    a, b = np.minimum.reduceat(q[lv], ls), np.maximum.reduceat(q[lv], ls)
    return a, b, np.add.reduceat(q[lv], ls) / np.maximum(np.diff(np.r_[ls, len(lv)]), 1)


def seams(root, objs, hubs, R, front):
    """Where a prototype's nose (or tail) parts from the rest along the gaps between its panels (panels.py): {object: which of its faces
    come off}, a tree of all painted faces with the same said of them, and how far forward and back the piece goes. None: not known."""
    import subprocess, tempfile
    from mathutils import kdtree
    half, flat, cost = None, None, 0.0
    while True:
        L = []
        for o, p, m in crash.skin(root, objs):
            names = [x.name if x else "" for x in o.data.materials] or [""]
            paint = np.array([bool(PAINT.search(x)) for x in names])
            if INSIDE.search(o.name) or not paint.any():
                continue
            ls, lt, mi, lv = _polys(o.data)
            on = paint[np.minimum(mi, len(names) - 1)]
            if flat is not None:                                 # straight across the middle
                a, b, _c = _reach(p, ls, lv, flat, 1.0)
                w = np.maximum.reduceat(np.abs(p[lv, 0]), ls)
                x = np.flatnonzero(on & (a < -1e-4) & (b > 1e-4) & (w < .56 * half))
                if len(x):
                    if o.data.users > 1:
                        o.data = o.data.copy()
                    _slice(o, m, x, flat)
                    p = crash._car_points(o, m)
                    ls, lt, mi, lv = _polys(o.data)
                    on = paint[np.minimum(mi, len(names) - 1)]
            L.append((o, p[lv], lt, on))
        if not L:
            return None
        P, F, on = (np.concatenate([q[i] for q in L]) for i in (1, 2, 3))
        half = float(np.percentile(np.abs(P[:, 0]), 99))
        at = [hubs["F"][1], hubs["R"][1], R, hubs["F" if front else "R"][2] - (R if front else 0), front, half] + ([flat] if flat is not None else [])
        with tempfile.TemporaryDirectory() as d:
            try:
                np.savez(d + "/in.npz", P=P.astype(np.float32), F=F, on=on, at=at)
                r = subprocess.run(["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "panels.py"), d + "/in.npz", d + "/out.npy"], capture_output=True, text=True, timeout=180)
                if r.returncode:
                    raise RuntimeError((r.stderr.strip().splitlines() or ["?"])[-1])
                got = np.load(d + "/out.npy")
            except Exception as e:  # noqa: BLE001
                print(f"repair: the gaps between its panels: {type(e).__name__} {e}", flush=True)
                return None
        cost = float(r.stdout.split()[-1])
        if front and flat is None and cost > .3:
            flat = hubs["F"][1] + .1 * R
            continue
        break
    if got.sum() < 60:
        return None
    st = np.r_[0, np.cumsum(F)[:-1]]
    mid = np.stack([np.add.reduceat(P[:, j], st) / F for j in range(3)], 1)
    k = np.flatnonzero(on)
    T = kdtree.KDTree(len(k))
    for i in k:
        T.insert(mid[i], int(i))
    T.balance()
    of, i = {}, 0
    for o, _p, F0, _on in L:
        of[o] = got[i:i + len(F0)]
        i += len(F0)
    q = mid[got & on]
    side = q[np.abs(q[:, 0]) > .55 * np.abs(q[:, 0]).max()]
    e = float(np.percentile(side[:, 1], 99) if front else np.percentile(side[:, 1], 1))
    c = q[np.abs(q[:, 0]) < .18]
    c = float((np.percentile(c[:, 1], 99) if front else np.percentile(c[:, 1], 1)) if len(c) > 20 else e)
    print(f"repair: its {'nose' if front else 'tail'} parts along its panels ({cost:.2f} m of it cut{', straight across the middle' if flat is not None else ''}), at the side {e:.2f}, in the middle {c:.2f}", flush=True)
    return types.SimpleNamespace(of=of, tree=T, got=got, side=e, mid=c)


def shell(root, objs, cut, front, skip, frame, deep=None, level=None, block=None, seam=None):
    """The bodywork in front of (or behind) y = cut comes off as one: [(what it was part of, the piece)]. The rest stays.
    seam: where it parts, if that's known (seams).
    deep: splitter, arches and the like go with it from there on, above `level`. block: what the game's engine has up to there goes too
    (a black wall, with something better in its place)."""
    out = []
    for o, p, m in crash.skin(root, objs):
        if o in skip:
            continue
        me = o.data
        names = [x.name if x else "" for x in me.materials] or [""]
        sgn = -1.0 if front else 1.0
        if ((p[:, 1] - cut) * sgn).max() < .01:
            continue
        stays = bool(STAYS.search(o.name))
        engine = bool(re.search("engine", o.name, re.I))
        inside = bool(INSIDE.search(o.name))
        paint = np.array([bool(PAINT.search(x)) for x in names])
        stuck = np.array([bool(STUCK.search(x)) for x in names])
        if stays or engine and block is None or inside and not engine and deep is None and not (paint | stuck).any():
            continue
        if me.users > 1:
            me = o.data = me.copy()
        now = _now(o, frame)
        if now is not None:
            _attr(me, "lmu_now", now)

        def faces():
            p_ = crash._car_points(o, m)
            ls, lt, mi, lv = _polys(o.data)
            return p_, ls, lt, np.minimum(mi, len(names) - 1), lv
        p, ls, lt, mi, lv = faces()
        if engine:
            on = np.ones(len(ls), bool)
            a, b, _c = _reach(p, ls, lv, block, 1.0)
            lab = _islands(p, ls, lt, lv, on)
            far = np.full(len(ls), -9.0)
            np.maximum.at(far, lab, b)
            take = far[lab] < 0
        elif seam is not None and not inside:                    # along its own gaps; what's no paint goes with what it sits on
            take = (seam.of[o] if o in seam.of else np.zeros(len(ls), bool)) & paint[mi]
            take |= _with(seam, p, ls, lt, lv, ~paint[mi]) > .5
        else:
            hard = inside and deep is not None                   # splitter, arches: cut wherever the plane goes through
            solid = np.ones(len(names), bool) if hard else paint
            line = deep if hard else cut
            a, b, _c = _reach(p, ls, lv, line, sgn)
            up = _reach(p, ls, lv, level, 1.0, 2) if hard and level is not None else None
            bits = None
            if hard and seam is not None:                        # catches, bolts, vents in the paint: with their panel, and whole
                bits = _with(seam, p, ls, lt, lv, np.ones(len(ls), bool), .035, .45)
                o.data.attributes.new("lmu_bit", "FLOAT", "FACE").data.foreach_set("value", bits.astype(np.float32))
            x = np.flatnonzero(solid[mi] & (a < -1e-4) & (b > 1e-4) & (True if up is None else up[1] > 0) & (True if bits is None else bits < 0))
            if len(x):
                _slice(o, m, x, line)
                p, ls, lt, mi, lv = faces()
            if up is not None:
                a, b, c = _reach(p, ls, lv, line, sgn)
                up = _reach(p, ls, lv, level, 1.0, 2)
                x = np.flatnonzero((c > 0) & (up[0] < -1e-4) & (up[1] > 1e-4) & (True if bits is None else _bits(o) < 0))
                if len(x):
                    _slice(o, m, x, level, 2)
                    p, ls, lt, mi, lv = faces()
            a, b, mid = _reach(p, ls, lv, line, sgn)
            take = solid[mi] & (mid > 0)
            if up is not None:
                take &= _reach(p, ls, lv, level, 1.0, 2)[2] > 0
            if bits is not None:
                bits = _bits(o)
                take = np.where(bits < 0, take, bits > .5)
                o.data.attributes.remove(o.data.attributes["lmu_bit"])
            a, b, mid = _reach(p, ls, lv, cut, sgn)
            rest = ~take & (b > 0) & (stuck[mi] if inside else ~paint[mi]) & (seam is None)
            if rest.any():                                       # lamps, plates, stickers: with it or not, but whole
                lab = _islands(p, ls, lt, lv, rest)
                low, sm, ct = np.full(len(ls), 9.0), np.zeros(len(ls)), np.zeros(len(ls))
                np.minimum.at(low, lab[rest], a[rest])
                np.add.at(sm, lab[rest], mid[rest])
                np.add.at(ct, lab[rest], 1)
                take |= rest & np.where(stuck[mi], sm[lab] / np.maximum(ct[lab], 1) > 0, low[lab] > -.05)
        sel = np.flatnonzero(take)
        if len(sel) < 2:
            continue
        piece = crash._part(o, sel, f"lmu_shell_{o.name}")
        crash._keep(o, np.flatnonzero(~take))
        got = _attr(piece.data, "lmu_now")
        if got is not None:
            piece.data.vertices.foreach_set("co", got.ravel())
            piece.data.update()
        out.append((o, piece, bool(paint.any()) and not inside and not engine))
    return _tidy(out, root)


def _bits(o):
    a = o.data.attributes["lmu_bit"]
    v = np.empty(len(a.data), np.float32)
    a.data.foreach_get("value", v)
    return v


def _with(seam, p, ls, lt, lv, on, near=9.0, small=9.0):
    """for every face of the parts `on`: 1 if the painted panels it sits on come off, 0 if they stay, -1 if it isn't small, or near none"""
    lab = _islands(p, ls, lt, lv, on)
    out = np.full(len(ls), -1.0)
    f = np.flatnonzero(on)
    if not len(f):
        return out
    o = f[np.argsort(lab[f], kind="stable")]
    cut_ = np.flatnonzero(np.r_[True, lab[o][1:] != lab[o][:-1]])
    mid = np.add.reduceat(p[lv], ls)
    mid = mid / lt[:, None]
    for g in np.split(o, cut_[1:]):
        c = mid[g]
        if small < 9 and np.linalg.norm(c.max(0) - c.min(0)) > small:
            continue
        s = g[np.linspace(0, len(g) - 1, min(len(g), 14)).astype(int)]
        r = [seam.tree.find(mid[i]) for i in s]
        if np.median([q[2] for q in r]) > near:
            continue
        out[g] = float(np.mean([seam.got[q[1]] for q in r]) > .5)
    return out


def _tidy(out, root):
    """bolts and strips that hang in the air beside the piece they'd come off with: gone. What's within a few centimetres of the big
    parts, or of something that is, stays."""
    G, L = .025, []
    for n, (_o, q, big) in enumerate(out):
        p = crash._car_points(q, crash.in_car(q, root))
        ls, lt, _mi, lv = _polys(q.data)
        if not len(ls):
            continue
        lab = _islands(p, ls, lt, lv, np.ones(len(ls), bool))
        f = np.repeat(np.arange(len(ls)), lt)
        names, idx = np.unique(lab, return_inverse=True)
        idx = idx.ravel()
        lo, hi = np.full((len(names), 3), 9e9), np.full((len(names), 3), -9e9)
        np.minimum.at(lo, idx[f], p[lv])
        np.maximum.at(hi, idx[f], p[lv])
        nx = np.arange(len(lv)) + 1                              # along every edge a point each 2 cm
        nx[ls + lt - 1] = ls
        a, b = p[lv], p[lv[nx]]
        k = np.clip(np.ceil(np.linalg.norm(b - a, axis=1) / .02), 1, 60).astype(int)
        e = np.repeat(np.arange(len(lv)), k)
        u = (np.arange(len(e)) - np.repeat(np.cumsum(k) - k, k)) / k[e]
        w = np.floor((a[e] + (b[e] - a[e]) * u[:, None]) / G).astype(np.int64) + 4096
        L.append((n, q, idx, np.linalg.norm(hi - lo, axis=1), w[:, 0] << 26 | w[:, 1] << 13 | w[:, 2], idx[f][e]))
    if not L:
        return [(o, q) for o, q, _b in out]
    vox = np.unique(np.concatenate([q[4] for q in L]))
    hit = np.zeros(len(vox), bool)
    for _n, _q, _i, size, w, of in L:
        hit[np.searchsorted(vox, w[size[of] > .45])] = True
    nb = [x << 26 for x in (-1, 0, 1)]
    nb = [x + (y << 13) + z for x in nb for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z]
    new = vox[hit]
    for _ in range(200):
        at = np.unique(np.concatenate([new + d for d in nb])) if len(new) else new
        k = np.searchsorted(vox, at)
        k = k[(k < len(vox))]
        k = np.unique(np.searchsorted(vox, at[np.isin(at, vox, assume_unique=True)])) if len(at) else k
        k = k[~hit[k]]
        if not len(k):
            break
        hit[k] = True
        new = vox[k]
    lost = 0
    for _n, q, idx, size, w, of in L:
        ok = np.zeros(len(size), bool)
        ok[of[hit[np.searchsorted(vox, w)]]] = True
        if not ok.all() and ok.any():
            crash._keep(q, np.flatnonzero(ok[idx]))
            lost += int((~ok).sum())
    if lost:
        print(f"repair: {lost} loose bits left out", flush=True)
    return [(o, q) for o, q, _b in out]


def bonnet(root, objs, y0, high):
    """The lid over the front of a GT3, from y0 to the windscreen: ([(what it was part of, the piece)], its middle, half its width,
    how high it is at some y, where the windscreen starts), or None. It's cut out of the car as it was made: a dent bends its edges, too."""
    back = []

    def put(me, co):
        me.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
        me.update()
    for o in objs:
        new = _attr(o.data, "lmu_new") if o.type == "MESH" else None
        if new is None or not len(new) or np.abs(new - _co(o.data)).max() < 1e-4:
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        _attr(o.data, "lmu_was", _co(o.data))
        put(o.data, new)
        back.append(o)
    got = _bonnet(root, objs, y0, high)
    for o in back + ([q for _o, q in got[0]] if got else []):
        was = _attr(o.data, "lmu_was")
        if was is not None:
            _attr(o.data, "lmu_new", _co(o.data))
            put(o.data, was)
            o.data.attributes.remove(o.data.attributes["lmu_was"])
    return got


def _bonnet(root, objs, y0, high):
    glass = []
    for o, p, _m in crash.skin(root, objs):
        if any(x and re.search(r"windshield|windscreen|glass|window", x.name, re.I) for x in o.data.materials):
            q = p[(np.abs(p[:, 0]) < .30) & (p[:, 1] > y0 + .30) & (p[:, 1] < y0 + 2.2) & (p[:, 2] > high)]
            if len(q) > 8:
                glass.append(float(np.percentile(q[:, 1], 1)))
    if not glass:
        return None
    y1 = min(min(glass) - .03, y0 + 1.7)
    if y1 - y0 < .45:
        return None
    wide, out = .41, []
    for o, p, m in crash.skin(root, objs):
        me = o.data
        names = [x.name if x else "" for x in me.materials] or [""]
        ok = np.array([bool(PAINT.search(x)) or bool(STUCK.search(x)) or bool(INSIDE.search(o.name)) for x in names])       # (and its lining)
        if not ok.any() or STAYS.search(o.name) or re.search("engine", o.name, re.I):
            continue
        near = (np.abs(p[:, 0]) < wide) & (p[:, 1] > y0) & (p[:, 1] < y1)
        if near.sum() < 4:
            continue
        if me.users > 1:
            me = o.data = me.copy()

        def look():
            p_ = crash._car_points(o, m)
            ls, lt, mi, lv = _polys(o.data)
            nn = np.empty(len(ls) * 3, np.float32)
            o.data.polygons.foreach_get("normal", nn)
            nn = nn.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])
            up = nn[:, 2] / np.maximum(np.linalg.norm(nn, axis=1), 1e-9) > .45
            lo = np.minimum.reduceat(p_[lv], ls, axis=0)
            hi = np.maximum.reduceat(p_[lv], ls, axis=0)
            c = np.add.reduceat(p_[lv], ls, axis=0) / lt[:, None]
            return ok[np.minimum(mi, len(names) - 1)], high - np.where(up, .10, .16), lo, hi, c
        for ax, lim in ((0, -wide), (0, wide), (1, y0), (1, y1)):
            on, foot, lo, hi, _c = look()
            x = np.flatnonzero(on & (hi[:, 2] > foot) & (lo[:, ax] < lim - 1e-4) & (hi[:, ax] > lim + 1e-4) & (hi[:, 1] > y0) & (lo[:, 1] < y1) & (hi[:, 0] > -wide) & (lo[:, 0] < wide))
            if len(x):
                _slice(o, m, x, lim, ax)
        inside = lambda c: (np.abs(c[:, 0]) < wide) & (c[:, 1] > y0) & (c[:, 1] < y1)
        for lim in (high - .10, high - .16):                     # and level at its foot: the walls of its air outlets go on below
            on, foot, lo, hi, c = look()
            x = np.flatnonzero(on & inside(c) & (np.abs(foot - lim) < 1e-6) & (lo[:, 2] < lim - 1e-4) & (hi[:, 2] > lim + 1e-4))
            if len(x):
                _slice(o, m, x, lim, 2)
        on, foot, _lo, _hi, c = look()
        take = on & (c[:, 2] > foot) & inside(c)
        if take.sum() < 2:
            continue
        piece = crash._part(o, np.flatnonzero(take), f"lmu_lid_{o.name}")
        crash._keep(o, np.flatnonzero(~take))
        out.append((o, piece))
    if sum(len(q.data.polygons) for _o, q in out) < 20:
        return None
    P = np.concatenate([solid(q, crash.in_car(q, root)) for _o, q in out])
    lo, hi = P.min(0), P.max(0)
    ys = np.arange(lo[1], hi[1] + .05, .05)
    zs = np.array([np.percentile(P[np.argsort(np.abs(P[:, 1] - y))[:60], 2], 55) for y in ys])
    return out, (lo + hi) / 2, wide, lambda y: float(np.interp(y, ys, zs)), float(hi[1])


def nose_man(st, T, C1, e, ye, yc, zc, zlow, y0, L_, inn):
    """The one who brings the new nose of a GT3 on his own: picks it up, carries it to the side of the car, comes round the corner
    when the old one is out of the way and pushes it on. It goes with him: in his arms in front of him, its open side away from him.
    Returns (p, rig, X, R: where its middle is and how it's turned, path)"""
    t, g = st.t, st.g
    T0, (b0, b1), (o0, o1), pt1 = st.T0, T["bring"], T["on"], T["pat"][1]
    reach = L_ / 2 + .25                                         # from him to its middle
    y = lambda v: ye + e * v
    if not inn:
        A, B, C = (g * 3.90, y(-.60)), (g * 2.95, y(-.30)), (g * 1.62, y(1.30))
    else:
        A, B, C = (g * 3.0, y(2.6)), (g * 2.75, y(1.75)), (g * 1.45, y(1.75))
    D, E = (0.0, yc + e * (reach + .52)), (0.0, yc + e * (reach + .04))
    pk = T0 - .35                                                # he has it in his hands when the car stops
    into, side = math.pi if e < 0 else 0.0, -g * math.pi / 2
    u = b1 - b0
    path = [(T0 - 40, *A), (pk + 1.35, *A), (pk + 2.35, *B), (max(b0, pk + 2.4), *B), (b0 + .50 * u, *C), (b1 + .02, *D), (o0 + .30 * (o1 - o0), *D), (o1 - .10, *E), (pt1 + .05, *E),
            (pt1 + .45, g * .30, y(1.20)), (pt1 + .95, g * 1.9, y(1.30)), (pt1 + 1.45, g * 3.4, y(.55 if not inn else 1.6))]
    if inn:
        path[-1] = (pt1 + 2.4, *st.park(g))
    face = [(T0 - 40, side), (b0 + .05 * u, side), (b0 + .52 * u, side + .55 * math.remainder(into - side, 2 * math.pi)), (b1 - .12, side + math.remainder(into - side, 2 * math.pi)), (pt1 + .1, side + math.remainder(into - side, 2 * math.pi))]
    p, rig = st.man(path, face, held=[(pk + 1.2, pt1 + .15)], until=path[-1][0])
    f, l = st.body_axes(p)
    low, up = .012 - zlow, .58 - zlow                            # how high its middle's zero is: on the ground, in his arms
    z = glide(t, [(pk + .10, [low]), (pk + 1.05, [up]), (b1 - .25, [up - .02]), (o0 + .42 * (o1 - o0), [C1[2, 3] + .045]), (o1 - .16, [C1[2, 3]])], .30)[:, 0]
    step = np.sin(np.cumsum(p.speed) * (t[1] - t[0]) * 4.6) * np.clip(p.speed / 1.6, 0, 1)
    held = pf.ease(t, pk + .6, pk + 1.1) * (1 - pf.ease(t, b1 - .1, o0 + .4))
    z = z - held * (.012 * np.abs(step) + .010 * np.sin(t * 2.1))
    mid = np.array([0, yc, 0])
    Xc = np.c_[p.xy, z + zc] + f * reach
    on = pf.ease(t, b1 - .40, b1 + .10)                          # from then on it has to fit the car
    y_ = pf.track(t, [(b1 + .02, e * .52), (o0 + .30 * (o1 - o0), e * .46), (o0 + .72 * (o1 - o0), e * .05), (o1, 0.0)])
    wig = pf.ease(t, o0 + .55 * (o1 - o0), o0 + .68 * (o1 - o0)) * (1 - pf.ease(t, o1 - .12, o1))      # it never goes on at the first try
    Xe = C1[:3, 3] + mid + np.stack([wig * np.sin(t * 15) * .010, y_, 0 * t], 1)
    Xe[:, 2] = z + zc + wig * np.sin(t * 11 + 1) * .012
    done = pf.ease(t, o1 - .06, o1)
    Xe[:, 2] = Xe[:, 2] * (1 - done) + (C1[2, 3] + zc) * done
    X = Xc * (1 - on[:, None]) + Xe * on[:, None]
    turn = np.angle(np.exp(1j * (p.yaw - into))) * (1 - on)
    tip = -e * (.16 * held + .05 * pf.ease(t, o0, o0 + .3) * (1 - pf.ease(t, o1 - .3, o1)))      # (its far side hangs down)
    roll = held * .030 * step
    cs = lambda a: (np.cos(a), np.sin(a), np.zeros(len(t)), np.ones(len(t)))
    c, s_, o, i = cs(tip)
    Rx = np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s_], -1), np.stack([o, s_, c], -1)], -2)
    c, s_, o, i = cs(roll)
    Ry = np.stack([np.stack([c, o, s_], -1), np.stack([o, i, o], -1), np.stack([-s_, o, c], -1)], -2)
    fix = on * pf.ease(t, o0, o0 + .5)
    R = pf.rz(turn) @ Rx @ Ry
    R = np.einsum("kij,kjl->kil", R, np.broadcast_to(np.eye(3), R.shape))
    sq = fix[:, None, None]
    R = pf.nrm((R * (1 - sq) + C1[:3, :3] * sq).transpose(0, 2, 1)).transpose(0, 2, 1)
    return types.SimpleNamespace(p=p, rig=rig, mid=X, X=X - np.einsum("kij,j->ki", R, np.array([0, yc, zc])), R=R, pk=pk, path=path, held=held)


def front_crew(c):
    """Who does it: two take the old one off and carry it away, for good; one on each side stays at the car: undoes the catches at the
    back of it, helps the new one on and does them up; and the one who brings the new one (nose_man)."""
    import pitcrew as pc
    st, T, t, g, e, ye, yc, zc, hw, lat, zl, cut, q, inn = c.st, c.T, c.t, c.g, c.e, c.ye, c.yc, c.zc, c.hw, c.lat, c.zl, c.cut, c.q, c.inn
    go, hold, latches, someone, along, zero, plug = c.go, c.hold, c.latches, c.someone, c.along, c.zero, c.plug
    T0, (o0, o1), (u0, u1), out1 = st.T0, T["open"], T["up"], T["out"][1]
    y = lambda v: ye + e * v
    Cz, C1 = c.C0[2, 3], c.C1
    # ---- the two with the old one
    d0, d1 = T["down"]
    for s in (g, -g):
        mine = s == g
        yaw_in = -s * math.pi / 2
        lat_ = lat
        if mine and c.lid is not None:                           # the one with the bonnet stands right behind him
            lat_ = yc + e * .06 if abs(c.lid[1][1] - lat) < .60 else lat
        latch, out_ = (s * (hw + .44), lat_), s * (hw + .23)
        o_ = o0 + (0 if mine else .16)
        wait = (g * 2.05, y(.35)) if mine else (g * .75, y(1.45))
        if inn:                                                  # (the car comes in between them)
            wait = st.park(s)
        path = [(T0 - 30, *wait), (o_ - (1.55 if inn else .75 if mine else 1.25), *wait)] + ([] if mine or inn else [(o_ - .55, -g * .95, y(.70))])
        path += [(o_ - .02, *latch), (o1 - .34, *latch), (u0 - .02, out_, yc)] + along(c.D0, s, u1, d1 + .02, -.07)
        if c.narrow and mine:                                    # (his back to the wall, clear of the new one)
            path[:2] = [(T0 - 30, g * min(2.05, st.wall - .42), y(-.35)), (o_ - .75, g * min(2.05, st.wall - .42), y(-.35))]
        way = np.array(c.spot[:2]) - np.array(c.off[:2])
        lead_ = s * np.sign(way[0]) > 0                          # he goes first, half backwards
        turned = yaw_in + s * e * .20 + (.30 * s * e if not lead_ else -.15 * s * e)
        face = [(T0 - 30, -g * math.pi / 2), (o_ - .3, yaw_in), (u1, yaw_in), (out1, turned), (d0, turned), (d1, yaw_in)]
        if c.narrow:
            face = face[:3] + c.turning(c.PS0, yaw_in, out1, d1)
        L_a = latches(s, 0)
        L_a = (tuple(k + [0, lat_ - lat, 0] for k in L_a[0]), *L_a[1:])
        segs = [(o_, o1 - .26, *L_a), (o1 - .02, d1 - .04, *hold(s, c.X0, c.R0))]
        one_ = []
        if mine and plug is not None:                            # he pulls the lamps' plug, last
            one_.append((-e, T["dark"][0] - .22, o1 - .02, plug - [0, 0, .01], [-g, 0, -.3], [-g, 0, -.1], .8))
        eyes = [(o_ - .6, [0, lat, zl]), (o1, [0, lat, zl]), (out1, c.off + [0, yc, .6]), (c.am, c.bend * [1, 1, 0] + [0, yc, .7]), (d1, c.spot + [0, yc, .3])]
        wide = np.maximum.reduce([.5 * go(o_, o1), .8 * go(u0, u0 + .3, .25), .9 * go(d0 + .1, d1, .3)])
        heavy = pf.ease(t, u0 + .25, u1) * (1 - pf.ease(t, d0, d0 + .4))
        far = np.sign(c.spot[0]) or 1.0
        end_ = path[-1][1:]
        gone = d1 + (.20 if lead_ else .10)
        if c.narrow:                                             # back to the wall
            w_ = st.wall - .45
            for x_, y_ in ([(g * .55, end_[1] - e * .25), (g * .70, y(.75)), (g * 1.62, y(.05)), (g * w_, y(-.52))] if mine else [(g * .30, end_[1] - e * .1), (g * .30, y(1.5)), (g * 1.55, y(.35)), (g * w_, y(.12))]):
                gone += math.hypot(x_ - path[-1][1], y_ - path[-1][2]) / 2.6
                path.append((gone, x_, y_))
        elif not lead_ and not inn:                              # round it, on the car's side
            path += [(gone + .55, end_[0] + g * .10, end_[1] - e * .85)]
            gone += .55
        elif inn:
            path += [(gone + .75, end_[0], end_[1] - e * 1.1), (gone + 2.2, *wait)]
            gone += 2.2
        someone(s, path + [(gone + 90, *path[-1][1:])], face, segs, [(u0 - .3, d1)], gone + .02, wide, zero, eyes, one_, go(T0 - 2.0, o_ - .6, .4), heavy)
    if c.bearer is None:
        return
    # ---- the new one's man
    b, (n0, n1), (s0, s1), (pt0, pt1) = c.bearer, T["on"], T["shut"], T["pat"]
    rot = lambda v: np.einsum("kij,j->ki", b.R, np.array(v, float))
    on_it = lambda v: b.X + rot(v)
    P_ = c.side
    fy = c.y0 if e < 0 else c.y1
    h_ = [on_it([x, fy - e * .03, c.zlow + .235]) for x in (-.45, .45)]       # (in the openings beside the grille)
    crown = P_[(np.abs(np.abs(P_[:, 0]) - .42) < .16) & (np.abs(P_[:, 1] - (fy - e * .34)) < .12)]
    top = float(np.percentile(crown[:, 2], 96)) if len(crown) > 4 else zc + .2
    tap = np.abs(np.sin((t - pt0) * 2 * math.pi * 1.35)) * .13
    pats = tuple(C1[:3, 3] + np.stack([zero + x, zero + fy - e * .34, top + .004 + tap], 1) for x in (-.42, .42))
    flip = -1.0 if e < 0 else 1.0                                # (facing the car from the front his left is its right)
    order = lambda q_: q_ if flip < 0 else q_[::-1]
    segs = [(b.pk + .02, n1 - .02, order(h_), rot([0, .25 * e, 1.0]), rot([0, -e, .15]), .5), (pt0 + .02, pt1, order(pats), [0, 0, -1.0], [0, -e, 0], .06)]
    eyes = [(b.pk - .5, [b.path[0][1] - g * .9, b.path[0][2], .3]), (T["bring"][0], [0, yc, .8]), (T["bring"][1], [0, cut, .6]), (n1, [0, cut, .6]), (pt1, [0, yc, .7])]
    knee = go(n0 + .55 * (n1 - n0), n1, .1)
    wide = np.maximum.reduce([.9 * go(b.pk, b.pk + .55, .3), .55 * b.held, .6 * go(pt0, pt1)])
    someone(-1.0, None, None, segs, None, None, wide, knee, eyes, (), go(T0 - 3, b.pk - .5, .4), b.held, (b.p, b.rig), .16)
    # ---- one at each side of the car
    lid, half = c.lid, st.half
    for s in (g, -g):
        mine = s == g
        yaw_in = -s * math.pi / 2
        latch, rear, end_ = (s * (hw + .45), lat), (s * (hw + .46), cut - e * .52), (s * (hw + .29), yc - e * .02)
        back = (s * (hw + .74), cut - e * .40)
        o_ = o0 + (.05 if mine else -.10)
        zr = zl + .02
        behind = lambda k: (tuple(np.tile([s * (hw - .02), cut - e * (.50 + d), zr + Cz], (len(t), 1)) + _busy(t, st.seed + 5 * int(s) + 3 * i + 17 * k, (.02, .10, .07)) for i, d in enumerate((-.13, .13))), [-s, 0, -.25], [-s * .3, .1 * e, -1.0], .5)
        late = mine and plug is not None
        with_lid = mine and lid is not None                      # (the bonnet's man was there until now: he comes when it's off)
        new = hold(s, b.X, b.R)
        first_ = T["plug"][1] + .05 if late else s0 + .22
        segs = [(n0 + .10, n1 + .02, *new), (first_, s1 - .06, *latches(s, 1))]
        one_ = [(-e, T["plug"][0] + .16, T["plug"][1] + .06, plug - [0, 0, .01], [-g, 0, -.3], [-g, 0, -.1], .8)] if late else []
        face = [(T0 - 30, -g * math.pi / 2), (o_ - .3, yaw_in), (s1, yaw_in)]
        wide = np.maximum.reduce([.5 * go(o_, u0), .6 * go(n0, n1), .5 * go(s0, s1)])
        eyes = [(o_ - .5, [0, cut - e * .4, zl]), (u1, [0, cut, zl]), (T["bring"][0], c.off + [0, yc, .6]), (n0, [0, yc, .6]), (s1, [0, lat, zl])]
        yb = lambda x: float(b.mid[int(np.clip(np.searchsorted(t, x), 0, len(t) - 1)), 1] - e * .02)
        meet = [(n0 - .22, end_[0], yb(n0))] + [(x, end_[0], yb(x)) for x in np.arange(n0 + .02, n1, .12)] + [(n1 + .02, *end_), (T["plug"][0] + .10 if late else s0 + .15, *latch), (s1, *latch)]
        if True:
            wait = (g * 2.6, y(-.4)) if mine else (-g * .15, y(1.75))
            if inn:
                wait = st.park(s)
            path = [(T0 - 30, *wait), (o_ - (1.6 if inn else .9 if mine else 1.55), *wait)] + ([] if mine else [(o_ - .70, -g * (1.30 if not inn else 1.75), y(.85))])
            if with_lid:
                path = path[:1] + [(u0 + .10, *wait), (u1 + .75, *back), (n0 - .75, *back)] + meet
            else:
                path += [(o_, *rear), (u0 + .05, *rear), (u0 + .55, *back), (n0 - .75, *back)] + meet
                segs = [(o_ + .04, u0 - .05, *behind(0))] + segs
            if mine:
                path += [(s1 + .5, g * 2.6, y(-.2))]
            else:                                                # round the front, when the others are gone
                path += [(s1 + .50, -g * 1.45, y(.75)), (s1 + .98, -g * .25, y(1.25)), (s1 + 1.68, g * 1.9, y(1.15))]
            if inn:
                path = [k for k in path if k[0] <= s1 + .01] + [(s1 + .6, s * 1.75, y(.75)), (s1 + 1.7, *wait)]
            someone(s, path + [(path[-1][0] + 90, *path[-1][1:])], face, segs, [(n0 - .3, n1 + .05)], path[-1][0] + .02, wide, zero, eyes, one_, np.maximum(go(T0 - 2.5, o_ - .9, .4), 1.25 * go(u1, n0 - .2, .4)))
    if lid is not None:
        lid_man(c, lid)


def lid_man(c, lid):
    """The bonnet has a man of its own: he lifts it by its near edge, steps back with it until it's clear of the wing, lets the far edge
    down and stands it on the ground in front of him, his hands on top. When the new nose is on it goes back the same way."""
    import pitcrew as pc
    st, T, t, g, e, q, inn, go = c.st, c.T, c.t, c.g, c.e, c.q, c.inn, c.go
    got, m_, wd = lid[:3]
    half, Cz, zero = st.half, c.C0[2, 3], c.zero
    l0, l1 = T["lid"]
    T0, s1 = st.T0, T["shut"][1]
    y = lambda v: c.ye + e * v
    H = np.concatenate([solid(q_, crash.in_car(q_, st.root)) for _o, q_ in got]) - m_
    room = abs(inn["side"][0 if g > 0 else 1]) if inn and "side" in inn else 9.0
    far_ = min(half + 1.52, room - .42)
    by, back = (g * (half + .17), m_[1] - e * .12), (g * far_, m_[1] - e * .62)
    if inn:                                                      # (by the door, where no chair is)
        back = (g * min(far_, 2.12), float(np.clip(inn["door"] + 1.05, m_[1] - .7, m_[1] + 1.0)))
    w_ = (g * 2.35, m_[1] - e * .25) if not inn else st.park(g)
    u1 = l1 - .62                                                # he takes it up again
    path = [(T0 - 30, *w_), (l0 - (1.0 if not inn else 1.6), *w_), (l0 - .12, *by), (l0 + .30, *by), (l0 + 1.12, *back), (u1 + .10, *back), (l1 - .02, *by), (l1 + .92, *by), (l1 + 1.40, g * 2.6, m_[1])]
    if inn:
        path = path[:-1] + [(l1 + 1.4, g * 1.8, y(.6)), (l1 + 2.6, *w_)]
    yw = -g * math.pi / 2
    p, rig = made = st.man(path, [(T0 - 30, yw), (l1 + 3, yw)], held=[(l0 - .1, l1 + .9)], until=l1 + 1.35)
    A = m_ + [0, 0, Cz]
    # how far it's tipped (its far edge goes down), and where its near edge is: the hands hold it there
    lean = 1.36
    th = pf.track(t, [(l0, 0.0), (l0 + .34, .09), (l0 + .95, .20), (l0 + 1.62, lean), (u1, lean), (u1 + .62, .20), (l1 + .10, .08), (l1 + .40, 0.0)])
    top = 2 * wd * math.sin(lean) + .03
    hx = pf.track(t, [(l0, 0.0), (l0 + .30, .02), (l0 + 1.12, 1.0), (u1 + .08, 1.0), (l1 + .04, .02), (l1 + .40, 0.0)])
    hz = pf.track(t, [(l0, A[2]), (l0 + .30, A[2] + .22), (l0 + .95, max(A[2] + .24, 1.10)), (l0 + 1.66, top), (u1 + .04, top), (u1 + .55, max(A[2] + .24, 1.10)), (l1 + .02, A[2] + .20), (l1 + .40, A[2])])
    x0, x1 = g * wd + A[0], None
    ex = x0 * (1 - hx) + (p.xy[:, 0] - g * .33) * hx
    ey = A[1] * (1 - hx) + (p.xy[:, 1] - e * .02) * hx
    stands = go(l0 + 1.7, u1 - .1, .3)
    th = th + stands * .012 * np.sin(t * 1.3 + 1) + .5 * parts.rock(t, l0 + 1.64, .06, 3.4, 7.0, .2)
    a_ = -g * th                                                 # (its near edge up)
    cc, ss, oo = np.cos(a_), np.sin(a_), zero
    Rm = np.stack([np.stack([cc, oo, ss], -1), np.stack([oo, oo + 1, oo], -1), np.stack([-ss, oo, cc], -1)], -2)
    edge = np.array([g * wd, 0, 0])
    X = np.stack([ex, ey, hz], 1) - np.einsum("kij,j->ki", Rm, edge)
    on_car = 1 - np.maximum(0, pf.ease(t, l0, l0 + .12) * (1 - pf.ease(t, l1 + .30, l1 + .42)))
    K = parts.corners(H)
    X = A * on_car[:, None] + parts.grounded(X, Rm, K) * (1 - on_car[:, None])
    held = pf.ease(t, l0, l0 + .15) * (1 - pf.ease(t, l1 + .30, l1 + .42)) * (1 - .8 * stands)
    fx = None
    if not pc.DRY[0]:
        fx = parts.Flex(t, X, Rm, held, np.zeros(3), wd, float(np.ptp(H[:, 1])), float(H[:, 2].min()), float(np.ptp(H[:, 2])), 3.3, knocks=[(l0 + 1.64, .45), (l1 + .36, .4)], amount=1.15, seed=st.seed)
    E = bpy.data.objects.new(f"lmu_lid_{st.key}", None)
    E.empty_display_size = .1
    st.coll.objects.link(E)
    pc.key_thing(E, st.fr, X, Rm, st.J)
    F, off_, on_ = c.F, l0, l1 + .42
    for _o, q_ in got:
        c_ = q_.copy()
        st.coll.objects.link(c_)
        m = crash.in_car(q_, st.root).copy()
        m[:3, 3] -= m_
        c_.parent, c_.matrix_parent_inverse, c_.matrix_basis = E, Matrix.Identity(4), Matrix(m.tolist())
        pc.shown(c_, (F(off_), F(on_)), st.n)
        was, made_ = _co(q_.data), _attr(q_.data, "lmu_new")
        bent_ = made_ is not None and len(made_) == len(was) and np.linalg.norm(made_ - was, axis=1).max() > 2e-3
        if bent_:                                                # the bent nose held it out of shape: it springs back once it's loose,
            c_.data = c_.data.copy()                             # and lies flat when it's put back on
            c_.data.vertices.foreach_set("co", made_.astype(np.float32).ravel())
            c_.data.update()
            h = q_.copy()
            h.name, h.data = q_.name + "_mended", c_.data.copy()
            h.animation_data_clear()
            for o_ in q_.users_collection:
                o_.objects.link(h)
            pc.shown(h, (F(on_), 1e9), st.n)
            pc.shown(q_, (-1e9, F(off_)), st.n)
        else:
            pc.shown(q_, (F(off_), F(on_)), st.n, inside=False)
        crash.thick(c_, 4)
        if fx is not None:
            fx.put_on(c_, m, pc.ANIMATE[0], st.t0, st.fps, st.n)
            if bent_:
                if not c_.data.shape_keys:
                    c_.shape_key_add(name="Basis", from_mix=False)
                k_ = c_.shape_key_add(name="bent", from_mix=False)
                k_.data.foreach_set("co", was.astype(np.float32).ravel())
                k_.slider_min = -1.0
                x_ = np.clip(st.t0 + np.arange(st.n) / st.fps - l0, 0, 20)
                pc.ANIMATE[0](c_.data.shape_keys, 'key_blocks["bent"].value', [(np.exp(-x_ * 8) * np.cos(x_ * 15)).tolist()], np.arange(1, st.n + 1, dtype=np.float32))
    at = lambda v: X + np.einsum("kij,kj->ki", Rm, np.broadcast_to(np.array(v, float), X.shape) + (fx.at(v) if fx is not None else 0.0))
    two = tuple(at([g * (wd - .01), d, -.01]) for d in (-.30, .30))
    if (two[0][0, 1] > two[1][0, 1]):
        two = two[::-1]
    pa, po = (np.einsum("kij,j->ki", Rm, np.array(v)) for v in ([-g * .25, 0, 1.0], [-g, 0, .1]))
    tp = np.abs(np.sin((t - l1) * 2 * math.pi * 1.3)) * .10
    press = tuple(np.stack([zero + g * wd * .78, zero + m_[1] + d, zero + lid[3](m_[1] + d) + Cz + .01 + tp], 1) for d in (-.22, .22))
    segs = [(l0 - .10, l1 + .38, *(two, pa, po, .6)), (l1 + .52, l1 + .92, press, [0, 0, -1.0], [-g, 0, 0], .06)]
    eyes = [(l0 - .5, A), (l0 + 1.2, A), (l0 + 1.7, np.array([g * (far_ - .8), back[1], .3])), (T["bring"][0], c.off + [0, c.yc, .6]), (s1, [0, c.lat, c.zl]), (l1, A), (l1 + 1, A)]
    c.someone(g, None, None, segs, None, None, zero + .35 * stands, zero, eyes, (), go(T0 - 2.5, l0 - 1.0, .4), None, made, .20)


def beneath(st, kind, proto, cut, deep, R, X, lid=None):
    """what's under it, where the game has nothing (under.py). X: the car's points before anything was taken off"""
    import under
    seed = int(st.car.get("id") or 0) * 7 + sum(ord(c) for c in str(st.car.get("model"))[-24:])
    hub = {k: st.hubs[k] for k in "FR"}
    ground = np.mean([w[1][2] - w[2] for w in st.W.values()])
    inner = {}
    for k in "FR":                                               # the inside of the wheels
        inner[k] = float(np.mean([abs(w[1][0]) for w in st.W.values() if (w[1][1] < 0) == (k == "F")])) - .17
    if kind == "nose" and proto:
        T = []
        for o in st.objs:                                        # where the tub ends
            if o.type == "MESH" and re.search(r"shell|tub|mono|carbon|chassis", o.name, re.I) and STAYS.search(o.name):
                T.append(crash._car_points(o, crash.in_car(o, st.root)))
        yf = hub["F"][1]
        yb, half, z0, z1 = yf + .14 * R, .35, ground + .20, ground + .60
        if T:
            T = np.concatenate(T)
            T = T[np.abs(T[:, 0]) < .5]
            y = float(np.percentile(T[:, 1], .2)) if len(T) > 50 else 9
            if yf - 1.0 * R < y < yf + 1.3 * R:
                q = T[T[:, 1] < y + .16]
                yb, half = y, float(np.clip(np.percentile(np.abs(q[:, 0]), 98), .24, .42))
                z0, z1 = float(np.percentile(q[:, 2], 2)), float(np.percentile(q[:, 2], 98))
                if z1 - z0 < .25:
                    z0, z1 = ground + .20, ground + .60
        return under.front(seed, yb, half, z0, z1, yf, R, hub["F"][2], inner["F"])
    if kind == "nose":
        if lid is not None:
            roof, y1 = lid[3], lid[4]
        else:                                                    # the bonnet stays on: how high it is
            q = X[(np.abs(X[:, 0]) < .40) & (X[:, 1] < cut + .9)]
            ys = np.arange(q[:, 1].min(), cut + .8, .06)
            zs = np.array([np.percentile(q[np.abs(q[:, 1] - y) < .06][:, 2], 97) if (np.abs(q[:, 1] - y) < .06).any() else ground + .6 for y in ys])
            roof, y1 = (lambda y: float(np.interp(y, ys, zs)) - .03), cut + .45
        return under.front_gt(seed, st.ends[0], hub["F"][1], R, hub["F"][2], inner["F"], ground, roof, y1)
    if proto:
        q = X[(np.abs(X[:, 1] - cut) < .07) & (np.abs(X[:, 0]) < .56) & (X[:, 2] > ground + .03)]
        c = np.array([0, ground + .42])
        an = np.arctan2(q[:, 2] - c[1], q[:, 0])
        d = np.hypot(q[:, 0], q[:, 2] - c[1])
        S = []
        for i in range(28):                                      # the outline of the car where it's cut
            v = -math.pi + (i + .5) * 2 * math.pi / 28
            k = np.abs(np.angle(np.exp(1j * (an - v)))) < .13
            if k.any():
                e = min(float(np.percentile(d[k], 90)), .50 / max(1e-3, abs(math.cos(v))))
                S.append((c[0] + math.cos(v) * e, max(ground + .03, c[1] + math.sin(v) * e)))
        mid = X[(np.abs(X[:, 1] - cut) < .10) & (np.abs(X[:, 0]) < .10)]
        top = float(np.clip(np.percentile(mid[:, 2], 97) if len(mid) else ground + 1.0, ground + .80, ground + 1.08))
        return under.rear(seed, cut, top - .03, S, hub["R"][1], R, hub["R"][2], inner["R"], ground + .04)
    return None


def fresh(o, name):
    """a copy that never hit anything"""
    q = o.copy()
    q.name = name
    q.animation_data_clear()
    new = _attr(q.data, "lmu_new")
    if new is not None:
        q.data = q.data.copy()
        q.data.vertices.foreach_set("co", new.ravel())
        q.data.update()
    if q.data.attributes.get("lmu_scar"):
        q.data = q.data.copy() if q.data.users > 1 else q.data
        _worth(q.data, "lmu_scar", np.zeros(len(q.data.vertices)))
    for c in o.users_collection:
        c.objects.link(q)
    return q


def unplugged(o):
    """a piece that's off the car: its lamps are out"""
    for q in o.material_slots:
        m = q.material
        if m is None or m.node_tree is None or m.name.endswith("_out"):
            continue
        L = [n.inputs[k] for n in m.node_tree.nodes for k in ("Strength", "Emission Strength") if n.type in ("EMISSION", "BSDF_PRINCIPLED") and k in n.inputs]
        ad = m.node_tree.animation_data
        if not any(i.is_linked or i.default_value > 0 for i in L) or not L:
            continue
        x = bpy.data.materials.get(m.name + "_out")
        if x is None:
            x = m.copy()
            x.name = m.name + "_out"
            if ad:
                x.node_tree.animation_data_clear()
            for n in x.node_tree.nodes:
                for k in ("Strength", "Emission Strength"):
                    if n.type in ("EMISSION", "BSDF_PRINCIPLED") and k in n.inputs:
                        for l in list(n.inputs[k].links):
                            x.node_tree.links.remove(l)
                        n.inputs[k].default_value = 0.0
        q.link = "OBJECT"
        q.material = x


def lit(slot):
    """a lamp that has a plug"""
    m = slot.material
    if m is None or m.node_tree is None:
        return False
    return any(n.inputs[k].is_linked or n.inputs[k].default_value > 0 for n in m.node_tree.nodes for k in ("Strength", "Emission Strength")
               if n.type in ("EMISSION", "BSDF_PRINCIPLED") and k in n.inputs and not (n.type == "BSDF_PRINCIPLED" and not n.inputs["Emission Color"].is_linked and sum(n.inputs["Emission Color"].default_value[:3]) == 0))


def plug_mesh():
    """the plug of the lamps: the cable comes in at -x"""
    import pitcrew as pc
    k, o, s = pc._mat("lmu_gun_black", (.02, .02, .022), .45), pc._mat("lmu_plug_lock", (.75, .16, .01), .45), pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0)
    return pc._tubes("lmu_plug", [((-.045, 0, 0), (-.022, 0, 0), .0075, .011, k), ((-.022, 0, 0), (.016, 0, 0), .0165, .0165, k), ((-.004, 0, 0), (.006, 0, 0), .0195, .0195, o), ((.016, 0, 0), (.030, 0, 0), .0125, .0125, s)], 10)


def rack_mesh():
    """what the wings lie on at the back of the garage, over the tails: posts on feet, two arms for each"""
    import pitcrew as pc
    me = bpy.data.meshes.get("lmu_wing_rack")
    if me:
        return me
    s, k = pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), pc._mat("lmu_gun_black", (.02, .02, .022), .45)
    P = []
    for x in (-1.75, -.45, .45, 1.75):
        P += [((x, .30, .02), (x, .30, 1.75), .020, .020, s), ((x, .05, .025), (x, .55, .025), .022, .022, k), ((x, .30, 1.27), (x, -.24, 1.27), .016, .016, s), ((x, -.24, 1.262), (x, -.24, 1.34), .014, .014, k)]
    for z in (.45, 1.72):
        P += [((-1.75, .30, z), (1.75, .30, z), .016, .016, s)]
    return pc._tubes("lmu_wing_rack", P, 10)


def tool_mesh():
    """a cordless driver: along +x, hand at the origin"""
    import pitcrew as pc
    k, b, s = pc._mat("lmu_gun_black", (.02, .02, .022), .45), pc._mat("lmu_tool_blue", (.02, .10, .32), .4), pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0)
    return pc._tubes("lmu_driver", [((-.05, 0, .06), (.09, 0, .06), .030, .026, b), ((.09, 0, .06), (.13, 0, .06), .020, .014, k), ((.13, 0, .06), (.21, 0, .06), .006, .006, s),
                                    ((-.01, 0, .05), (-.03, 0, -.07), .019, .021, k), ((-.035, 0, -.07), (-.035, 0, -.115), .036, .036, b)], 12)


def _wander(t, seed, size, slow=1.0):
    """a hand that's busy with something"""
    r = np.random.default_rng(int(seed) % 2**32)
    return np.stack([sum(np.sin(t * slow * f + p) * a for f, p, a in zip(r.uniform(.5, 3.4, 4), r.uniform(0, 6.3, 4), (.45, .30, .20, .12))) for _ in range(3)], 1) * size


def _busy(t, seed, size, pace=1.0):
    """hands that work fast: quickly to a place, something done there, on to the next"""
    r = np.random.default_rng(int(seed) % 2**32)
    T, V, x, v = [], [], t[0] - r.uniform(0, 1), np.zeros(3)
    while x < t[-1] + 1:
        stay, go = r.uniform(.22, .80) / pace, r.uniform(.13, .22)
        T += [x, x + stay]
        V += [v, v + r.normal(0, .004, 3)]
        x += stay + go
        v = r.uniform(-1, 1, 3) * size
    return np.stack([np.interp(t, T, np.array(V)[:, k]) for k in range(3)], 1) + _wander(t, seed + 1, .006, 5.0)


# ------------------------------------------------------------------ the change
def kinds_for(want, proto):
    """what is changed: on a prototype the wing sits on the tail"""
    k = set(want)
    if "wing" in k and proto:
        k = (k - {"wing"}) | {"tail"}
    return [x for x in ("tail", "nose", "wing") if x in k and not (x == "wing" and "tail" in k and proto)]


def front_times(a, proto, lid, seed=0, wait=0.0):
    """When what happens to a nose, the first catch being undone at `a`: two undo it, lift it off and are gone with it for good, one
    at each side stays at the car, and one man brings the new one round and pushes it on (a prototype's: two)."""
    q = 1.0 + .05 * math.sin(seed * 2.3)
    T, x = {}, a
    for k, d in (("open", 1.20 if proto else 1.45), ("up", .46), ("out", .62)):
        T[k] = (x, x + d * q)
        x = T[k][1]
    T["lay"] = (x, x)
    x += (.35 if proto else .62) * q + wait
    for k, d in (("bring", 1.40 if proto else 1.85), ("on", .95 if proto else 1.05)):
        T[k] = (x, x + d * q)
        x = T[k][1]
    T["plug"] = (x + .08, x + .92 * q)
    T["shut"] = (x, x + 1.75 * q)
    T["pat"] = (x + 1.75 * q, x + 2.45 * q) if proto else (x + .10, x + .85 * q)
    T["end"] = T["shut"][1] + (3.3 if lid else .75) * q
    T["dark"] = (T["open"][1] - .32 * q, T["plug"][1] - .05)
    T["q"] = q
    return T


def glide(t, keys, soft=.40):
    """places on the way of something heavy: it gets going slowly, swings through the corners and takes a while to stop"""
    T, V = np.array([k[0] for k in keys], float), np.array([k[1] for k in keys], float)
    dt = float(np.median(np.diff(t)))
    k = np.hanning(max(3, int(soft / dt)) + 2)[1:-1]
    a = len(k) // 2
    return np.stack([np.convolve(np.pad(np.interp(t, T, V[:, j]), (a, len(k) - 1 - a), "edge"), k / k.sum(), "valid") for j in range(V.shape[1])], 1)


def round_front(st, start, to, go, there, side=1.62):
    """[(when, place)]: from the wall round the car's nose to its other side, off at `go`, there at `there` (s)"""
    g, y0 = st.g, st.ends[0]
    P = [start, (g * 1.75, y0 - .10), (g * .80, y0 - .85), (-g * .75, y0 - .85), (-g * (side + .25), y0 + .35), (-g * (side + .35), y0 + 1.7), to]
    d = np.r_[0, np.cumsum([math.dist(a, b) for a, b in zip(P[:-1], P[1:])])]
    go = max(go, there - d[-1] / 3.4)
    return [(st.T0 - 30, *start)] + [(go + v / d[-1] * (there - go), *p) for v, p in zip(d, P)]


def strips(st, mend, proto, a, b):
    """is there time to take the whole rear apart (strip.py)? a, b: from when until when there's time for the tail"""
    return bool(proto and "tail" in mend and b - max(a, st.T0 + 2.0) > 32 and os.environ.get("LMU_STRIP", "1") != "0")


def change(st, kind, proto, a, b, lead, both):
    """st: the pit stop (pitcrew.Stop). kind: nose, tail or wing. a, b: from when until when there's time for it (s)."""
    import pitcrew as pc
    t, g, root = st.t, st.g, st.root
    front = kind == "nose"
    e = -1.0 if front else 1.0
    ye = st.ends[0 if front else 1]
    fr = lambda x: int(np.clip((x - st.t0) * st.fps, 0, st.n - 1))
    F = lambda x: 1 + (x - st.t0) * st.fps
    near = lambda x: int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))
    # ---- when what happens (as a WEC crew does it: the old one is off and on the ground in two seconds, two others stand there with the new one)
    a = a + lead
    inn = getattr(st, "inside", None)                            # it stands in the garage (push.py)
    first = 1.0 if kind == "nose" and not proto and b - a > 13.5 else 0.0        # the bonnet comes off too
    a = max(a, st.T0 + (.95 if front else 2.0))                  # (nobody runs in front of it before it stands)
    base = dict(open=1.7, up=.45, out=.75, lay=.80, bring=1.45, on=.95, plug=.95, shut=2.2, pat=1.0)
    if kind == "wing" and st.wing_gone:
        for k in ("open", "up", "out", "lay"):
            base[k] = 0.0
    if inn and not front:                                        # (stood up against the wall)
        base["lay"], base["bring"] = 1.7, 2.0
    narrow = bool(getattr(st, "wall", None)) and not inn and kind != "wing" and st.wall < 5.2       # between the car and a pit wall
    if narrow and not front:                                     # (carried straight to where it stays)
        base["lay"], base["bring"] = 3.3, 1.8
    takes = base["open"] > 0
    total = sum(base[k] for k in ("open", "up", "out", "bring", "on", "shut", "pat")) + (.25 if takes else 1.9)
    room = b - a - .4
    q = float(np.clip(room / total, .72, 1.02))                  # they hurry, always; what's left of the time goes into more work
    extra = max(0.0, room - total * q)
    work = extra - 1.0 if extra > 4.0 and takes else 0.0
    pods = 5.4 if kind == "tail" and work > 17 and getattr(st, "split", False) else 0.0      # the panel at the very back, with the wing on it, comes off first
    pan_ = 4.9 if pods else 0.0                                  # (and it goes on last)
    work -= pods + pan_
    if not work:
        for k, share in (("open", .45), ("shut", .55)):
            base[k] += min(extra * share, 1.8) / q if base[k] else 0.0
    T, x = {}, a + .4
    for k in ("open", "up", "out"):
        T[k] = (x, x + base[k] * q)
        x = T[k][1]
        if pods and k == "open":
            T["pods"] = (x, x + pods)
            x += pods
    T["lay"] = (x, x + base["lay"] * q)
    if work:
        T["work"] = (T["lay"][1] + (.9 if not narrow else 2.5), T["lay"][1] + .9 + work)
        x = T["work"][1] - 1.0
    x += .25 * q if takes else 1.9 * q
    for k in ("bring", "on"):
        T[k] = (x, x + base[k] * q)
        x = T[k][1]
    if pods:
        T["pan"] = (x, x + pan_)
        x += pan_
    T["plug"] = (x + .08, x + .08 + base["plug"] * q)
    for k in ("shut", "pat"):
        T[k] = (x, x + base[k] * q)
        x = T[k][1]
    if getattr(st, "turn", None) and not front and not inn:      # (hands off then: it's turned right after that)
        T["pat"] = (T["shut"][1], T["shut"][1] + .02)
        b -= max(0.0, x - T["pat"][1])
        x = T["pat"][1]
    end = x
    if work and end > b:                                         # (hands off when it's time: what's too long comes off the work under it)
        d_ = end - b
        T["work"], end = (T["work"][0], T["work"][1] - d_), b
        for k in ("bring", "on", "pan", "plug", "shut", "pat"):
            if k in T:
                T[k] = (T[k][0] - d_, T[k][1] - d_)
        work -= d_
    T["pick"] = (T["bring"][0] - 1.5, T["bring"][0] - .75) if work or not takes or inn else (T["open"][0] - .6, T["open"][0] + .2)
    T["dark"] = (T["open"][1] - .32 * q if takes else -1e9, T["plug"][1] - .05)      # the lamps: from when the plug's pulled until it's in again
    if front:                                                    # that's a matter of seconds, whatever time there is
        T = front_times(a, proto, bool(first), st.seed, float(os.environ.get('NW', .8)) if narrow else 0.0)      # (the old one has to be past the new one first)
        q, end, work, takes = T["q"], T["end"], 0.0, True
        T["pick"] = (T["bring"][0] - 1.5, T["bring"][0] - .75)
    if getattr(st, "when", None) is not None:
        st.when[kind] = T
    # ---- the pieces
    R = np.mean([w[2] for w in st.W.values()])
    wing = [o for o in st.objs if o.type == "MESH" and _is_wing(o, root)]
    with_wing = kind == "wing" or kind == "tail" and (proto or "wing" not in st.mend)       # (it stands on the tail)
    if kind == "wing":
        got = []
    else:
        yf, yr = st.hubs["F"][1], st.hubs["R"][1]
        if front:
            cut = yf + 1.25 * R if proto else yf - .86 * R       # (a GT3's wings stay on, the headlights go with the nose)
            deep, level, block = cut - (.03 * R if proto else .10 * R), None, None
        elif proto:                                              # all of it, from behind the doors
            cut = yr - .35 * (yr - yf)
            deep, level, block = cut, st.hubs["R"][2] - .28 * R, yr - 1.22 * R
        else:
            cut, deep, level, block = yr - .10 * R, None, None, None
        if kind not in st.cuts:                                  # (it's cut once: this runs twice, see space.py)
            X = np.concatenate([p for _o, p, _m in crash.skin(root, st.objs)])
            lid = bonnet(root, st.objs, ye + .30, st.hubs["F"][2] + .22) if front and not proto and first else None
            seam = seams(root, [o for o in st.objs if o not in wing], st.hubs, R, front) if proto and os.environ.get("LMU_SEAMS", "1") != "0" else None
            got = shell(root, st.objs, cut, front, wing, fr(T["open"][0]), deep, level, block, seam)
            st.cuts[kind] = dict(got=got, lid=lid, X=X, seam=seam, keep=[p_ for _o, p_ in got] + ([p_ for _o, p_ in lid[0]] if lid else []))
            if pods:
                st.cuts[kind]["ys"] = yr + .16
                st.cuts[kind]["part"] = apart([p_ for _o, p_ in got], root, yr + .16)
                if getattr(st, "bare", False):
                    st.cuts["floor"] = dict(got=shell(root, st.objs, yr + .30 * R, False, wing + [p_ for _o, p_ in got], fr(T["lay"][0]), yr + .30 * R))
                    st.cuts["floor"]["keep"] = [p_ for _o, p_ in st.cuts["floor"]["got"]]
                st.cuts[kind]["keep"] = st.cuts[kind]["keep"] + [p_ for q_ in st.cuts[kind]["part"] for p_ in q_]
        X, lid, got, seam = (st.cuts[kind][k] for k in ("X", "lid", "got", "seam"))
        if seam is not None:
            cut = seam.side
        if lid is not None:
            T["lid"] = (T["open"][0] + .20, T["shut"][1] + 2.05 * q)
        if sum(len(pc_.data.polygons) for _o, pc_ in got) < 60:
            print(f"repair: car {st.key} has no {kind} that comes off", flush=True)
            return
        kit = beneath(st, kind, proto, cut if seam is None or front else seam.mid + .03, deep, R, X, lid) if not pc.DRY[0] else None
        if kit is not None:
            k_ = kit.make(f"lmu_under_{st.key}_{kind}", st.coll, np.eye(4))
            k_.parent = root
            k_.matrix_parent_inverse, k_.matrix_basis = Matrix.Identity(4), Matrix.Identity(4)
            pc.shown(k_, (F(T["pods"][0] if pods else T["up"][0]), F(T["pan" if pods else "on"][1])) if lid is None else (F(T["lid"][0]), F(T["lid"][1] + .55)), st.n)
    here = [pc_ for _o, pc_ in got]
    P = [solid(o, crash.in_car(o, root)) for o in here + (wing if with_wing else [])]
    P = np.concatenate(P)
    side = np.concatenate([solid(o, crash.in_car(o, root)) for o in here]) if here else P
    hw = float(np.percentile(np.abs(side[:, 0]), 99.5))
    y0, y1 = np.percentile(side[:, 1], [1, 99])
    yc = float((y0 + y1) / 2)
    zlow = float(np.percentile(P[:, 2], .2))
    if kind == "wing":
        cut = yc

    def low(y):                                                  # where a hand gets hold of it: under the edge at the side
        d = np.abs(side[:, 1] - y) < .08
        k = side[d & (np.abs(side[:, 0]) > .84 * hw)]
        return float(np.clip(np.percentile(k[:, 2], 4) if len(k) > 3 else .45, zlow + .04, 1.0))
    ga, gb = yc - .23, yc + .23
    za, zb = low(ga), low(gb)
    za, zb = max(za, zb - .16), max(zb, za - .16)
    zc = (za + zb) / 2
    if pods:                                                     # the two pieces: how long they are, and where hands get hold of them
        Sb, Sa = (np.concatenate([solid(o, crash.in_car(o, root)) for o in q_]) for q_ in st.cuts[kind]["part"])

        oz = float(np.mean([w[2] - w[1][2] for w in st.W.values()]))            # (the car's own zero is that high over the ground)

        def edge(q_, y_, lo_):
            k_ = q_[(np.abs(q_[:, 1] - y_) < .09) & (np.abs(q_[:, 0]) > .84 * hw)]
            return float(np.clip(np.percentile(k_[:, 2], 6) if len(k_) > 3 else .55 - oz, lo_ - oz, .9 - oz))
        (b0_, b1_), (a0_, a1_) = np.percentile(Sb[:, 1], [2, 98]), np.percentile(Sa[:, 1], [2, 98])
        yb, yA = float((b0_ + b1_) / 2), float((a0_ + a1_) / 2)
        gripB = [(y_, edge(Sb, y_, .42)) for y_ in (yb - .22, yb + .22)]
        gripA = [(y_, edge(Sa, y_, .34)) for y_ in (yA - .20, yA + .20)]
    else:
        yb = yc

    def stands(x):
        """the car in the job's axes at that time"""
        Pq, Qq = st.PQ
        i = fr(x)
        if np.linalg.norm(Pq[i][:2] - st.J[:2, 3]) < 1.2 and 0 <= (x - st.t0) * st.fps < st.n:
            m = np.eye(4)
            m[:3, :3] = np.stack([crash.qrot(Qq[i], v) for v in np.eye(3)], 1)
            m[:3, 3] = Pq[i]
            return np.linalg.inv(st.J) @ m
        m = np.eye(4)
        m[2, 3] = np.mean([w[2] - w[1][2] for w in st.W.values()]) + st.lift
        return m
    C0, C1 = stands(T["up"][0]), stands(T["on"][1])
    st.stands_at = stands
    Cz = C0[2, 3]
    rest = .012 - (zlow + Cz)                                    # lying on the ground
    carry = float(np.clip((.80 if front else .87) - (zc + Cz), .16, .52))            # low, with straight arms
    L_ = float(y1 - y0)
    off = np.array([0, e * float(np.clip(L_ + .15, 1.0, 1.8)), carry])      # just off the car
    down_ = off + [0, e * (L_ + .45), rest - carry]              # where the old one is laid
    lie = np.array([g * (2 * hw + 1.45), off[1] + e * .30, rest])          # where the new one is
    spot = np.array([g * 3.45, down_[1] + e * .40, rest])        # beside the car, against the garage: straight across, in front of the wheels that lie there
    door = np.array([g * 1.75, down_[1] + e * .30, carry])
    stood = 0.0
    if inn and front:                                            # out on the apron, clear of the way it has to come out again
        lie = np.array([g * 2.85, off[1] + e * (.5 * L_ + .35), rest])
        door, spot = np.array([-g * 1.7, down_[1] + e * .25, carry]), np.array([-g * 3.45, down_[1] - e * .9, rest])
    elif inn:                                                    # on their edges at the back wall, side by side
        stood = 1.42
        off = np.array([0, e * float(np.clip(L_ + .12, .9, 2.1)), carry])
        z_ = (yc - (cut if kind != "wing" else y0)) * math.sin(stood) + .03 - (zc + Cz)
        ys = inn["wall"] - .36 - yc
        down_, lie = np.array([inn["mid"] - g * 1.10, ys, z_]), np.array([inn["mid"] + g * 1.10, ys, z_])
        if kind == "wing":                                       # its place is on the rack over the tails
            down_, lie = down_ + [0, 0, 1.28], lie + [0, 0, 1.28]
            if not pc.DRY[0]:
                k_ = pc._obj("lmu_wing_rack", rack_mesh(), st.coll)
                pc.key_thing(k_, st.fr, np.tile([inn["mid"], ys + yc, 0.0], (len(t), 1)), np.tile(np.eye(3), (len(t), 1, 1)), st.J)
        door, spot = down_, down_
    leg = np.array([np.linalg.norm((door - down_)[:2]), np.linalg.norm((spot - door)[:2])])
    c0 = (T["work"][1] + .80 if work else max(T["lay"][1] + .3, T["bring"][1])) if takes else 0          # when the old one goes into the garage: at once
    T["clear"] = (c0, c0 + .75)
    am = c0 + .75 + leg[0] / 2.3
    T["away"] = (c0 + .75, am + leg[1] / 1.9)
    T["down"] = (T["away"][1], T["away"][1] + .9)
    if stood:                                                    # (it stays there)
        c0 = max(end + 1.0, T["lay"][1] + 1.0)
        T["clear"], T["away"], T["down"], am = (c0, c0 + .1), (c0 + .1, c0 + .3), (c0 + .3, c0 + .4), c0 + .2
    if front:                                                    # the old one: off, round the corner and down by the wall, in one go
        off = np.array([0, e * (L_ + .22), carry])
        far = -g if inn else g
        y_ = (ye + e * (.95 + .5 * L_) - yc)
        spot = np.array([far * 3.55, y_ + e * .30, rest]) if not inn else np.array([far * 4.9, y_ + e * 2.2, rest])        # (there clear of the car's way back and its wheels)
        bend = np.array([far * 1.25, y_ + e * .12, carry])
        o1 = T["out"][1]
        way_ = float(np.linalg.norm((bend - off)[:2]) + np.linalg.norm((spot - bend)[:2]))
        T["away"] = (o1, o1 + way_ / 2.25)
        T["down"] = (T["away"][1], T["away"][1] + .85)
        T["clear"], c0, door, am = (o1, o1), o1, bend, o1 + float(np.linalg.norm((bend - off)[:2])) / 2.25
        lie = np.array([g * (2 * hw + 1.45), off[1] + e * .10, rest]) if not inn else lie
    psi = 0.0                                                    # turned with its long side along the wall
    if narrow:
        psi = -e * g * math.pi / 2
        x_ = g * (st.wall - .08 - L_ / 2)
        if front:
            lie = np.array([x_, ye + e * 1.65 - yc, rest])
            spot, bend = np.array([x_, ye + e * (1.65 + 2 * hw + .45) - yc, rest]), np.array([-g * .50, ye + e * (1.65 + 2 * hw + .15) - yc, carry])
            o1 = T["out"][1]
            way_ = float(np.linalg.norm((bend - off)[:2]) + np.linalg.norm((spot - bend)[:2]))
            T["away"] = (o1, o1 + way_ / 2.35)
            T["down"] = (T["away"][1], T["away"][1] + .85)
            T["clear"], c0, door, am = (o1, o1), o1, bend, o1 + float(np.linalg.norm((bend - off)[:2])) / 2.35
        else:
            off = np.array([0, e * float(np.clip(L_ + .15, 1.0, 2.6)), carry])
            lie = np.array([x_, ye + e * (1.10 + hw) - yc, rest])
            down_ = np.array([x_, ye + e * (1.10 + 3 * hw + 1.25) - yc, rest])
            door, spot, stood = down_, down_, 1e-6                # (it stays there)
            c0 = max(end + 1.0, T["lay"][1] + 1.0)
            T["clear"], T["away"], T["down"], am = (c0, c0 + .1), (c0 + .1, c0 + .3), (c0 + .3, c0 + .4), c0 + .2
    if pods and narrow:
        down_ = down_ * [1, 1, 0] + [0, 0, .012 - (float(np.percentile(Sb[:, 2], .3)) + Cz)]
        door, spot = down_, down_
    if pods and inn:
        lieN, lieA = lie + [0, yc - yA, -.05], down_ + [0, yc - yA, -.05]       # (the panels right at the wall, the covers in front of them)
        down_, lie = down_ - [0, e * .80, 0], lie - [0, e * .80, 0]
        door, spot = down_, down_
    elif pods:
        lieN = lie * [1, 1, 0] + [0, 0, .012 - (float(np.percentile(Sa[:, 2], .3)) + Cz)]
        lie = lie * [1, 1, 0] + [-g * .16 if narrow else 0, 0 if narrow else -e * .16, .012 - (float(np.percentile(Sb[:, 2], .3)) + Cz)]
    high = lambda q_: np.asarray(q_, float) * [1, 1, 0] + [0, 0, carry] if not stood or narrow else np.asarray(q_, float) + [0, -e * .25, .04]
    old = [(T["up"][0], np.zeros(3)), (T["up"][1], np.array([0, e * .10, .27])), (T["out"][1], off), (T["lay"][0] + .55 * (T["lay"][1] - T["lay"][0]), off + (down_ - off) * ([1, .80, .35] if not stood else [.62, .15, .85])), (T["lay"][1], down_),
           (c0, down_), (T["clear"][1], high(down_)), (am, door), (T["away"][1], high(spot)), (T["down"][1], spot)]
    if narrow and not front:
        l0_, l1_ = T["lay"]
        old = old[:3] + [(l0_ + .42 * (l1_ - l0_), np.array([-g * .60, ye + e * (1.0 + 1.7 * hw) - yc, carry])), (l0_ + .76 * (l1_ - l0_), np.array([g * .05 + .30 * down_[0], down_[1] - e * .10, carry - .06])), (l1_ - .30, down_ + [0, 0, .16]), (l1_, down_), (l1_ + 200, down_)]
    p0, p1 = T["pick"]
    new = [(p0, lie), (p1, high(lie)), (T["bring"][0], high(lie)), (T["bring"][1], off), (T["on"][0] + (T["on"][1] - T["on"][0]) * .50, np.array([0, e * .10, .22])), (T["on"][1], np.zeros(3))]
    D0, D1 = pf.track(t, old), pf.track(t, new)
    # what reaches round behind the wheels has to go over them
    over = 0.0
    hang = [(w[1][0], w[1][1], w[1][2] - .05) for w in st.W.values() if (w[1][1] < 0) == front]
    if kind != "wing" and (proto or not front):
        over = parts.over_wheels(np.zeros((9, 3)), side, hang, R, e)[1]
        if over > .15:
            up_ = over + .03
            old = [(k_, v_ if k_ != T["up"][1] else np.array([0, e * .04, max(.27, up_)])) for k_, v_ in old]
            j_ = [i for i, k_ in enumerate(new) if k_[0] == T["bring"][1]][0]
            new = new[:j_ + 1] + [(T["on"][0] + (T["on"][1] - T["on"][0]) * .62, np.array([0, e * .05, max(.22, up_)])), new[-1]]
            D0, D1 = pf.track(t, old), pf.track(t, new)
    if front:                                                    # (it's heavy: it comes up slowly, and gets going slowly)
        u0, u1, o1 = *T["up"], T["out"][1]
        lay_ = T["down"]
        D0 = glide(t, [(u0 + .20, np.zeros(3)), (u1 + .05, np.array([0, e * .05, max(.17, over + .03)])), (o1, off), (am, bend), (T["away"][1] + .05, spot * [1, 1, 0] + [0, 0, carry - .04]), (lay_[1] - .16, spot)])
    if over > .15:
        D0, D1 = parts.over_wheels(D0, side, hang, R, e)[0], parts.over_wheels(D1, side, hang, R, e)[0]
    u0, u1 = T["on"]                                             # it never goes on at the first try: they shake it into place
    D1 = D1 + np.outer(pf.ease(t, u0 + (u1 - u0) * .5, u0 + (u1 - u0) * .65) * (1 - pf.ease(t, u1 - .12, u1)), [1, 0, 0]) * (np.sin(t * 15) * .010)[:, None] + \
        np.outer(pf.ease(t, u0 + (u1 - u0) * .5, u0 + (u1 - u0) * .65) * (1 - pf.ease(t, u1 - .12, u1)) * np.sin(t * 11 + 1) * .014, [0, 0, 1.0])

    # how far it's turned about the upright: along the wall where it lies
    PS0 = PS1 = np.zeros(len(t))
    if narrow:
        k0, k1 = (am - .12, T["away"][1] - .02) if front else (T["lay"][0] + .52 * (T["lay"][1] - T["lay"][0]), T["lay"][1] - .30)
        PS0 = psi * pf.ease(t, k0, k1)
        if not (front and not proto):                            # (a GT3's is brought by one man: nose_man)
            PS1 = psi * (1 - pf.ease(t, T["bring"][0] + .10, T["bring"][1] - .12))

    def pose(C, D, ks, ps):
        """its place and turn: a bit nose-up or -down while it comes off, a bit of swing while it's carried"""
        w = np.zeros(len(t))
        for u0, u1, u2, u3, k in ks:
            w += k * pf.ease(t, u0, u1) * (1 - pf.ease(t, u2, u3))
        moving = np.clip(np.linalg.norm(np.gradient(D, t, axis=0), axis=1) / 1.0, 0, 1) * (D[:, 2] > carry - .05)
        w = w + moving * .012 * np.sin(t * 7.1)
        roll = moving * .015 * np.sin(t * 5.3 + 1)
        c, s = np.cos(w), np.sin(w)
        o, i = np.zeros_like(c), np.ones_like(c)
        Rx = np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)
        c, s = np.cos(roll), np.sin(roll)
        Ry = np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)
        Rm = pf.rz(ps) @ Rx @ Ry
        mid = np.array([0, yc, zc])
        X = C[:3, 3] + D + mid - np.einsum("kij,j->ki", Rm, mid)
        return X, C[:3, :3] @ Rm
    X0, R0 = pose(C0, D0, [(T["up"][0], T["up"][1], T["out"][0], T["out"][1], e * .07)] + ([(T["lay"][0] + .1, T["lay"][1] - .1, 1e8, 1e8 + 1, stood)] if stood else []), PS0)
    X1, R1 = pose(C1, D1, [(T["bring"][1], T["on"][0] + .3 * q, T["on"][0] + .8 * q, T["on"][1], e * .07)] + ([(-1e8, -1e8 + 1, T["bring"][0] + .1, T["bring"][1] - .25, stood)] if stood else []), PS1)
    bearer = None
    if front and not proto:                                      # one man brings it: it goes with him until it's on the car
        bearer = nose_man(st, T, C1, e, ye, yc, zc, zlow, y0, L_, bool(inn))
        X1, R1 = bearer.X, bearer.R
    # ---- they have weight: down on one side first and the other after it, never into the ground, and they give
    mid_ = np.array([0, yc, zc])
    low_ = parts.corners(P)
    set_ = T["down"][1] - .12 if front else T["lay"][1] - .06
    if (not stood or narrow) and takes:
        k_ = 1.0 if (st.seed // 7) % 2 else -1.0
        X0, R0 = parts.turned(X0, R0, mid_, parts.rock(t, set_, .030 * k_, 3.1, 6.0), parts.rock(t, set_ + .03, -.036 * k_ * g, 2.7, 6.0))
    X0, X1 = parts.grounded(X0, R0, low_), parts.grounded(X1, R1, low_)
    if os.environ.get("LMU_CHECK") and pc.DRY[0]:
        k_ = np.flatnonzero((t > T["up"][0]) & (t < T["on"][1]))[::2]
        c0_, c1_ = (X_ + np.einsum("kij,j->ki", R_, mid_) for X_, R_ in ((X0, R0), (X1, R1)))
        a0_, a1_ = (np.arctan2(R_[:, 1, 0], R_[:, 0, 0]) for R_ in (R0, R1))
        gap_ = np.array([parts.gap(c0_[i], a0_[i], c1_[i], a1_[i], hw, (y1 - y0) / 2) for i in k_])
        w_ = int(gap_.argmin())
        print(f"CHECK {kind}: old and new come within {gap_[w_]:.2f} m, {t[k_[w_]] - st.T0:.1f} s after it stopped; under .25 m at", [round(float(t[i] - st.T0), 1) for i, g_ in zip(k_, gap_) if g_ < .25][:40], flush=True)
    if bearer is not None:
        bearer.X = X1
    f0 = f1 = None
    if not pc.DRY[0]:
        hz = dict(nose=3.5, tail=2.9, wing=5.5)[kind]
        in_h = lambda a_, b_: pf.ease(t, a_, a_ + .12) * (1 - pf.ease(t, b_ - .10, b_ + .04))
        h0 = np.maximum(in_h(T["up"][0], T["down"][1] if front else T["lay"][1]), 0 if stood or front else in_h(T["clear"][0], T["down"][1]))
        pk_ = bearer.pk + .2 if bearer is not None else T["pick"][0] + .1
        h1 = in_h(pk_, T["on"][1])
        o_, n_ = T["up"], T["on"]
        wide_ = .030 if over > .15 else .018
        zs = float(np.percentile(P[:, 2], 90)) - zlow
        f0 = parts.Flex(t, X0, R0, h0, mid_, hw, L_, zlow, zs, hz, [(o_[0] - .10, T["out"][0] + .30, wide_)], [(set_, .55)], 1.25, st.seed)
        f1 = parts.Flex(t, X1, R1, h1, mid_, hw, L_, zlow, zs, hz, [(n_[0] + .35 * (n_[1] - n_[0]), n_[1] - .06, wide_)], [(n_[1] - .05, .4)], 1.25, st.seed + 3)
    tag = f"{st.key}_{kind}"
    if pods:
        v0 = T["pods"][0]
        La, lowA = a1_ - a0_, float(np.percentile(Sa[:, 2], .3))
        if not inn:
            lieA = np.array([-g * 2.30, ye + e * 1.30 - yA, .012 - (lowA + Cz)])
        psA = g * math.pi / 2 if not inn else 0.0
        DA = pf.track(t, [(v0, np.zeros(3)), (v0 + .40, np.array([0, e * .05, .07])), (v0 + 1.10, np.array([0, e * (La + .20), .20])), (v0 + 1.65, np.array([-g * .55, e * (La + .55), .22])), (v0 + 2.75, lieA * [1, 1, 0] + [0, 0, .16]), (v0 + 3.20, lieA)])
        PSA = psA * pf.ease(t, v0 + 1.05, v0 + 2.70)
        mA = np.array([0, yA, .5])
        upright = lambda w_: np.stack([np.stack([1 + 0 * w_, 0 * w_, 0 * w_], -1), np.stack([0 * w_, np.cos(w_), -np.sin(w_)], -1), np.stack([0 * w_, np.sin(w_), np.cos(w_)], -1)], -2)
        RA = pf.rz(PSA)
        if inn:                                                  # (stood on its front edge)
            RA = RA @ upright(stood * pf.ease(t, v0 + 1.55, v0 + 2.85))
        XA = C0[:3, 3] + DA + mA - np.einsum("kij,j->ki", RA, mA)
        RA = C0[:3, :3] @ RA
        carry_ = pf.ease(t, v0 + .1, v0 + .5) * (1 - pf.ease(t, v0 + 2.8, v0 + 3.2))
        XA, RA = parts.turned(XA, RA, mA, -.05 * carry_ + parts.rock(t, v0 + 3.16, .025, 3.4, 7.0), .018 * carry_ * np.sin(t * 6.1) - parts.rock(t, v0 + 3.19, .03, 3.0, 6.5))
        XA = parts.grounded(XA, RA, parts.corners(np.concatenate([Sa] + [solid(o, crash.in_car(o, root)) for o in wing])))
        v1 = T["pan"][0]                                         # the new one: from the wall to behind the car, turned, in under the fin
        DN = pf.track(t, [(v1 + 2.10, lieN), (v1 + 2.45, lieN * [1, 1, 0] + [0, 0, .24]), (v1 + 3.75, np.array([0, e * (La + .28), .24])), (v1 + 4.30, np.array([0, e * .10, .10])), (v1 + pan_ - .12, np.zeros(3))])
        PSN = psi * (1 - pf.ease(t, v1 + 2.45, v1 + 3.60))
        RN = pf.rz(PSN)
        if inn:
            RN = RN @ upright(stood * (1 - pf.ease(t, v1 + 2.35, v1 + 3.55)))
        XN = C1[:3, 3] + DN + mA - np.einsum("kij,j->ki", RN, mA)
        RN = C1[:3, :3] @ RN
        carryN = pf.ease(t, v1 + 2.1, v1 + 2.5) * (1 - pf.ease(t, v1 + 4.35, v1 + pan_ - .15))
        XN, RN = parts.turned(XN, RN, mA, -.05 * carryN, .018 * carryN * np.sin(t * 6.3 + 1))
        XN = parts.grounded(XN, RN, parts.corners(np.concatenate([Sa] + [solid(o, crash.in_car(o, root)) for o in wing])))
        fN = None if pc.DRY[0] else parts.Flex(t, XN, RN, carryN, mA, hw, La, lowA, .45, 3.4, [], [(v1 + pan_ - .14, .45)], 1.2, st.seed + 9)
        fA = None if pc.DRY[0] else parts.Flex(t, XA, RA, carry_, mA, hw, La, lowA, .45, 3.4, [(v0, v0 + .5, .014)], [(v0 + 3.17, .5)], 1.2, st.seed + 5)

    def loose(pieces, X, Rm, name, a_, b_, new_, flex=None):
        E = bpy.data.objects.new(f"lmu_{name}_{tag}", None)
        E.empty_display_size = .1
        st.coll.objects.link(E)
        pc.key_thing(E, st.fr, X, Rm, st.J)
        for o in pieces:
            m = crash.in_car(o, root)
            c = fresh(o, f"lmu_{name}_{o.name}") if new_ else o.copy()
            if not new_:
                st.coll.objects.link(c)
                c.animation_data_clear()
            c.parent = E
            c.matrix_parent_inverse = Matrix.Identity(4)
            c.delta_location, c.delta_rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
            c.matrix_basis = Matrix(m.tolist())
            c.hide_render = c.hide_viewport = False
            if flex is not None:
                flex.put_on(c, np.asarray(m), pc.ANIMATE[0], st.t0, st.fps, st.n)
            crash.thick(c, 4)
            unplugged(c)
            pc.shown(c, (F(a_), F(b_)), st.n)
    wings = wing if with_wing else []
    gone = with_wing and st.wing_gone
    first_off = T["pods"][0] if pods else T["up"][0]
    if base["open"]:
        if pods:
            loose(st.cuts[kind]["part"][1] + ([] if gone else wings), XA, RA, "back", first_off, 1e9, False, fA)
        loose(here + ([] if gone else wings) if not pods else st.cuts[kind]["part"][0], X0, R0, "old", first_off, 1e9, False, f0)
    if pods:
        loose(st.cuts[kind]["part"][0], X1, R1, "new", -1e9, T["on"][1], True, f1)
        loose(st.cuts[kind]["part"][1] + wings, XN, RN, "newback", -1e9, T["pan"][1], True, fN)
    else:
        loose(here + wings, X1, R1, "new", -1e9, T["on"][1], True, f1)
    def dark(d_, a_, b_, o):
        """without its lamps while the plug's out"""
        if not d_.users_collection:
            d_.animation_data_clear()
            o.users_collection[0].objects.link(d_)
        d_.hide_render = d_.hide_viewport = False
        unplugged(d_)
        pc.shown(d_, (F(a_), F(b_)), st.n)
    for o in here:                                               # on the car: the old one until it's lifted off,
        off_ = first_off
        if any(map(lit, o.material_slots)) and takes:
            dark(o.copy(), T["dark"][0], off_, o)
            off_ = T["dark"][0]
        pc.shown(o, (-1e9, F(off_)), st.n)
    whole = T["pan" if pods else "on"][1]                        # then the new one
    for o, on_ in [(o, T["on"][1]) for o in (here if not pods else st.cuts[kind]["part"][0])] + ([(o, whole) for o in st.cuts[kind]["part"][1]] if pods else []):
        n_ = fresh(o, o.name + "_new")
        n_.hide_render = n_.hide_viewport = False
        if any(map(lit, o.material_slots)) and takes and T["dark"][1] > on_:
            dark(fresh(o, o.name + "_dark"), on_, T["dark"][1], o)
            on_ = T["dark"][1]
        pc.shown(n_, (F(on_), 1e9), st.n)
    for o in wings:
        if gone:
            o.hide_render = o.hide_viewport = False
            if o.animation_data and any(c.data_path == "hide_render" for c in crash._curves(o)):
                o.animation_data_clear()
            pc.shown(o, (F(whole), 1e9), st.n)
        else:
            pc.shown(o, (F(first_off), F(whole)), st.n, inside=False)

    # ---- what's to be heard of it
    side_ = [np.array([s * (hw + .02), cut + e * .10, .62]) for s in (g, -g)]
    for i, w in enumerate(side_):
        if base["open"]:
            st.heard("clips", T["open"][0] + .1 * i, T["open"][1] - .25, w)
        st.heard("clips", T["shut"][0] + .15 + .1 * i, T["shut"][1] - .1, w)
    st.heard("seat", T["on"][0] + .72 * (T["on"][1] - T["on"][0]), T["on"][1], [0, yc, .55])
    if base["open"]:
        st.heard("off", T["up"][0], T["up"][1], [0, yc, .55])
        st.heard("laid", *((T["down"][1] - .18, T["down"][1]) if front else (T["lay"][1] - .1, T["lay"][1])), (spot if front else down_) + [0, yc, .1])
    if pods:
        st.heard("off", T["pods"][0], T["pods"][0] + .4, [0, yA, .55])
        st.heard("seat", T["pan"][1] - .5, T["pan"][1] - .1, [0, yA, .55])
        st.heard("laid", T["pods"][0] + 3.1, T["pods"][0] + 3.2, lieA + [0, yA, .1])
    if front and lid is not None:
        st.heard("lid", T["lid"][0] - .05, T["lid"][0] + .2, [0, ye + .9, .9])
        st.heard("lid", T["lid"][1] + .36, T["lid"][1] + .95, [0, ye + .9, .9])
    if work:
        st.heard("driver", T["work"][0] + .3, T["work"][1] - .2, [g * .8, cut + e * .3, .5])
    if not pc.DRY[0] and kind != "wing":                         # what stays on the car and was bent there is straightened out meanwhile
        at_ = T["work"][0] + .7 * work if work else T["on"][1]
        edge = st.hubs["F"][1] + .30 if front else st.hubs["R"][1] - .40
        for o in list(st.objs):
            new = _attr(o.data, "lmu_new") if o.type == "MESH" and o not in here and o not in wings and not o.hide_render else None
            if new is None or not len(new):
                continue
            co, m = _now(o, int(F(at_))), crash.in_car(o, root)
            co = _co(o.data) if co is None else co
            y = co @ m[1, :3] + m[1, 3]
            w = np.clip(((edge - y) if front else (y - edge)) / .25, 0, 1)
            if np.abs((new - co) * w[:, None]).max() < 1.5e-3:
                continue
            steps = st.mended.setdefault(o, [])                  # (its nose and its tail may both be done, one after the other)
            for _at, _w, h in steps:
                bpy.data.objects.remove(h)
            steps[:] = sorted([(x_, w_, None) for x_, w_, _h in steps] + [(at_, w, None)], key=lambda q_: q_[0])
            pc.shown(o, (-1e9, F(steps[0][0])), st.n)
            done, s_ = np.zeros(len(w)), o.data.attributes.get("lmu_scar")
            if s_:
                v_ = np.empty(len(w), np.float32)
                s_.data.foreach_get("value", v_)
            for i_, (x_, w_, _h) in enumerate(steps):
                done = np.maximum(done, w_)
                h = o.copy()
                h.name, h.data = o.name + "_mended", o.data.copy()
                h.animation_data_clear()
                if h.data.shape_keys:                            # (they'd win over the places set here)
                    h.shape_key_clear()
                h.data.vertices.foreach_set("co", (co + (new - co) * done[:, None]).astype(np.float32).ravel())
                h.data.update()
                if s_:
                    _worth(h.data, "lmu_scar", v_ * (1 - done))
                for c_ in o.users_collection:
                    c_.objects.link(h)
                pc.shown(h, (F(x_), F(steps[i_ + 1][0]) if i_ + 1 < len(steps) else 1e9), st.n)
                steps[i_] = (x_, w_, h)
    for o in st.objs:                                            # no lamps without the piece they're in
        if base["open"] and here and (o.type == "LIGHT" or o.type == "MESH" and re.search(r"glo|flare|beam", o.name, re.I)):
            y = crash.in_car(o, root)[1, 3]
            if (y < cut + .25) if front else (y > cut - .25):
                pc.shown(o, (F(T["dark"][0]), F(T["dark"][1])), st.n, inside=False)

    # ---- the ones who do it
    lat = cut + e * (.16 if kind != "wing" else 0)
    zl = float(np.clip(low(lat) + .22, .45, .85)) if kind != "wing" else zc + .10
    zero = np.zeros(len(t))
    rot = lambda Rm, v: np.einsum("kij,j->ki", Rm, np.array(v, float))
    in_job = lambda v: C0[:3, :3] @ np.array(v, float) + C0[:3, 3]
    go = lambda a_, b_, f_=.35: pf.ease(t, a_ - f_, a_) * (1 - pf.ease(t, b_, b_ + f_))
    # the lamps' cable: out of the car beside the gap, its plug goes into the piece
    plug = None
    if here and takes:
        cp, zp = (cut, zl) if not pods else (st.cuts[kind]["ys"], .66 - oz)
        root_ = in_job([g * (hw - .20), cp - e * .12, zp - .05])
        sock = in_job([g * (hw - .07), cp + e * .07, zp + .03])
        limp = root_ + [g * .13, e * .10, -.20]
        u0, u1 = T["dark"][0], T["dark"][1]
        o0 = T["open"][1]
        swing = np.exp(-np.clip(t - o0 - .2, 0, 60) * 1.4)[:, None] * np.stack([zero, np.sin((t - o0) * 9.0) * .035, zero], 1) * (t > o0)[:, None]
        far = root_ + [g * .30, e * .12, .02]
        plug = pf.track(t, [(u0 - .10, sock), (u0 + .10, sock + [g * .10, 0, .02]), (o0 - .02, far), (o0 + .22, limp), (T["plug"][0] + .18, limp), (T["plug"][0] + .18 + .30 * q, far), (u1 - .22 * q, sock + [g * .07, 0, .01]), (u1, sock)]) + swing
        E = pc._obj(f"lmu_plug_{tag}", plug_mesh(), st.coll)
        d = pf.nrm(pf.track(t, [(u0 + .05, [-g, 0, -.05]), (o0, [-g * .8, e * .4, -.4]), (o0 + .25, [g * .25, e * .15, -1.0]), (T["plug"][0] + .2, [g * .25, e * .15, -1.0]), (T["plug"][0] + .2 + .35 * q, [-g, 0, -.05])]) + 1e-6)
        y_ = pf.nrm(np.cross(st.at([.05, .1, 1.0]), d))
        pc.key_thing(E, st.fr, plug, np.stack([d, y_, np.cross(d, y_)], -1), st.J)
        W0 = bpy.data.objects.new(f"lmu_wire_{tag}", None)
        st.coll.objects.link(W0)
        W0.empty_display_size = .02
        W0.location = st.J[:3, :3] @ root_ + st.J[:3, 3]
        n0 = set(st.coll.objects)
        st.hang(E, (-.045, 0, 0), W0, .07, .0055, f"lmu_wire_{tag}_c", (.012, .012, .013))
        for o in [E] + [o for o in st.coll.objects if o not in n0 and o.type == "MESH"]:
            pc.shown(o, (F(u0 - .15), F(u1 + .25)), st.n)

    # (places of both hands, where the palms look, where the fingers go, how far they close)
    # (facing the car from its left the left hand is the forward one)
    def hold(s, X, Rm):
        fx = f0 if X is X0 else f1 if X is X1 else None          # (the hands go with it when it gives)
        give = lambda v: np.einsum("kij,kj->ki", Rm, fx.at(v)) if fx is not None else 0.0
        at_ = ((ga, za), (gb, zb)) if not pods else gripB if X is X0 or X is X1 else gripA
        return (tuple(rot(Rm, [s * (hw - .03), y, z - .01]) + give([s * (hw - .03), y, z - .01]) + X for y, z in at_), rot(Rm, [-s * .25, 0, 1.0]), rot(Rm, [-s, 0, .10]), .55)

    def latches(s, i_):
        return (tuple(np.tile([s * (hw - .03), lat + d, zl + Cz], (len(t), 1)) + _busy(t, st.seed + int(s) + 3 * i + 11 * i_, (.02, .11, .08)) for i, d in enumerate((-.14, .14))), [-s, 0, -.25], [-s * .3, .1 * e, -1.0], .50)

    def bolts(s):
        """the panel's bolts from above, with the driver: both hands on it"""
        x_, y_ = s * (hw - .20), st.cuts[kind]["ys"] + .26
        k_ = st.skin[(np.abs(st.skin[:, 0] - x_) < .07) & (np.abs(st.skin[:, 1] - y_) < .07)]
        zd = (float(np.percentile(k_[:, 2], 90)) if len(k_) else .80) + C1[2, 3] - oz
        X_ = np.tile([x_, y_, zd + .17], (len(t), 1)) + _busy(t, st.seed + 61 + int(s), (.03, .14, .02), .8)
        return (X_, X_ + [s * .10, .05, -.02]), [0, 0, -1.0], [-s, 0, -.3], .75
    tees = {}

    def tee(s):
        """he undoes the panel's bolts from above, with a long T handle: where his hands are on it. It's dropped beside the car after that"""
        o0, o1 = T["open"]
        x_, y_ = s * (hw - .20), st.cuts[kind]["ys"] + .26
        k_ = st.skin[(np.abs(st.skin[:, 0] - x_) < .07) & (np.abs(st.skin[:, 1] - y_) < .07)]
        zd = float(np.percentile(k_[:, 2], 90)) if len(k_) else .80
        L_t = 1.24 - zd
        a_ = np.where(t < o0, 0.0, .62 * np.sin(2 * math.pi * 1.55 * (t - o0) + (s > 0) * 1.3)) * pf.ease(t, o0, o0 + .2) + s * .4
        down_t = pf.ease(t, o1 - .22 * q, o1 + .12)
        top = np.array([x_, y_, zd + L_t + C0[2, 3] - oz])
        X_t = top * (1 - down_t[:, None]) + np.array([s * (hw + .62), y_ - .75, .016]) * down_t[:, None]
        d_ = pf.nrm(np.stack([np.zeros(len(t)), -down_t, 1 - down_t], 1) + 1e-6)          # (up along the rod)
        c_, s_ = np.cos(a_), np.sin(a_)
        b_ = pf.nrm(np.stack([s_, c_ * (1 - down_t), c_ * down_t * .02], 1) + np.stack([down_t, 0 * t, 0 * t], 1) * 1.0)
        b_ = pf.nrm(b_ - d_ * (b_ * d_).sum(1, keepdims=True) + 1e-9)

        def made(p):
            """it comes along in his hand, hanging down"""
            f, _l = st.body_axes(p)
            k = pf.ease(t, o0 - .40, o0 - .02)[:, None]
            du = pf.nrm(np.tile([0, 0, 1.0], (len(t), 1)) + f * .22)
            d = pf.nrm(du * (1 - k) + d_ * k)
            b = pf.nrm(f * (1 - k) + b_ * k + 1e-6)
            b = pf.nrm(b - d * (b * d).sum(1, keepdims=True))
            m1, m2 = pc._mat("lmu_tee_steel", (.55, .55, .57), .3, 1.0), pc._mat("lmu_tee_red", (.45, .012, .015), .45)
            o = pc._obj("lmu_tee", pc._tubes("lmu_tee", [((0, 0, 0), (0, 0, -L_t), .0075, .0075, m1), ((-.165, 0, 0), (.165, 0, 0), .0125, .0125, m2), ((0, 0, -L_t), (0, 0, -L_t + .05), .012, .012, m1)], 12), st.coll)
            pc.key_thing(o, st.fr, (p.hand("R") + [0, 0, -.01]) * (1 - k) + X_t * k, np.stack([b, np.cross(d, b), d], -1), st.J)
        tees[s] = made
        w_ = np.maximum(down_t, 0)[:, None]
        X_h = top + 0 * X_t
        return tuple(X_h + b_ * k * .12 * (1 - w_) + [0, 0, .015] for k in (-1, 1)), [0, 0, -1.0], [-s, 0, -.2], .85

    def someone(s, path, face, segs, held, until, wide, knee, eyes, one_=(), ready=None, heavy=None, made=None, near=.26, role=None, then=()):
        """role: who takes the tail off or brings the new one does the wing after that (in the garage). then: what's left to do with him.
        segs: [(from, to, places of the hands, palm, fingers, grip)], one_: the same for one hand: [(which, from, to, place, ..)].
        heavy: when he carries what weighs a lot (0..1). made: him, if he's there already"""
        if role is not None and inn:
            if kind == "tail" and st.wing_next >= (1 if role == "new" else 2):
                st.chain[role, s] = (path, face, segs, held, wide, knee, eyes, one_, ready, then)
                return
            was = st.chain.pop((role, s), None)
            if was:                                              # first the tail, then this
                k = path[1][0]
                path, face = [q_ for q_ in was[0] if q_[0] < k] + path[1:], [q_ for q_ in was[1] if q_[0] < k] + [q_ for q_ in face if q_[0] >= k]
                eyes = [q_ for q_ in was[6] if q_[0] < eyes[0][0]] + list(eyes)
                segs, held, one_, then = list(was[2]) + list(segs), list(was[3]) + list(held), list(was[7]) + list(one_), list(was[9]) + list(then)
                wide, knee, ready = np.maximum(was[4], wide), np.maximum(was[5], knee), np.maximum(was[8], ready)
        p, rig = made or st.man(path, face, held=held, until=until)
        hands = []
        for i, h in enumerate("LR"):
            L = [(u0, u1, (ab if -s > 0 else ab[::-1])[i], pa, po, gr) for u0, u1, ab, pa, po, gr in segs]
            mine_ = [k[1:] for k in one_ if (k[0] > 0) == ((i == 0) == (-s > 0))]        # (> 0: the hand further back on the car)
            for k in mine_:                                      # that hand does something else meanwhile
                L = [q_ for l in L for q_ in ((l[0], min(l[1], k[0] - .20), *l[2:]), (max(l[0], k[1] + .20), l[1], *l[2:])) if q_[1] - q_[0] > .15] if any(l[0] < k[1] and l[1] > k[0] for l in L) else L
            hands.append(dict(s=h, **pc.follow(t, sorted(L + mine_, key=lambda k: k[0]), .24)))
        w = np.maximum(hands[0]["w"], hands[1]["w"])
        z = (hands[0]["X"][:, 2] * hands[0]["w"] + hands[1]["X"][:, 2] * hands[1]["w"]) / np.maximum(hands[0]["w"] + hands[1]["w"], 1e-3)
        z = np.where(w > .02, z, 1.0)
        k_ = np.hanning(13)[1:-1]
        soft = lambda v: np.convolve(np.pad(v, 5, "edge"), k_ / k_.sum(), "valid")
        deep_ = soft(np.interp(z, [.16, .34, .56, .72, .90, 1.0], [.56, .47, .30, .08, .02, 0.0]) * w)
        wide = np.broadcast_to(np.asarray(wide, float), len(t))
        kneels = soft(np.broadcast_to(np.asarray(knee, float), len(t)) > .5)
        deep_ = np.maximum(deep_, .43 * kneels * np.clip(w * 2, 0, 1))
        wide = wide * (1 - kneels)
        rd = zero if ready is None else ready * (1 - w)           # knees bent, on his toes: he can hardly wait
        # (with the feet far apart he bends from the hips rather than going down)
        hv = zero if heavy is None else heavy                    # (he leans back against the weight, on soft knees)
        p.work(deep_ * (1 - .30 * wide) + .075 * rd + .055 * hv, .10 + 1.0 * deep_ + .42 * wide * w + .22 * rd - .20 * hv, np.clip(w + rd, 0, 1), hands, knee=knee, wide=np.maximum(wide, .45 * rd), near=near)
        p.look(pf.track(t, eyes), .60 * np.maximum(w, .5 * go(eyes[0][0], eyes[-1][0] + 1.0)))
        for do in then:
            do(p)
        st.done(p, rig)
        return p

    def driver(p, use):
        """he has the driver, for the catches and what's under it"""
        o = pc._obj("lmu_driver", tool_mesh(), st.coll)
        f, _l = st.body_axes(p)
        d = pf.nrm(f + [0, 0, -.25])
        y_ = pf.nrm(np.cross(np.tile([0, 0, 1.0], (len(t), 1)), d))
        pc.key_thing(o, st.fr, p.hand("R") + d * .02 - [0, 0, .02], np.stack([d, y_, np.cross(d, y_)], -1), st.J)
        on = np.zeros(st.n + 2, bool)
        for u0, u1 in use:
            on[int(np.clip(F(u0), 0, st.n + 1)):int(np.clip(F(u1), 0, st.n + 1))] = True
        h = ~on[1:st.n + 1]
        i = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
        o.hide_render = o.hide_viewport = bool(h[0])
        if len(i) > 1:
            for c in ("hide_render", "hide_viewport"):
                pc.ANIMATE[0](o, c, [h[i].astype(float).tolist()], (i + 1).astype(np.float32), "CONSTANT")

    def along(D, s, a_, b_, more=0.0):
        """his place beside it while it's on its way"""
        ps, r_ = (PS0 if D is D0 else PS1 if D is D1 else PSA if D is DA else PSN), s * (hw + .21 + more)
        y_ = yb - yc if D is D0 or D is D1 else 0.0              # (they stand at the middle of what they carry)
        m_ = yc if D is D0 or D is D1 else yA
        return [(x, D[i][0] + r_ * math.cos(ps[i]) - y_ * math.sin(ps[i]), m_ + D[i][1] + r_ * math.sin(ps[i]) + y_ * math.cos(ps[i])) for x, i in [(x, near(x)) for x in [*np.arange(a_, b_, .15), b_]]]

    def turning(ps, yaw_, a_, b_):
        """and which way he looks: it turns with him"""
        return [(float(x), yaw_ + float(ps[near(x)])) for x in np.arange(a_, b_ + .01, .15)]

    if front:
        front_crew(types.SimpleNamespace(**locals()))
        takes = False                                            # (the old one's gone)
    rest_ = lambda role, s: tuple(st.chain[role, s][0][-1][1:]) if (role, s) in getattr(st, "chain", {}) else \
        ((s * 1.95, ye - e * .20) if s == g else (s * 1.72, ye - e * .20)) if role == "old" else ((s * 1.98, ye + e * .95) if s == g else (s * 1.45, ye + e * 1.2))
    if narrow:                                                   # no garage: they stand at the wall when they're done
        rest_ = lambda role, s: (g * (st.wall - .45), dict(old=(1.10, .50), new=(1.72, 3.05) if not front else (-3.2, -.12))[role][0 if s == g else 1])
    for s in (g, -g) if bearer is None else ():                  # the garage's side, the other side
        out_, mine = s * (hw + .28), s == g
        yaw_in = -s * math.pi / 2
        tilt = lambda v: yaw_in + s * e * v                      # turned a bit to where he's going (e: away from the car)
        latch = (s * (hw + .45), lat)
        if pods and takes:
            latch = (s * (hw + .33), st.cuts[kind]["ys"] + .26)
        # ---- takes the old one off, does what's to be done under it, brings the old one in
        if takes:
            wait = (g * (1.95 if mine else 1.75), ye + e * (.30 if mine else 1.35)) if not inn else rest_("old", s)
            o0, o1 = T["open"]
            path = [(st.T0 - 30, *wait), (a - (.5 if mine else 1.75), *wait)]
            if narrow:                                           # (behind the car there's no way through: round the front)
                wait = (g * (st.wall - .95), 1.45) if mine else (g * (st.wall - .55), -.35)
                path = [(st.T0 - 30, *wait), (a - .5, *wait)] if mine else round_front(st, wait, latch, st.T0 + .75, o0 + .05)
            if not mine and not inn and not narrow:
                path += [(a - 1.0, g * .3, ye + e * .85), (a - .35, -g * 1.15, ye + e * .55)]
            path += [(o0 + .05, *latch), (o1 - .40 * q, *latch), (T["up"][0], out_, yc)] + along(D0, s, T["up"][1], T["lay"][1] + .05)
            face = [(st.T0 - 30, -g * math.pi / 2), (o0 - .3, yaw_in), (T["up"][1], yaw_in), (T["out"][1], tilt(.55)), (T["lay"][1], tilt(.25))]
            if narrow:
                face = face[:3] + turning(PS0, yaw_in, T["out"][1], T["lay"][1])
            if pods:                                             # both of them with the panel, and back for the cover
                v0 = T["pods"][0]
                i_ = [q_[0] for q_ in path].index(T["up"][0])
                path[i_] = (T["up"][0], out_, yb)
                go_ = along(DA, s, v0 + .30, v0 + 3.25)
                back_ = [(v0 + 4.05, g * .10, ye + e * 1.15), (v0 + 4.60, g * 1.35, ye + e * .35)] if mine else []
                path = path[:i_] + [(v0 + .02, out_, yA)] + go_ + back_ + [(T["up"][0] - .10, out_, yb)] + path[i_:]
                face = face[:2] + [(v0 + .3, yaw_in)] + turning(PSA, yaw_in, v0 + .6, v0 + 2.9) + [(v0 + 3.25, yaw_in + psA), (T["up"][0] - .25, yaw_in)] + face[2:]
                face.sort(key=lambda q_: q_[0])
            held = [(T["up"][0] - .3, T["lay"][1]), (T["clear"][0], T["down"][1])] + ([(T["pods"][0], T["pods"][0] + 3.3)] if pods else [])
            segs = [(o0, o1 - .30 * q, *latches(s, 0)), ((o1 if not pods else T["pods"][1]) - .05, T["lay"][1] - .02, *hold(s, X0, R0))]
            one_, back = [], along(D0, s, T["lay"][1], T["lay"][1])[0][1:]
            eyes = [(o0 - .6, [0, lat, zl]), (o1, [0, lat, zl]), (T["out"][1], [0, yc + off[1], .7]), (T["lay"][1], [0, yc + down_[1], .3])]
            if mine and plug is not None:                        # he pulls the lamps' plug, last
                one_.append((-e, T["dark"][0] - .22, o1 - .02, plug - [0, 0, .01], [-g, 0, -.3], [-g, 0, -.1], .8))
            wide = np.maximum(.55 * go(o0, o1), go(T["lay"][0] + .3, T["lay"][1] + .1))
            knee = zero
            if work:
                w0, w1 = T["work"]
                bench = (s * min(hw + .10, 1.0), cut + e * (.46 if not pods else .16))          # (others are at the wheels)
                do = tuple(np.stack([zero + s * .55, zero + cut + e * (.10 + d), zero + .47 + d * .35], 1) + _busy(t, st.seed + 7 * int(s) + i, (.13, .15, .10)) for i, d in enumerate((.16, -.10)))
                if narrow:                                       # past the new one that waits there, or round the other side
                    L__ = [back] + ([(g * .52, ye + e * (.9 + 2 * hw)), (g * .55, ye + e * .75), (g * 1.42, ye - e * .10)] if mine else [(-g * .10, ye + e * (1.6 + 3 * hw)), (-g * 1.05, ye + e * 1.2), (-g * 1.45, ye - e * .15)] if getattr(st, "bent_at", 0) != -g else
                                    [(-g * .10, ye + e * (1.6 + 3 * hw)), (-g * 1.6, ye + e * 1.5), (-g * (st.half + 2.25), ye - e * .1), (-g * (st.half + 2.0), cut + e * .1), (-g * 1.55, cut - e * .10)]) + [bench]
                    d_ = np.r_[0, np.cumsum([math.dist(p_, q_) for p_, q_ in zip(L__[:-1], L__[1:])])]
                    x0_ = T["lay"][1] + .20
                    w0 = max(w0, x0_ + d_[-1] / 3.3 + .1)
                    path += [(x0_ + v_ / d_[-1] * (w0 - .05 - x0_), *p_) for v_, p_ in zip(d_, L__)] + [(w1 - .1, *bench)]
                    if mine:
                        path += [(w1 + .45, g * 1.75, bench[1] - .25), (w1 + 1.0, *rest_("old", s))]
                    else:
                        x0_ = w1 - .1
                        for p_ in ((-g * 1.62, .2), (-g * 1.55, st.ends[0] - .15), (-g * .60, st.ends[0] - .95), (g * 1.3, st.ends[0] - .80), (g * 1.9, st.ends[0] + .4), rest_("old", s)):
                            x0_ += math.dist(p_, path[-1][1:]) / 3.1
                            path.append((x0_, *p_))
                else:
                    path += [(T["lay"][1] + .25, *back), (w0 - .05, *bench), (w1 - .1, *bench), (w1 + .72, *back)]
                segs.append((w0 + .1, w1 - .15, do, [-s * .3, 0, -1.0], [-s, 0, -.5], .62))
                face += [(w0 - .1, yaw_in), (w1 - .1, yaw_in), (w1 + .72, yaw_in)]
                eyes += [(w0, [0, cut, .45]), (w1 - .2, [0, cut, .45])]
                knee = go(w0 + .3, w1 - .3, .1)
            c1, c2 = T["clear"]
            if narrow:
                if not work:
                    path += [(T["lay"][1] + .1, *back), (T["lay"][1] + 1.8, g * .50, ye + e * .7), (T["lay"][1] + 2.6, *rest_("old", s))]
            elif stood:                                          # done: out of the way
                path += [(T["lay"][1] + .1, *back)] if not work else []
                path += [(c1 + 1.0, *rest_("old", s))]
            else:
                path += [(c1, *back)] + along(D0, s, c1 + .15, T["down"][1] + .05)
                segs.append((c1 + .12, T["down"][1] - .05, *hold(s, X0, R0)))
            face += [(c1, yaw_in), (T["down"][1], yaw_in)]
            eyes += [(c1 - .5, [0, yc + down_[1], .4]), (am, door + [0, yc, .7]), (T["down"][1], spot + [0, yc, .3])]
            wide = np.maximum.reduce([wide, go(c1, c2, .3), go(T["down"][0] + .3, T["down"][1] + .1)])
            leaves = T["down"][1] + .6 + (0 if mine else .5)
            if narrow:
                leaves = max(leaves, path[-1][0] + .02)
            elif not inn:                                          # round what he put down, not over the wheels
                y_ = ye + e * 1.02
                lane_ = [(g * 4.75, y_)] if mine else [(g * 2.15, y_), (g * 4.6, y_)]
                x_, at__ = T["down"][1] + .15, np.array(path[-1][1:], float)
                for w_ in lane_:
                    x_ += float(np.linalg.norm(np.array(w_) - at__)) / 2.7
                    at__ = np.array(w_)
                    path.append((x_, *w_))
                leaves = x_ + .02
            path += [(leaves + 1.0, *path[-1][1:]), (end + 90, *path[-1][1:])]
            if pods:
                v0 = T["pods"][0]
                segs[0] = (o0, o1 - .25 * q, *tee(s))
                segs.insert(1, (v0 - .05, v0 + 3.22, *hold(s, XA, RA)))
                eyes = [q_ for q_ in eyes if q_[0] <= o0] + [(o1 - .3, [s * .7, st.cuts[kind]["ys"] + .3, .8]), (v0 + .4, [0, yA, .5]), (v0 + 3.0, [lieA[0], lieA[1] + yA, .3])] + [q_ for q_ in eyes if q_[0] >= T["up"][0]]
                wide = np.maximum(wide, .7 * go(v0 + 2.7, v0 + 3.2, .25))
            someone(s, path, face, segs, held, leaves, wide, knee, eyes, one_, go(st.T0 - 3.0, a - (.5 if mine else 1.75), .5), role="old",
                    then=([lambda p, w_=T["work"]: driver(p, [(w_[0], w_[1] - .2)])] if mine and work else []) + ([tees[s]] if s in tees and not pc.DRY[0] else []))      # (the catches he does by hand)
        # ---- stands there with the new one, puts it on and does the catches
        s0, s1 = T["shut"]
        pt0, pt1 = T["pat"]
        n0_, n1_ = T["plug"]
        at_new = (lie[0] + s * (hw + .20), lie[1] + yc) if not narrow else (lie[0], lie[1] + yc + s * (hw + .20) * math.sin(psi))
        if pods:
            at_new = along(D1, s, p0, p0)[0][1:]
        path = [(st.T0 - 30, *at_new), (p0, *at_new)] + along(D1, s, p0 + .15, T["on"][1])
        if pods:                                                 # back for the other piece
            v1 = T["pan"][0]
            path += ([(v1 + .85, g * 1.42, ye + e * .20)] if mine else [(v1 + .50, -g * 1.28, ye + e * .30), (v1 + 1.25, g * .45, ye + e * (1.4 if not narrow else 2.5))]) + along(DN, s, v1 + 2.0, v1 + pan_)
            latch = (s * (hw + .33), st.cuts[kind]["ys"] + .26)
        if inn and kind == "wing":                               # (the others need that place until then)
            w2 = rest_("new", s)
            path = [(st.T0 - 30, *w2), (p0 - 1.3, *w2), (p0 - .15, *at_new)] + path[1:]
        late = mine and plug is not None
        first_ = n1_ + .05 if late else s0 + .25
        far_ = not mine and not inn
        if far_:
            s1 = max(s0 + .9, s1 - 1.0)
        path += [(first_ if not late else n0_ + .15, *latch), (s1, *latch)] + ([(pt0 + .3 * q, s * (hw + .40), yc), (pt1, s * (hw + .40), yc), (pt1 + 1.0, g * 2.6, ye + e * .5)] if not far_ and pt1 - pt0 > .3 else [])
        if far_:                                             # (round the outside: the ones with the wheels come across right now)
            path += [(s1 + .70, -g * 1.55, ye + e * .95), (s1 + 1.25, -g * .35, ye + e * 1.85), (s1 + 1.95, g * 1.75, ye + e * 1.75)]
        if inn:                                                  # out of the way of the car, it comes out right after
            path = [k for k in path if k[0] <= pt1 + .01] + [(pt1 + 1.2, *rest_("new", s))]
        if narrow:                                               # to the wall, out of the car's way
            path = [k for k in path if k[0] <= (s1 if far_ else pt1) + .01]
            x0_ = path[-1][0]
            for p_ in ([(g * 1.75, yc - e * .1)] if mine and not getattr(st, "turn", None) else [(g * 1.62, ye + e * .55)] if mine else [(-g * 1.55, ye + e * .15), (-g * .9, ye + e * .80), (g * .9, ye + e * .80), (g * 1.7, ye - e * .1)] if not front else [(-g * 1.5, y0 - .1), (-g * .8, y0 - .8), (g * .9, y0 - .8), (g * 1.7, y0 + .2)]) + [rest_("new", s)]:
                x0_ += math.dist(p_, path[-1][1:]) / 3.0
                path.append((x0_, *p_))
        path += [(end + 60, g * 4.4, ye + e * .7)] if st.den is None and not inn and not narrow else [(end + 60, *path[-1][1:])]
        face = [(st.T0 - 30, yaw_in), (T["on"][0], yaw_in), (s1 if far_ else pt1, yaw_in)]
        if narrow:
            face = [(st.T0 - 30, yaw_in + psi), (T["bring"][0], yaw_in + psi)] + turning(PS1, yaw_in, T["bring"][0] + .1, T["bring"][1]) + face[1:]
        shoulder = side[(np.abs(side[:, 0]) > .5 * hw) & (np.abs(side[:, 0]) < .9 * hw)]
        shoulder = shoulder[np.argsort(np.abs(shoulder[:, 1] - yc))[:200]] if len(shoulder) else side
        top = float(np.percentile(shoulder[:, 2], 97)) if kind != "wing" else zc
        tap = np.abs(np.sin((t - pt0) * 2 * math.pi * 1.25 / q)) * .16
        pats = tuple(np.stack([zero + s * hw * .74, zero + yc + d, top + Cz + .004 + tap], 1) for d in (-.17, .17))
        segs = [(p0, T["on"][1], *hold(s, X1, R1))]
        if pods:
            i_ = [q_[0] for q_ in face].index(s1 if far_ else pt1)
            face = face[:i_] + [(T["on"][1], yaw_in), (v1 + 1.75, yaw_in + psi)] + turning(PSN, yaw_in, v1 + 2.4, v1 + 3.8) + face[i_:]
            segs.append((v1 + 2.05, T["pan"][1], *hold(s, XN, RN)))
        g0 = max(st.T0 - 1.0, p0 - 14.0) if not stood else p0
        if getattr(st, "bare", False) and narrow:                # (it takes a while: they work on it all the time)
            g0 = st.T0 + 3.5
        if p0 - g0 > 2.2:                                        # they get it ready while they wait: catches, tape
            c_, s_ = math.cos(psi), math.sin(psi)
            fix = tuple(np.stack([zero + lie[0] + s * (hw - .06) * c_ - d * s_, zero + lie[1] + yc + s * (hw - .06) * s_ + d * c_, zero + lie[2] + zb + .24], 1) + _busy(t, st.seed + 23 * int(s) + i, (.03, .15, .07), .9) for i, d in enumerate((-.13, .13)))
            segs.insert(0, (g0, p0 - .40, fix, [-s * .4 * c_, -s * .4 * s_, -1.0], [-s * c_, -s * s_, -.3], .40))
            low_ = go(g0, p0 - .5, .4)
        else:
            low_ = zero
        segs += [ (first_ if not late else n0_ + .1, s1 - .1, *(latches(s, 1) if not pods else bolts(s)))] + ([(pt0 + .3 * q, pt1 - .1, pats, [0, 0, -1.0], [-s, 0, 0], .06)] if not far_ and pt1 - pt0 > .3 else [])
        one_ = [(-e, n0_ + .18, n1_ + .10, plug - [0, 0, .01], [-g, 0, -.3], [-g, 0, -.1], .8)] if late else []
        eyes = [(p0 - .5, lie + [0, yc, .5]), (T["bring"][0], [0, cut, .6]), (T["on"][1], [0, lat, zl]), (s1, [0, lat, zl])] + ([(pt1, [0, yc, .7])] if not far_ else [])
        wide = np.maximum.reduce([.9 * go(p0, p0 + .5), .5 * go(T["on"][0], s1), .5 * go(pt0, pt1) * (not far_)])
        if pods:
            eyes = [q_ for q_ in eyes if q_[0] < v1] + [(v1 + .5, [g * .6, ye + e * 1.5, .5]), (v1 + 2.1, lieN + [0, yA, .5]), (v1 + 3.6, [0, yA + .4, .6]), (T["pan"][1], [0, st.cuts[kind]["ys"] + .2, .8])] + [q_ for q_ in eyes if q_[0] > T["pan"][1]]
            wide = np.maximum.reduce([.9 * go(p0, p0 + .5), .5 * go(T["on"][0], T["on"][1]), .9 * go(v1 + 2.05, v1 + 2.5), .4 * go(v1 + 3.8, s1), .5 * go(pt0, pt1) * (not far_)])
        eyes = ([(g0, lie + [0, yc, .4])] if p0 - g0 > 2.2 else []) + eyes
        someone(s, path, face, segs, [(p0 - .1, s1)] if not pods else [(p0 - .1, T["on"][1]), (v1 + 1.9, s1)], (end + .6 if not far_ else s1 + 2.0) if not narrow else path[-1][0] + .02, wide, (low_ > .5) * 1.0, eyes, one_, go(st.T0 - 3.0, p0 if p0 - g0 < 15 else g0, .5), role="new",
                then=[lambda p, w_=(first_, s1): driver(p, [(w_[0] + .15, w_[1] - .15)])] if pods else ())
    if not pc.DRY[0]:
        print(f"repair: car {st.key} gets a new {kind}, {(T['open'] if takes or front else T['pick'])[0] - st.T0:.0f}-{end - st.T0:.0f} s after it stopped" + (f" ({work:.0f} s of work under it)" if work else ""), flush=True)
    return end


def apart(L, root, ys):
    """a tail in two: ([the engine cover with the fin and the front of the wheel arches], [the panel behind it, up to the car's end]).
    The fin reaches back over that panel and stays with the cover."""
    out = ([], [])
    pts = np.concatenate([solid(o, crash.in_car(o, root)) for o in L])
    k = pts[(np.abs(pts[:, 0]) > .13) & (np.abs(pts[:, 0]) < .30) & (pts[:, 1] > ys - .10)]
    yy = np.arange(ys - .06, pts[:, 1].max() + .04, .04)
    top = np.array([q[:, 2].max() if len(q := k[np.abs(k[:, 1] - v) < .06]) > 3 else np.nan for v in yy])
    top = np.interp(yy, yy[~np.isnan(top)], top[~np.isnan(top)])            # how high the panel is there, beside the fin
    deck = lambda y: np.interp(y, yy, top) + .03
    for o in L:
        c = o.copy()
        c.data = o.data.copy()
        c.animation_data_clear()
        for col in o.users_collection:
            col.objects.link(c)
        m = crash.in_car(c, root)

        def faces():
            p = crash._car_points(c, m)
            ls, lt, mi, lv = _polys(c.data)
            return p, ls, lt, lv, np.maximum.reduceat(np.abs(p[lv, 0]), ls)
        is_fin = lambda p, ls, lt, lv, w: (w < .12) & (np.add.reduceat(p[lv, 2], ls) / lt > deck(np.add.reduceat(p[lv, 1], ls) / lt))
        p, ls, lt, lv, w = faces()
        fin = is_fin(p, ls, lt, lv, w)
        a, b, _c = _reach(p, ls, lv, ys, 1.0)
        k = np.flatnonzero(~fin & (a < -1e-4) & (b > 1e-4))
        if len(k):
            _slice(c, m, k, ys)
            p, ls, lt, lv, w = faces()
            fin = is_fin(p, ls, lt, lv, w)
        back = ~fin & (np.add.reduceat(p[lv, 1], ls) / lt > ys)
        for j, on in enumerate((~back, back)):
            if on.sum() > 1:
                q = crash._part(c, np.flatnonzero(on), f"lmu_shell_{j}_{o.name}")
                q.hide_render = q.hide_viewport = True
                out[j].append(q)
        bpy.data.objects.remove(c)
    print(f"repair: the tail is in two: {sum(len(q.data.polygons) for q in out[0])} faces of engine cover, {sum(len(q.data.polygons) for q in out[1])} of the panel at the back", flush=True)
    return out


def _is_wing(o, root):
    up = o
    while up and up != root:
        if re.sub(r"\.\d+$", "", up.name).upper() == "RWING" or re.search(r"(^|_)r_?(ear)?_?wing", up.name, re.I):
            return True
        up = up.parent
    return False
