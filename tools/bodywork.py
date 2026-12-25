"""Damage that stays on a car until its team takes it off again: dents from the knocks it had before the shot (car_health: dents), and
the new nose, tail or rear wing it gets at a stop where the replay kept it on its jacks much longer than for tyres (car_health: a
stop's sixth value).  Two people for each end, the way WEC teams do it: catches open, off with it, into the garage, the new one on.
LMU_REPAIR=0 leaves the change out, LMU_DENTS=0 the old dents."""
import math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Vector

import crash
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


def shell(root, objs, cut, front, skip, frame, deep=None, level=None, block=None):
    """The bodywork in front of (or behind) y = cut comes off as one: [(what it was part of, the piece)]. The rest stays.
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
        else:
            hard = inside and deep is not None                   # splitter, arches: cut wherever the plane goes through
            solid = np.ones(len(names), bool) if hard else paint
            line = deep if hard else cut
            a, b, _c = _reach(p, ls, lv, line, sgn)
            up = _reach(p, ls, lv, level, 1.0, 2) if hard and level is not None else None
            x = np.flatnonzero(solid[mi] & (a < -1e-4) & (b > 1e-4) & (True if up is None else up[1] > 0))
            if len(x):
                _slice(o, m, x, line)
                p, ls, lt, mi, lv = faces()
            if up is not None:
                a, b, c = _reach(p, ls, lv, line, sgn)
                up = _reach(p, ls, lv, level, 1.0, 2)
                x = np.flatnonzero((c > 0) & (up[0] < -1e-4) & (up[1] > 1e-4))
                if len(x):
                    _slice(o, m, x, level, 2)
                    p, ls, lt, mi, lv = faces()
            a, b, mid = _reach(p, ls, lv, line, sgn)
            take = solid[mi] & (mid > 0)
            if up is not None:
                take &= _reach(p, ls, lv, level, 1.0, 2)[2] > 0
            a, b, mid = _reach(p, ls, lv, cut, sgn)
            rest = ~take & (b > 0) & (stuck[mi] if inside else ~paint[mi])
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
        out.append((o, piece))
    return out


def bonnet(root, objs, y0, high):
    """The lid over the front of a GT3, from y0 to the windscreen: ([(what it was part of, the piece)], its middle, half its width,
    how high it is at some y, where the windscreen starts), or None."""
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
            return ok[np.minimum(mi, len(names) - 1)] & (c[:, 2] > high - np.where(up, .10, .16)), lo, hi, c
        for ax, lim in ((0, -wide), (0, wide), (1, y0), (1, y1)):
            on, lo, hi, _c = look()
            x = np.flatnonzero(on & (lo[:, ax] < lim - 1e-4) & (hi[:, ax] > lim + 1e-4) & (hi[:, 1] > y0) & (lo[:, 1] < y1) & (hi[:, 0] > -wide) & (lo[:, 0] < wide))
            if len(x):
                _slice(o, m, x, lim, ax)
        on, _lo, _hi, c = look()
        take = on & (np.abs(c[:, 0]) < wide) & (c[:, 1] > y0) & (c[:, 1] < y1)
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


def hold_bonnet(st, lid, t0, t1):
    """Someone takes it off at t0, stands aside with it and puts it back at t1."""
    import pitcrew as pc
    got, mid, wide = lid[:3]
    t, g, root = st.t, st.g, st.root
    F = lambda x: 1 + (x - st.t0) * st.fps
    out = st.half + .30
    aside = (g * 2.75, mid[1] + 1.15)
    by = (g * out, mid[1])
    yaw = -g * math.pi / 2
    path = [(st.T0 - 30, g * 2.9, mid[1] + .5), (t0 - 2.2, g * 2.9, mid[1] + .5), (t0 - .9, *by), (t0 + 1.0, *by), (t0 + 2.9, *aside), (t1 - 1.9, *aside), (t1 - .1, *by), (t1 + 1.9, *by), (t1 + 3.6, g * 3.0, mid[1] + .6), (t1 + 60, g * 3.0, mid[1] + .6)]
    p, rig = st.man(path, [(st.T0 - 30, yaw), (t1 + 60, yaw)], held=[(t0 - .6, t1 + 1.6)], until=t1 + 2.2)
    u = pf.ease(t, t0 + .2, t0 + 2.0) * (1 - pf.ease(t, t1, t1 + 1.3))
    f, _l = st.body_axes(p)
    Pq, Qq = st.PQ
    lift = np.mean([w[2] - w[1][2] for w in st.W.values()]) + .062
    A = np.tile(mid + [0, 0, lift], (len(t), 1))
    H = np.c_[p.xy, np.full(len(t), 1.13)] + f * .36
    X = A * (1 - u[:, None]) + H * u[:, None] + np.outer(np.sin(np.pi * u) * .10, [0, 0, 1.0])
    th = g * 1.38 * pf.ease(u, .15, .95)
    c, s_, o_ = np.cos(th), np.sin(th), np.zeros(len(t))
    Rm = np.stack([np.stack([c, o_, s_], -1), np.stack([o_, o_ + 1, o_], -1), np.stack([-s_, o_, c], -1)], -2)
    E = bpy.data.objects.new(f"lmu_lid_{st.key}", None)
    E.empty_display_size = .1
    st.coll.objects.link(E)
    pc.key_thing(E, st.fr, X, Rm, st.J)
    off, on = t0 + .2, t1 + 1.3
    for o, q in got:
        c_ = q.copy()
        st.coll.objects.link(c_)
        m = crash.in_car(q, root)
        m = m.copy()
        m[:3, 3] -= mid
        c_.parent = E
        c_.matrix_parent_inverse = Matrix.Identity(4)
        c_.matrix_basis = Matrix(m.tolist())
        pc.shown(c_, (F(off), F(on)), st.n)
        pc.shown(q, (F(off), F(on)), st.n, inside=False)
        crash.thick(c_, 4)
    w = pf.ease(t, t0 - .5, t0) * (1 - pf.ease(t, on + .1, on + .6))
    hands = [X + np.einsum("kij,j->ki", Rm, np.array([g * wide * .97, d, 0])) for d in (-.30, .30)]
    z = (hands[0][:, 2])
    down = np.interp(z, [.5, .72, .95], [.20, .06, .0]) * w
    hands = [(h, hands[i] if g > 0 else hands[1 - i], w) for i, h in enumerate("LR")]      # (facing the car from its left, the left hand is the forward one)
    p.crouch(down, (.12 + .30 * (1 - u)) * w + .5 * down, np.clip(w, 0, 1), hands=hands)
    for hand_ in hands:
        p.reach(*hand_)
    p.look(A, .5 * w)
    st.done(p, rig)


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


def tool_mesh():
    """a cordless driver: along +x, hand at the origin"""
    import pitcrew as pc
    k, b, s = pc._mat("lmu_gun_black", (.02, .02, .022), .45), pc._mat("lmu_tool_blue", (.02, .10, .32), .4), pc._mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0)
    return pc._tubes("lmu_driver", [((-.05, 0, .06), (.09, 0, .06), .030, .026, b), ((.09, 0, .06), (.13, 0, .06), .020, .014, k), ((.13, 0, .06), (.21, 0, .06), .006, .006, s),
                                    ((-.01, 0, .05), (-.03, 0, -.07), .019, .021, k), ((-.035, 0, -.07), (-.035, 0, -.115), .036, .036, b)], 12)


def _wander(t, seed, size, slow=1.0):
    """a hand that's busy with something"""
    r = np.random.default_rng(seed)
    return np.stack([sum(np.sin(t * slow * f + p) * a for f, p, a in zip(r.uniform(.5, 3.4, 4), r.uniform(0, 6.3, 4), (.45, .30, .20, .12))) for _ in range(3)], 1) * size


# ------------------------------------------------------------------ the change
def kinds_for(want, proto):
    """what is changed: on a prototype the wing sits on the tail"""
    k = set(want)
    if "wing" in k and proto:
        k = (k - {"wing"}) | {"tail"}
    return [x for x in ("tail", "nose", "wing") if x in k and not (x == "wing" and "tail" in k and proto)]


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
    # ---- when what happens
    a = a + lead
    first = 2.6 if kind == "nose" and not proto and b - a > 25 else 0.0        # the bonnet comes off before the nose
    a = a + first
    b = b - first * .5
    base = dict(open=1.9, up=1.0, out=1.3, away=5.6, down=1.1, back=3.4, pick=1.1, bring=2.8, on=1.7, shut=2.1, pat=1.2)
    if kind == "wing" and st.wing_gone:
        for k in ("open", "up", "out", "away", "down", "back"):
            base[k] = 0.0
        base["pick"] = 1.3
    total = sum(base.values())
    room = b - a - .9
    q = float(np.clip(room / total, .62, 1.12))
    extra = max(0.0, room - total * q)
    work = extra - 3.0 if extra > 7.0 and base["open"] else 0.0
    if not work:
        q = float(np.clip(room / total, .62, 1.35))
    T, x = {}, a + .9
    for k, v in base.items():
        if k == "back" and work:
            T["work"] = (x + 3.3 * q, x + 3.3 * q + work)
            x = T["work"][1]
        T[k] = (x, x + v * q)
        x = T[k][1]
    end = x
    # ---- the pieces
    R = np.mean([w[2] for w in st.W.values()])
    wing = [o for o in st.objs if o.type == "MESH" and _is_wing(o, root)]
    with_wing = kind == "wing" or kind == "tail" and proto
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
        X = np.concatenate([p for _o, p, _m in crash.skin(root, st.objs)])
        lid = None
        if front and not proto and first:
            lid = bonnet(root, st.objs, ye + .30, st.hubs["F"][2] + .22)
        got = shell(root, st.objs, cut, front, wing, fr(T["open"][0]), deep, level, block)
        if lid is not None:
            hold_bonnet(st, lid, a - first + .7, end - .4)
        if sum(len(pc_.data.polygons) for _o, pc_ in got) < 60:
            print(f"repair: car {st.key} has no {kind} that comes off", flush=True)
            return
        kit = beneath(st, kind, proto, cut, deep, R, X, lid)
        if kit is not None:
            k_ = kit.make(f"lmu_under_{st.key}_{kind}", st.coll, np.eye(4))
            k_.parent = root
            k_.matrix_parent_inverse, k_.matrix_basis = Matrix.Identity(4), Matrix.Identity(4)
            pc.shown(k_, (F(T["up"][0]), F(T["on"][1])) if lid is None else (F(a - first + .85), F(end + .9)), st.n)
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
        m[2, 3] = np.mean([w[2] - w[1][2] for w in st.W.values()]) + .062
        return m
    C0, C1 = stands(T["up"][0]), stands(T["on"][1])
    Cz = C0[2, 3]
    rest = .012 - (zlow + Cz)                                    # lying on the ground
    carry = float(np.clip(.98 - (zc + Cz), .16, .60))
    off = np.array([0, e * 1.35, carry])                         # just off the car
    lie = np.array([g * 3.55, ye + e * .80 - yc, rest])          # where the new one lies ready
    if st.den is not None:
        s_, I, _y = st.den
        door, spot = (I @ np.array([s_ * .98, v, 0, 1.0]) for v in (-.8, 2.45 if not (both and kind == "tail") else 4.9))
        door, spot = np.array([door[0], door[1] - yc, carry]), np.array([spot[0], spot[1] - yc, rest])
    else:
        door, spot = np.array([g * 3.0, e * .4 + ye * .55 - yc, carry]), np.array([g * 3.9, ye * .45 - yc, rest])
    a0, a1 = T["away"]
    leg = np.array([np.linalg.norm((door - off)[:2]), np.linalg.norm((spot - door)[:2])])
    am = a0 + (a1 - a0) * leg[0] / leg.sum()
    old = [(T["up"][0], np.zeros(3)), (T["up"][1], np.array([0, e * .10, .27])), (T["out"][1], off), (am, door), (a1, spot * [1, 1, 0] + [0, 0, carry]), (T["down"][1], spot)]
    p0, p1 = T["pick"]
    new = [(p0, lie), (p1, lie * [1, 1, 0] + [0, 0, carry]), (T["bring"][1], off), (T["on"][0] + (T["on"][1] - T["on"][0]) * .55, np.array([0, e * .10, .27])), (T["on"][1], np.zeros(3))]
    D0, D1 = pf.track(t, old), pf.track(t, new)

    def pose(C, D, ks):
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
        Rm = Rx @ Ry
        mid = np.array([0, yc, zc])
        X = C[:3, 3] + D + mid - np.einsum("kij,j->ki", Rm, mid)
        return X, C[:3, :3] @ Rm
    X0, R0 = pose(C0, D0, [(T["up"][0], T["up"][1], T["out"][0], T["out"][1], e * .07)])
    X1, R1 = pose(C1, D1, [(T["bring"][1], T["on"][0] + .3 * q, T["on"][0] + .8 * q, T["on"][1], e * .07)])
    tag = f"{st.key}_{kind}"

    def loose(parts, X, Rm, name, a_, b_, new_):
        E = bpy.data.objects.new(f"lmu_{name}_{tag}", None)
        E.empty_display_size = .1
        st.coll.objects.link(E)
        pc.key_thing(E, st.fr, X, Rm, st.J)
        for o in parts:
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
            pc.shown(c, (F(a_), F(b_)), st.n)
    wings = wing if with_wing else []
    gone = with_wing and st.wing_gone
    if base["open"]:
        loose(here + ([] if gone else wings), X0, R0, "old", T["up"][0], 1e9, False)
    loose(here + wings, X1, R1, "new", -1e9, T["on"][1], True)
    for o in here:                                               # on the car: the old one until it's lifted off, then the new one
        n_ = fresh(o, o.name + "_new")
        pc.shown(n_, (F(T["on"][1]), 1e9), st.n)
        pc.shown(o, (-1e9, F(T["up"][0])), st.n)
    for o in wings:
        if gone:
            o.hide_render = o.hide_viewport = False
            if o.animation_data and any(c.data_path == "hide_render" for c in crash._curves(o)):
                o.animation_data_clear()
            pc.shown(o, (F(T["on"][1]), 1e9), st.n)
        else:
            pc.shown(o, (F(T["up"][0]), F(T["on"][1])), st.n, inside=False)

    # ---- the two who do it
    ctr = lambda D, i: np.array([0, yc]) + D[i][:2]
    lat = cut + e * (.16 if kind != "wing" else 0)
    zl = float(np.clip(low(lat) + .22, .45, .85)) if kind != "wing" else zc + .10
    for s in (g, -g):                                            # the garage's side, the other side
        out_ = s * (hw + .33)
        mine = s == g
        at_new = lambda: np.array([lie[0] + out_, lie[1] + yc])
        wait = (g * 2.05, ye + e * (.25 if mine else 1.05))
        latch = (s * (hw + .45), lat)
        grip = (out_, yc)
        path = [(st.T0 - 30, *wait), (a - (.5 if mine else 2.4), *wait)]
        if not mine:
            path += [(a - 1.5, g * .9, ye + e * .85), (a - .5, -g * 1.1, ye + e * .75)]
        yaw_in = -s * math.pi / 2
        face = [(st.T0 - 30, -g * math.pi / 2)]
        held, segs = [], []
        zero = np.zeros(len(t))
        hold = lambda X, Rm, C: tuple(np.einsum("kij,j->ki", Rm, np.array([s * (hw - .05), y, z])) + X for y, z in ((ga, za), (gb, zb)))
        latches = tuple(np.tile([s * (hw - .07), lat + d, zl + Cz], (len(t), 1)) + _wander(t, st.seed + int(s) + i, (.02, .035, .035), 2.2) for i, d in enumerate((-.13, .13)))
        swap = lambda ab: ab if -s > 0 else ab[::-1]             # (facing the car from its left the left hand is the forward one)
        if base["open"]:
            o0, o1 = T["open"]
            path += [(o0 - .1, *latch), (o1 - .55 * q, *latch), (T["up"][0], *grip), (T["up"][1], out_, yc + e * .10)]
            c = lambda x: np.array([0, yc]) + D0[near(x)][:2] + [out_, 0]
            path += [(x, *c(x)) for x in np.arange(T["up"][1] + .15, T["down"][1], .2)] + [(T["down"][1] + .1, *c(T["down"][1]))]
            held.append((T["up"][0] - .3, T["down"][1]))
            segs += [(o0, o1 - .35 * q, latches), (o1 - .05, T["down"][1] - .05, hold(X0, R0, C0))]
            face += [(o0 - .5, yaw_in), (T["down"][1], yaw_in)]
            back = c(T["down"][1])
            if work:
                w0, w1 = T["work"]
                bench = (s * (hw + .30), ye - e * .55)
                inn = (door[0] - g * .6, door[1] + yc)
                go = T["down"][1]
                path += [(go + (w0 - go) * .38, *inn)]
                if not mine:
                    path += [(go + (w0 - go) * .66, g * 1.0, ye + e * .8), (go + (w0 - go) * .84, -g * 1.2, ye + e * .7)]
                path += [(w0, *bench), (w1 - 1.2, *bench)]
                do = tuple(np.tile([s * .56, ye - e * (.62 + d), .46 + d * .4], (len(t), 1)) + _wander(t, st.seed + 7 * int(s) + i, (.10, .10, .09)) for i, d in enumerate((.12, -.12)))
                segs.append((w0 + .1, w1 - 1.3, do))
                face += [(w0 - .2, yaw_in), (w1 - 1.2, yaw_in)]
                if not mine:
                    path += [(w1 - .4, -g * 1.1, ye + e * .8), (w1 + .4, g * .7, ye + e * 1.0)]
            else:
                bk0, bk1 = T["back"]
                path += [(bk0 + (bk1 - bk0) * .5, (back[0] + at_new()[0]) / 2 if mine else door[0] - g * 1.0, (back[1] + at_new()[1]) / 2 if mine else door[1] + yc)]
        path += [(p0 - .15, *at_new()), (p0 + .55 * q, *at_new())]
        c = lambda x: np.array([0, yc]) + D1[near(x)][:2] + [out_, 0]
        path += [(x, *c(x)) for x in np.arange(p0 + .7 * q, T["on"][1], .2)] + [(T["on"][1], *c(T["on"][1]))]
        held.append((p0 - .1, T["shut"][1]))
        s0, s1 = T["shut"]
        pt0, pt1 = T["pat"]
        path += [(s0 + .5 * q, *latch), (s1, *latch), (pt0 + .3 * q, s * (hw + .40), yc), (pt1, s * (hw + .40), yc), (pt1 + 1.4, g * 2.6 if mine else -g * 1.5, ye + e * (.5 if mine else .7))]
        if not mine:
            path += [(pt1 + 3.1, g * 1.6, ye + e * .9)]
        path += [(end + 60, g * 4.4, ye + e * .7)] if st.den is None else [(end + 60, *path[-1][1:])]
        face += [(p0 - .3, yaw_in), (pt1, yaw_in)]
        shoulder = side[(np.abs(side[:, 0]) > .5 * hw) & (np.abs(side[:, 0]) < .9 * hw)]
        shoulder = shoulder[np.argsort(np.abs(shoulder[:, 1] - yc))[:200]] if len(shoulder) else side
        top = float(np.percentile(shoulder[:, 2], 97)) if kind != "wing" else zc
        tap = np.abs(np.sin((t - pt0) * 2 * math.pi * 1.15 / q)) * .16
        pats = tuple(np.stack([zero + s * hw * .74, zero + yc + d, top + Cz + .03 + tap], 1) for d in (-.17, .17))
        segs += [(p0, T["on"][1], hold(X1, R1, C1)), (s0 + .55 * q, s1 - .1, latches), (pt0 + .3 * q, pt1 - .1, pats)]
        p, rig = st.man(path, face, held=held, until=end + (.6 if mine else 2.4))
        hands = []
        for i, h in enumerate("LR"):
            X, w = pc.follow(t, [(u0, u1, swap(ab)[i]) for u0, u1, ab in segs], .24)
            hands.append((h, X, w))
        w = np.maximum(hands[0][2], hands[1][2])
        z = (hands[0][1][:, 2] + hands[1][1][:, 2]) / 2
        k_ = np.hanning(9)[1:-1]
        down = np.convolve(np.pad(np.interp(z, [.16, .34, .56, .80, 1.0], [.60, .52, .36, .12, 0.0]) * w, 3, "edge"), k_ / k_.sum(), "valid")
        p.crouch(down, .16 + 1.0 * down, np.clip(w * 1.0, 0, 1), hands=hands)
        for hand_ in hands:
            p.reach(*hand_)
        eye = pf.track(t, [(T["open"][0], [0, lat, zl]), (T["up"][1], [0, yc, .7])] if base["open"] else [(p0, lie + [0, yc, .5])])
        p.look(eye if len(eye) == len(t) else np.tile([0, yc, .7], (len(t), 1)), .55 * w)
        st.done(p, rig)
        if mine:                                                 # he has the driver, for the catches and what's under it
            o = pc._obj("lmu_driver", tool_mesh(), st.coll)
            f, _l = st.body_axes(p)
            d = pf.nrm(f + [0, 0, -.25])
            y_ = pf.nrm(np.cross(np.tile([0, 0, 1.0], (len(t), 1)), d))
            pc.key_thing(o, st.fr, p.hand("R") + d * .02 - [0, 0, .02], np.stack([d, y_, np.cross(d, y_)], -1), st.J)
            on = np.zeros(st.n + 2, bool)
            use = [(T["shut"][0] + .5 * q, T["shut"][1])] + ([(T["open"][0], T["open"][1] - .4 * q)] if base["open"] else []) + ([(T["work"][0], T["work"][1] - 1.3)] if work else [])
            for u0, u1 in use:
                on[int(np.clip(F(u0), 0, st.n + 1)):int(np.clip(F(u1), 0, st.n + 1))] = True
            h = ~on[1:st.n + 1]
            i = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
            o.hide_render = o.hide_viewport = bool(h[0])
            if len(i) > 1:
                for c in ("hide_render", "hide_viewport"):
                    pc.ANIMATE[0](o, c, [h[i].astype(float).tolist()], (i + 1).astype(np.float32), "CONSTANT")
    print(f"repair: car {st.key} gets a new {kind}, {T['open'][0] - st.T0:.0f}-{end - st.T0:.0f} s after it stopped" + (f" ({work:.0f} s of work under it)" if work else ""), flush=True)


def _is_wing(o, root):
    up = o
    while up and up != root:
        if re.sub(r"\.\d+$", "", up.name).upper() == "RWING" or re.search(r"(^|_)r_?(ear)?_?wing", up.name, re.I):
            return True
        up = up.parent
    return False
