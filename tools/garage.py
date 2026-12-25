"""Garages with somebody home.  LMU keeps the shutters of a pit building as things of their own (pdoor00, pdoor01, ..): behind the
one next to a team's pit box this opens the door and fits the garage out the way teams do: wall boards in the car's colours with its
number, a light over the place for the car, a mat, cabinets, cases, tyres, screens with the race on them, chairs.   LMU_GARAGE=0: shut.
Axes in a garage: x along the door, y into the building, z up, from the middle of the doorstep."""
import math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Vector

BLACK, WHITE, DARK = (.012, .012, .014), (.70, .70, .70), (.035, .035, .04)


def mat(name, c, r=.5, metal=0.0, coat=0.0, glow=0.0):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = (*c, 1), r, metal
        b.inputs["Coat Weight"].default_value = coat
        if glow:
            b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (1, .97, .92, 1), glow
    return m


class Build:
    """one mesh out of many boxes and bars"""

    def __init__(self):
        self.v, self.f, self.m, self.uv, self.mats, self.n = [], [], [], [], [], 0

    def _mat(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def add(self, v, f, m, uv=None):
        k = self._mat(m)
        for i, q in enumerate(f):
            self.f.append(tuple(self.n + j for j in q))
            self.m.append(k)
            self.uv += list(uv[i]) if uv is not None else [(0, 0)] * len(q)
        self.v.append(np.asarray(v, float))
        self.n += len(v)

    def box(self, c, s, m, yaw=0.0, top=None):
        x, y, z = (q / 2 for q in s)
        v = np.array([[a * x, b * y, d * z] for d in (-1, 1) for b in (-1, 1) for a in (-1, 1)])
        co, si = math.cos(yaw), math.sin(yaw)
        v = v @ np.array([[co, si, 0], [-si, co, 0], [0, 0, 1]]) + c
        F = [(0, 2, 3, 1), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)]
        self.add(v, F, m)
        self.add(v[4:], [(0, 1, 3, 2)], top or m)

    def bar(self, a, b, r, m, seg=8):
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / max(1e-9, np.linalg.norm(b - a))
        x = np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(d, x)
        an = np.arange(seg) * 2 * math.pi / seg
        ring = (np.cos(an)[:, None] * x + np.sin(an)[:, None] * y) * r
        self.add(np.concatenate([a + ring, b + ring]), [(i, (i + 1) % seg, seg + (i + 1) % seg, seg + i) for i in range(seg)] + [tuple(range(seg - 1, -1, -1)), tuple(range(seg, 2 * seg))], m)

    def rod(self, P, r, m, seg=10, flat=1.0):
        """a bent bar through the points P; flat: how much wider than high"""
        P = np.asarray(P, float)
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        X = np.cross(T, [0, 0, 1.0])
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        Y = np.cross(X, T)
        an = np.arange(seg) * 2 * math.pi / seg
        r = np.broadcast_to(r, len(P))
        v = (P[:, None] + (np.cos(an)[None, :, None] * X[:, None] * flat + np.sin(an)[None, :, None] * Y[:, None]) * r[:, None, None]).reshape(-1, 3)
        f = [(k * seg + i, k * seg + (i + 1) % seg, (k + 1) * seg + (i + 1) % seg, (k + 1) * seg + i) for k in range(len(P) - 1) for i in range(seg)]
        self.add(v, f + [tuple(range(seg - 1, -1, -1)), tuple(range(len(v) - seg, len(v)))], m)

    def screen(self, c, w, h, face, m, frame, tilt=0.0):
        """a picture on a flat box, looking towards `face` (a direction on the ground)"""
        f = np.array([*face, 0.0]) / np.hypot(*face)
        x = np.array([-f[1], f[0], 0])                           # to the right for who looks at it
        z = np.array([0, 0, 1.0])
        n = f * math.cos(tilt) - z * math.sin(tilt)
        up = z * math.cos(tilt) + f * math.sin(tilt)
        c = np.array(c, float)
        q = [c + n * .003 + x * a * w / 2 + up * b * h / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        self.add(q, [(0, 1, 2, 3)], m, [((0, 0), (1, 0), (1, 1), (0, 1))])
        a, b = w / 2 + .018, h / 2 + .018
        e = [c + x * i * a + up * j * b for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        v = np.array(e + [p - n * .045 for p in e])
        self.add(v, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], frame)

    def make(self, name, coll, M, smooth=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.concatenate(self.v).tolist(), [], self.f)
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.array(self.m, np.int32))
        u = me.uv_layers.new(name="UVMap")
        u.data.foreach_set("uv", np.array(self.uv, np.float32).ravel())
        if smooth:
            me.polygons.foreach_set("use_smooth", np.ones(len(self.f), bool))
            me.set_sharp_from_angle(angle=math.radians(35))
        o = bpy.data.objects.new(name, me)
        coll.objects.link(o)
        o.matrix_world = Matrix(np.asarray(M).tolist())
        return o


def text(s, coll, M, at, size, m, face, flat=False, align="CENTER", deep=.002, bold=.006):
    """letters on a wall that looks towards `face`, or lying on the floor (read from `face`)"""
    c = bpy.data.curves.new("lmu_garage_text", "FONT")
    c.body, c.align_x, c.align_y, c.size, c.extrude, c.offset = s, align, "CENTER", size, deep, bold * size
    c.resolution_u = 6
    c.materials.append(m)
    o = bpy.data.objects.new("lmu_garage_text", c)
    coll.objects.link(o)
    f = np.array([*face, 0.0]) / np.hypot(*face)
    x = np.array([-f[1], f[0], 0])
    R = np.stack([x, -f, [0, 0, 1.0]], 1) if flat else np.stack([x, [0, 0, 1.0], f], 1)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, at
    o.matrix_world = Matrix((np.asarray(M) @ T).tolist())
    return o


# ------------------------------------------------------------------ finding them
def shutters(track_objs):
    """every garage door: {name: (object, middle of the doorstep, direction along it, width, height)}"""
    out = {}
    for o in track_objs:
        if o.type != "MESH" or not re.match(r"pdoor\d", o.name, re.I) or not 3 < len(o.data.vertices) < 400:
            continue
        v = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", v)
        W = np.array(o.matrix_world)
        v = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        c = v - v.mean(0)
        u = np.linalg.svd(c[:, :2], full_matrices=False)[2][0]
        s = c[:, :2] @ u
        w, h = float(np.ptp(s)), float(np.ptp(v[:, 2]))
        if not 2.5 < w < 9 or not 1.8 < h < 5:
            continue
        mid = v[:, :2].mean(0) + u * (s.max() + s.min()) / 2
        out[o.name] = (o, np.array([*mid, v[:, 2].min()]), np.array([*u, 0]), w, h)
    return out


def rays(objs):
    """cast(from, direction) -> distance to the track's own things nearby, or None"""
    from mathutils.bvhtree import BVHTree
    T = []
    for o in objs:
        me = o.data
        n = len(me.vertices)
        v = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", v)
        W = np.array(o.matrix_world)
        v = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        T.append(BVHTree.FromPolygons(v.tolist(), [tuple(p.vertices) for p in me.polygons]))

    def cast(p, d):
        got = [t.ray_cast(Vector(p), Vector(d))[3] for t in T]
        got = [g for g in got if g is not None]
        return min(got) if got else None
    return cast


def frame(door, box):
    """garage axes in the world: x along the door, y away from the pit box"""
    _o, mid, u, _w, _h = door
    y = np.array([-u[1], u[0], 0])
    if y @ (mid - box) < 0:
        y = -y
    x = np.cross(y, [0, 0, 1.0])
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 3] = x, y, mid
    return M


def tidy(objs, M, a, b, c, d):
    """the building's own loose furniture goes from where ours will stand"""
    import bmesh
    I = np.linalg.inv(M)
    for o in objs:
        n = len(o.data.vertices)
        v = np.empty(n * 3, np.float32)
        o.data.vertices.foreach_get("co", v)
        W = I @ np.array(o.matrix_world)
        q = v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
        hit = (q[:, 0] > a) & (q[:, 0] < b) & (q[:, 1] > c) & (q[:, 1] < d) & (q[:, 2] > -.3) & (q[:, 2] < 3.4)
        if not hit.any():
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.flatnonzero(hit)], context="VERTS")
        bm.to_mesh(o.data)
        bm.free()


# ------------------------------------------------------------------ fitting it out
def fit(M, left, right, depth, high, colours, number, name, model, key, coll, tv, wheels=(), seed=0):
    """left, right: how far the walls are from the middle; returns where people sit and stand (garage axes: x, y, which way they
    look, sitting or not)"""
    rng = np.random.default_rng(seed)
    c1, c2 = colours
    lum = lambda c: float(np.dot(c, [.3, .6, .1]))
    style = int(rng.integers(3)) if lum(c1) > .02 else int(rng.integers(2)) * 2
    wall, band, ink = [(WHITE, c1 if lum(c1) < .5 else c2, BLACK), (c1, c2, WHITE if lum(c1) < .35 else BLACK), (DARK, c2 if lum(c2) > .05 else c1, c2 if lum(c2) > .05 else WHITE)][style]
    mw, mb, mi = mat(f"lmu_gar_wall_{key}", wall, .32, coat=.3), mat(f"lmu_gar_band_{key}", band, .32, coat=.3), mat(f"lmu_gar_ink_{key}", ink, .35)
    blk, alu, steel = mat("lmu_gar_black", BLACK, .5), mat("lmu_gar_alu", (.62, .63, .65), .28, 1.0), mat("lmu_gar_steel", (.30, .31, .33), .35, .8)
    wht, floor = mat("lmu_gar_white", WHITE, .3, coat=.3), mat("lmu_gar_floor", (.40, .41, .42), .16, coat=.5)
    rub, red = mat("lmu_gar_mat", (.022, .022, .024), .75), mat("lmu_gar_red", (.50, .012, .012), .4)
    glow, lamp = mat("lmu_gar_light", (1, 1, 1), .4, glow=9.0), mat("lmu_gar_tube", (1, 1, 1), .4, glow=14.0)
    B = Build()
    D = depth
    tall = min(2.42, high - .25)
    # floor, line at the door, mat
    B.box(((right - left) / 2, D / 2 + .03, .004), (left + right, D - .06, .008), floor)
    B.box(((right - left) / 2, .16, .0095), (left + right, .16, .004), red)
    mx, my, ml = 0.0, min(3.9, D / 2), min(5.6, D - 1.2)
    B.box((mx, my, .011), (2.5, ml, .006), rub)
    for x in (-1.12, -1.03, 1.03, 1.12):
        B.box((mx + x, my, .0145), (.035, ml, .002), mb)
    # boards along the walls: seams, a band, a foot
    for sg, X in ((-1, left), (1, right)):
        x = sg * (X - .05)
        k = max(1, int(round((D - .5) / 1.22)))
        w = (D - .5) / k
        for i in range(k):
            B.box((x, .4 + w * (i + .5), tall / 2 + .02), (.055, w - .012, tall), mw)
        xi = x - sg * .029
        if style == 0:
            for j, z in enumerate((1.36, 1.44, 1.52)):
                B.box((xi, D / 2 + .15, z), (.004, D - .5, .045), mb)
        elif style == 1:
            B.box((xi, D / 2 + .15, 1.18), (.004, D - .5, .46), mb)
        else:
            B.box((xi, D / 2 + .15, tall - .16), (.004, D - .5, .07), mb)
            B.box((xi, D / 2 + .15, .14), (.004, D - .5, .07), mb)
        B.box((x, D / 2 + .15, .05), (.075, D - .5, .10), blk)
        B.box((x, D / 2 + .15, tall + .035), (.07, D - .5, .035), alu)
    k = max(2, int(round((left + right - .2) / 1.22)))
    w = (left + right - .12) / k
    for i in range(k):
        B.box((-left + .06 + w * (i + .5), D - .06, tall / 2 + .02), (w - .012, .055, tall), mw)
    B.box(((right - left) / 2, D - .092, tall - .17), (left + right - .12, .004, .24), mb)
    B.box(((right - left) / 2, D - .06, .05), (left + right - .12, .075, .10), blk)
    # the light over the car
    zl = min(2.72, high - .12)
    lw, ll = min(1.25, left + right - 1.6), min(3.7, D - 2.6)
    if style == 0:                                               # a truss with tubes
        for x in (-lw, lw):
            for dz in (0, .24):
                B.bar((mx + x, .5, zl + dz), (mx + x, D - .25, zl + dz), .024, alu)
            for q in np.arange(.5, D - .7, .5):
                B.bar((mx + x, q, zl), (mx + x, q + .25, zl + .24), .011, alu, 6)
                B.bar((mx + x, q + .25, zl + .24), (mx + x, q + .5, zl), .011, alu, 6)
        for y in np.arange(.9, D - .6, 1.35):
            B.bar((mx - lw, y, zl), (mx + lw, y, zl), .02, alu)
            B.box((mx, y + .09, zl - .035), (lw * 1.7, .12, .05), wht)
            B.bar((mx - lw * .8, y + .09, zl - .068), (mx + lw * .8, y + .09, zl - .068), .017, lamp)
        for x in (-lw, lw):
            for y in (.55, D - .3):
                B.bar((mx + x, y, 0), (mx + x, y, zl), .024, alu)
    else:                                                        # a wing with a bright belly, on arms from the walls
        body = mb if style == 1 else mw
        B.box((mx, my, zl + .02), (lw + .34, ll + .34, .09), body)
        B.box((mx, my, zl - .032), (lw, ll, .02), glow)
        t = np.linspace(0, 1, 22)
        for sg, X in ((-1, left), (1, right)):
            for y0 in (my - ll * .36, my + ll * .36):
                P = np.stack([mx + sg * (lw / 2 + (X - .08 - lw / 2) * t), y0 + 0 * t, zl + .03 + .18 * np.sin(t * math.pi) * (1 - t * .3) - .30 * t ** 3], 1)
                B.rod(P, .055 - .012 * t, body, 12, 1.9)
            B.bar((sg * (X - .08), my - ll * .36, zl - .27), (sg * (X - .08), my + ll * .36, zl - .27), .035, body)
    # screens: two on the far wall, one opposite the chairs
    wide = 1 if right >= left else -1                            # the chairs stand on the wider side
    Xw, Xn = (right, left) if wide > 0 else (left, right)
    B.screen((mx - .74, D - .16, 1.78), 1.32, .7425, (0, -1), tv["race"], blk, .06)
    B.screen((mx + .74, D - .16, 1.78), 1.32, .7425, (0, -1), tv["times"], blk, .06)
    B.screen((-wide * (Xn - .13), 3.3, 1.84), 1.10, .62, (wide, 0), tv["race"], blk, .08)
    B.screen((-wide * (Xn - .13), 2.0, 1.86), .80, .45, (wide, 0), tv["map"], blk, .08)
    for y in (3.3, 2.0):
        B.bar((-wide * (Xn - .10), y, 2.05), (-wide * (Xn - .10), y, tall), .012, blk, 6)
    # cabinets under them
    cx, y = -wide * (Xn - .36), 1.55
    drawer = [wht, mw, blk][style]
    while y < min(4.9, D - 2.4):
        B.box((cx, y + .41, .49), (.50, .80, .86), drawer)
        B.box((cx, y + .41, .945), (.54, .825, .05), blk)
        f = cx + wide * .252
        for z, h in ((.80, .11), (.67, .11), (.51, .17), (.28, .25)):
            B.box((f, y + .41, z), (.008, .74, h), drawer)
            B.box((f + wide * .012, y + .41, z + h / 2 - .022), (.018, .62, .014), alu)
        for q in (.08, .74):
            for s in (-.17, .17):
                B.bar((cx + s - .015, y + q, .035), (cx + s + .015, y + q, .035), .035, blk, 10)
        y += .835
    for _i in range(int(rng.integers(5, 9))):                    # what lies on them
        s = rng.uniform([.08, .10, .04], [.26, .34, .17])
        B.box((cx + rng.uniform(-.08, .08), rng.uniform(1.75, y - .25), .97 + s[2] / 2), s, [blk, red, mb, steel, wht][rng.integers(5)], rng.uniform(-.4, .4))
    B.box((cx, 1.85, 1.09), (.03, .36, .235), blk)               # a laptop
    B.box((cx + wide * .12, 1.85, .978), (.24, .36, .014), steel)
    # flight cases
    def case(x, y, sx, sy, sz, yaw=0.0):
        B.box((x, y, .13 + sz / 2), (sx, sy, sz), blk, yaw)
        co, si = math.cos(yaw), math.sin(yaw)
        P = lambda a, b, c: (x + a * co - b * si, y + a * si + b * co, .13 + c)
        hx, hy = sx / 2, sy / 2
        for a in (-hx, hx):
            for b in (-hy, hy):
                B.bar(P(a, b, 0), P(a, b, sz), .013, alu, 6)
                B.bar((*P(a * .82, b * .82, 0)[:2], .0), (*P(a * .82, b * .82, 0)[:2], .13), .03, steel, 8)
        for c in (0, sz * .72, sz):
            for a in (-hx, hx):
                B.bar(P(a, -hy, c), P(a, hy, c), .013, alu, 6)
            for b in (-hy, hy):
                B.bar(P(-hx, b, c), P(hx, b, c), .013, alu, 6)
    case(-wide * (Xn - .62), D - 1.0, .9, .62, .95)
    case(-wide * (Xn - .55), D - 1.85, .7, .6, .62, .12)
    case(wide * (Xw - .55), 6.3 if D > 8 else D - 2.0, .62, 1.05, .72)
    # chairs
    spots = []
    y = 1.55
    for i in range(5):
        x = wide * (Xw - .42)
        if y > D - 1.6:
            break
        B.box((x, y, .455), (.40, .42, .035), blk)
        B.box((x + wide * .205, y, .72), (.025, .40, .30), blk)
        for a in (-.17, .17):
            for b in (-.18, .18):
                B.bar((x + a, y + b, 0), (x + a * (1.0 if a * wide < 0 else 1.08), y + b, .45 if a * wide < 0 else .86), .011, steel, 6)
        spots.append((x - wide * .43, y, -wide * math.pi / 2, True))
        y += .74
    spots += [(-wide * .55, .95, math.pi * .10, False), (wide * .75, .80, -math.pi * .06, False), (-wide * 1.45 if Xn > 2.4 else -wide * 1.1, 1.05, math.pi * .95, False)]
    # fire extinguisher, a hose on the wall, bottles
    e = (wide * (Xw - .20), .72)
    B.bar((*e, 0.0), (*e, .42), .075, red, 14)
    B.bar((*e, .42), (*e, .50), .022, blk, 8)
    h = (-wide * (Xn - .12), .95, 1.35)
    t = np.linspace(0, 2 * math.pi * 3, 70)
    B.rod(np.stack([h[0] + wide * (.02 + .012 * t / 6), h[1] + .19 * np.sin(t), h[2] + .19 * np.cos(t)], 1), .012, red, 6)
    for q in (0, .27):
        B.bar((-wide * (Xn - .24), D - 2.55 - q, 0), (-wide * (Xn - .24), D - 2.55 - q, 1.25), .105, steel, 16)
    # a low trolley and a step
    B.box((wide * .3, D - 1.15, .42), (.9, .5, .03), alu)
    for a in (-.4, .4):
        for b in (-.2, .2):
            B.bar((wide * .3 + a, D - 1.15 + b, 0), (wide * .3 + a, D - 1.15 + b, .42), .014, alu, 6)
    B.make("lmu_garage", coll, M)
    # what's written on it all
    if number:
        n = str(number)
        for sg, X in ((-1, left), (1, right)):
            text(n, coll, M, (sg * (X - .05) - sg * .034, D - 1.9 if sg == wide else D - 3.3, 1.35 if style != 1 else 1.18), .78 if style != 1 else .42, mi, (-sg, 0))
            text(n, coll, M, (sg * (X - .05) - sg * .034, .95, 1.95), .34, mi, (-sg, 0))
        text(n, coll, M, (mx, my - ml / 2 + .48, .0165), .62, mb if lum(band) > .04 else wht, (0, -1), True, deep=.0006)
    nm = [q for q in (name, model) if q]
    if nm:
        text(nm[0].upper(), coll, M, ((right - left) / 2, D - .098, tall - .17), .15, mi if style != 0 else wht if lum(band) < .35 else blk, (0, -1), bold=.004)
        for sg, X in ((-1, left), (1, right)):
            text("\n".join(nm).upper(), coll, M, (sg * (X - .05) - sg * .034, D - 1.9 if sg == wide else D - 3.3, 2.10 if style != 1 else 1.66), .115, mi, (-sg, 0), bold=.004)
    if len(nm) > 1:
        text(nm[1].upper(), coll, M, (mx, my - ml / 2 + 1.0, .0165), .17, wht, (0, -1), True, deep=.0006, bold=.004)
    text("PIT LANE", coll, M, (mx - .9 * wide, .16, .012), .105, wht, (0, -1), True, deep=.0006, bold=.004)
    # tyres in stacks, wheels of the car if it's there
    for i in range(3):
        x, y = wide * (Xw - .52 - .72 * (i % 2)), D - .62 - .74 * (i // 2)
        for j in range(4 if i < 2 else 2):
            z = .178 + j * .352
            if wheels:
                o = bpy.data.objects.new("lmu_garage_wheel", None)
                o.instance_type, o.instance_collection = "COLLECTION", wheels[(i + j) % len(wheels)]
                coll.objects.link(o)
                T = np.eye(4)
                a = rng.uniform(0, 6)
                T[:3, :3] = np.array([[0, -math.sin(a), math.cos(a)], [0, math.cos(a), math.sin(a)], [-1, 0, 0]])
                T[:3, 3] = (x, y, z)
                o.matrix_world = Matrix((np.asarray(M) @ T).tolist())
    # the light itself
    l = bpy.data.lights.new("lmu_garage_lamp", "AREA")
    l.shape, l.size, l.size_y, l.energy, l.color = "RECTANGLE", lw, ll, 95.0, (1, .97, .92)
    o = bpy.data.objects.new("lmu_garage_lamp", l)
    coll.objects.link(o)
    T = np.eye(4)
    T[:3, 3] = (mx, my, zl - .06)
    o.matrix_world = Matrix((np.asarray(M) @ T).tolist())
    return spots


def tv_material(name, pic=None, frames=0, glow=1.6):
    """a screen: pic is a picture or the first of a numbered row"""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (.01, .01, .01, 1), .12
    if pic and os.path.exists(pic):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(pic)
        if frames > 1:
            if not pic.endswith(".mp4"):
                t.image.source = "SEQUENCE"
            t.image_user.frame_duration, t.image_user.frame_start, t.image_user.use_auto_refresh = frames, 1, True
            t.image_user.frame_offset = 0
        nt.links.new(t.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = glow
    else:
        b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (.05, .12, .3, 1), .6
    return m


def screens(pics):
    """the materials of the three kinds of screen; pics: {race, times, map: (first picture, how many)}"""
    return {k: tv_material(f"lmu_tv_{k}", *(pics.get(k) or (None, 0))) for k in ("race", "times", "map")}
