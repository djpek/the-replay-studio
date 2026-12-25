"""A pit stop, timed by the replay: it knows when a car stands in its box, when it goes up on its air jacks and when it's dropped
(car_health: stops).  Done the way WEC crews do it: a fueller and a man with an extinguisher, someone at the windscreen, one on the
air lance, and for the tyres two pairs (a gun and a pair of hands), one at each end of the car, who do the far wheel first and then
run round to the near one.  Their guns hang on yellow hoses from booms over the car.   LMU_PIT=0 leaves them out.
Job axes: the car's, standing still on flat ground: x across, y backwards, z up from the road."""
import math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import bodywork, crash, crowd_real, tyre_look
import performer as pf

RATE = 30.0
NOT_WHEEL = re.compile(r"(^|_)(bd|dg|disc|disk|brake|caliper|cal|hub|upright|susp)(_|$|\d)|disc.?glow|brake", re.I)


def _mat(name, c, r=.5, metal=0.0):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = (*c, 1), r, metal
    return m


def _tubes(name, parts, seg=14):
    """a mesh of round bars: [(from, to, radius from, radius to, material)]"""
    V, F, M, mats = [], [], [], []
    for a, b, r0, r1, m in parts:
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        fr = pf.frame(d[None], np.array([[.3, .9, .2]]))[0]
        an = np.arange(seg) * 2 * math.pi / seg
        ring = np.c_[np.cos(an), np.sin(an), np.zeros(seg)]
        k = len(V)
        V += (a + ring * r0 @ fr.T).tolist() + (b + ring * r1 @ fr.T).tolist()
        if m not in mats:
            mats.append(m)
        f = [(k + i, k + (i + 1) % seg, k + seg + (i + 1) % seg, k + seg + i) for i in range(seg)] + [tuple(range(k + seg - 1, k - 1, -1)), tuple(range(k + seg, k + 2 * seg))]
        F += f
        M += [mats.index(m)] * len(f)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.array(M, np.int32))
    sm = np.ones(len(F), bool)
    me.polygons.foreach_set("use_smooth", sm)
    me.set_sharp_from_angle(angle=math.radians(40))
    return me


def _obj(name, me, coll):
    o = bpy.data.objects.new(name, me)
    coll.objects.link(o)
    return o


def gun_mesh():
    me = bpy.data.meshes.get("lmu_wheel_gun")
    if me:
        return me
    k, s, r = _mat("lmu_gun_black", (.02, .02, .022), .45), _mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), _mat("lmu_gun_red", (.45, .02, .02), .4)
    # looks along +x to the nut, the hand on the grip below
    return _tubes("lmu_wheel_gun", [((-.17, 0, 0), (.02, 0, 0), .052, .058, r), ((.02, 0, 0), (.10, 0, 0), .058, .036, k), ((.10, 0, 0), (.20, 0, 0), .037, .040, s),
                                    ((-.09, 0, -.03), (-.115, 0, -.19), .020, .023, k), ((-.115, 0, -.19), (-.12, 0, -.24), .014, .014, s), ((-.20, 0, 0), (-.17, 0, 0), .035, .050, k)])


def lance_mesh():
    k, s = _mat("lmu_gun_black", (.02, .02, .022), .45), _mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0)
    # its tip is at 0 and it goes back along +y
    return _tubes("lmu_air_lance", [((0, -.06, 0), (0, .09, 0), .019, .019, s), ((0, .09, 0), (0, .60, 0), .015, .015, s), ((0, .10, 0), (0, .24, 0), .024, .024, k), ((0, .38, 0), (0, .58, 0), .024, .024, k)])


def nozzle_mesh():
    k, s, r = _mat("lmu_gun_black", (.02, .02, .022), .45), _mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), _mat("lmu_gun_red", (.45, .02, .02), .4)
    # looks along +x into the car
    return _tubes("lmu_fuel_nozzle", [((-.02, 0, 0), (.10, 0, 0), .062, .062, s), ((-.20, 0, 0), (-.02, 0, 0), .078, .078, r), ((-.36, 0, -.02), (-.20, 0, 0), .040, .060, k),
                                      ((-.12, -.16, .02), (-.12, .16, .02), .014, .014, k)])


def hose(name, a, b, sag, r, mat, coll):
    """a hose hanging between two things, a and b (objects)"""
    g = bpy.data.node_groups.get("lmu_hose")
    if g is None:
        g = bpy.data.node_groups.new("lmu_hose", "GeometryNodeTree")
        I = g.interface
        for nm, ty in (("A", "NodeSocketObject"), ("B", "NodeSocketObject"), ("Sag", "NodeSocketFloat"), ("Thick", "NodeSocketFloat"), ("Material", "NodeSocketMaterial")):
            I.new_socket(nm, in_out="INPUT", socket_type=ty)
        I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        N, L = g.nodes.new, g.links.new
        gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
        pa, pb = N("GeometryNodeObjectInfo"), N("GeometryNodeObjectInfo")
        for n, k in ((pa, "A"), (pb, "B")):
            n.transform_space = "RELATIVE"
            L(gi.outputs[k], n.inputs["Object"])
        mid = N("ShaderNodeVectorMath")
        mid.operation = "ADD"
        L(pa.outputs["Location"], mid.inputs[0])
        L(pb.outputs["Location"], mid.inputs[1])
        half = N("ShaderNodeVectorMath")
        half.operation = "SCALE"
        half.inputs["Scale"].default_value = .5
        L(mid.outputs[0], half.inputs[0])
        dn = N("ShaderNodeCombineXYZ")
        ng = N("ShaderNodeMath")
        ng.operation = "MULTIPLY"
        ng.inputs[1].default_value = -2.0
        L(gi.outputs["Sag"], ng.inputs[0])
        L(ng.outputs[0], dn.inputs[2])
        lo = N("ShaderNodeVectorMath")
        lo.operation = "ADD"
        L(half.outputs[0], lo.inputs[0])
        L(dn.outputs[0], lo.inputs[1])
        q = N("GeometryNodeCurveQuadraticBezier")
        q.inputs["Resolution"].default_value = 24
        L(pa.outputs["Location"], q.inputs["Start"])
        L(lo.outputs[0], q.inputs["Middle"])
        L(pb.outputs["Location"], q.inputs["End"])
        c = N("GeometryNodeCurvePrimitiveCircle")
        c.inputs["Resolution"].default_value = 8
        L(gi.outputs["Thick"], c.inputs["Radius"])
        m = N("GeometryNodeCurveToMesh")
        L(q.outputs[0], m.inputs[0])
        L(c.outputs[0], m.inputs[1])
        sm = N("GeometryNodeSetMaterial")
        L(m.outputs[0], sm.inputs[0])
        L(gi.outputs["Material"], sm.inputs["Material"])
        L(sm.outputs[0], go.inputs[0])
    o = _obj(name, bpy.data.meshes.new(name), coll)
    md = o.modifiers.new("hose", "NODES")
    md.node_group = g
    ids = {s.name: s.identifier for s in g.interface.items_tree if s.in_out == "INPUT"}
    for k, v in (("A", a), ("B", b), ("Sag", sag), ("Thick", r), ("Material", mat)):
        try:
            getattr(md.properties.inputs, ids[k]).value = v
        except AttributeError:
            md[ids[k]] = v
    return o


def key_thing(o, frames, X, R, world):
    """X: K x 3, R: K x 3 x 3 in job axes"""
    W = world[:3, :3]
    p = X @ W.T + world[:3, 3]
    q = pf.quats(W @ R)
    o.rotation_mode = "QUATERNION"
    fr = np.asarray(frames, np.float32)
    crash_animate(o, "location", p.T.tolist(), fr)
    crash_animate(o, "rotation_quaternion", q.T.tolist(), fr)


def crash_animate(o, path, ch, fr):
    ANIMATE[0](o, path, ch, fr)


ANIMATE = [None]
I3 = np.eye(3)


def follow(t, segs, fade=.28):
    """What a hand holds on to: segs [(from, to, K x 3)], going from one to the next. Returns places and how firmly."""
    segs = sorted(segs, key=lambda q: q[0])
    firm = np.zeros(len(t))
    for a, b, P in segs:
        firm = np.maximum(firm, pf.ease(t, a - fade, a) * (1 - pf.ease(t, b, b + fade)))
    X = np.array(segs[0][2], float)
    for (_a0, b0, _p), (a1, _b1, P) in zip(segs[:-1], segs[1:]):      # there when it's time for the next one, and it lets go early if that's soon
        near = a1 - b0 < 1.1
        u = pf.ease(t, min(b0 - .04, a1 - .44) if near else (a1 + b0) / 2 - .3, a1 if near else (a1 + b0) / 2 + .3)[:, None]
        X = X * (1 - u) + P * u
        if near:                                                 # it doesn't let the arm drop in between
            firm = np.maximum(firm, ((t > b0) & (t < a1)) * 1.0)
    return X, firm


def turn_y(a):
    c, s, o = np.cos(a), np.sin(a), np.zeros_like(a)
    return np.stack([np.stack([c, o, s], -1), np.stack([o, o + 1, o], -1), np.stack([-s, o, c], -1)], -2)


def minrot(a, b):
    """the smallest turn that takes direction a to b"""
    v = np.cross(a, b)
    c = float(np.clip(a @ b, -1, 1))
    if c < -.9999:
        o = np.cross(a, [0, 0, 1.0] if abs(a[2]) < .9 else [0, 1.0, 0])
        o /= np.linalg.norm(o)
        return 2 * np.outer(o, o) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def rolls(A, at):
    """turns for a thing whose axle goes through the directions A (K x 3) and that isn't turned at step `at`; it never spins on its own"""
    K = len(A)
    R = np.empty((K, 3, 3))
    R[at] = np.eye(3)
    for k in range(at + 1, K):
        R[k] = minrot(A[k - 1], A[k]) @ R[k - 1]
    for k in range(at - 1, -1, -1):
        R[k] = minrot(A[k + 1], A[k]) @ R[k + 1]
    return R


def suit(name, c1, c2, key):
    """overalls in the team's colour with a stripe down the side, black gloves, shoes and knee pads, a black balaclava. A mesh to share."""
    k = f"lmu_crew_{key}"
    me = bpy.data.meshes.get(k)
    if me:
        return me
    L = crowd_real.library()
    src = L["ob"][name]
    me = src.data.copy()
    me.name = k
    n = len(me.vertices)
    v = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    nr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    nm = {g.index: g.name[6:] for g in src.vertex_groups}
    dom = np.array([nm.get(max(x.groups, key=lambda q: q.weight).group, "") if len(x.groups) else "" for x in me.vertices])
    is_ = lambda *w: np.array([any(q in d for q in w) for d in dom])
    head = is_("Head")
    black = is_("Hand", "Finger", "Foot", "Toe", "Head", "Neck")
    legs = is_("Thigh", "Calf", "Pelvis")
    B = L["ob"]["rig_" + L["people"][name]["g"]].data.bones
    J = np.array([np.array(B[f"Bip01 L {q}"].head_local) for q in ("Foot", "Calf", "Thigh")])
    mid = np.interp(v[:, 2], J[:, 2], J[:, 1])                  # the middle of the leg, seen from the side
    for nm_, val in (("lmu_stripe", np.where(legs, v[:, 1] - mid, 1.0)), ("lmu_outer", nr[:, 0] * np.sign(v[:, 0])),
                     ("lmu_knee", np.where(is_("Thigh", "Calf"), v[:, 2] - .50, 1.0)), ("lmu_front", nr[:, 1])):
        a = me.attributes.new(nm_, "FLOAT", "POINT")
        a.data.foreach_set("value", val.astype(np.float32))
    mats = crowd_real._suit(name, c1, key)
    m = next(x for x in mats if x is not None and x.name.startswith("lmu_suit_"))
    nt = m.node_tree
    bs = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
    frm = bs.inputs["Base Color"].links[0].from_socket

    def val(q):
        n_ = nt.nodes.new("ShaderNodeAttribute")
        n_.attribute_name = q
        return n_.outputs["Fac"]

    def op(o, p, q):
        n_ = nt.nodes.new("ShaderNodeMath")
        n_.operation = o
        for i, w in enumerate((p, q)):
            if isinstance(w, (int, float)):
                n_.inputs[i].default_value = w
            elif w is not None:
                nt.links.new(w, n_.inputs[i])
        return n_.outputs[0]
    col = frm
    for mask, c in ((op("MULTIPLY", op("LESS_THAN", op("ABSOLUTE", val("lmu_stripe"), None), .017), op("GREATER_THAN", val("lmu_outer"), .25)), c2),
                    (op("MULTIPLY", op("LESS_THAN", op("ABSOLUTE", val("lmu_knee"), None), .085), op("LESS_THAN", val("lmu_front"), .15)), (.012, .012, .013))):
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        nt.links.new(mask, mx.inputs["Factor"])
        nt.links.new(col, mx.inputs["A"])
        mx.inputs["B"].default_value = (*c, 1)
        col = mx.outputs["Result"]
    nt.links.new(col, bs.inputs["Base Color"])
    for i, x in enumerate(mats):
        if x is not None and i < len(me.materials):
            me.materials[i] = x
    me.materials.append(_mat("lmu_crew_black", (.012, .012, .013), .62))
    P = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", P)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    share = np.add.reduceat(black[lv].astype(float), ls) / np.diff(np.r_[ls, len(lv)])
    P[share > .5] = len(me.materials) - 1
    me.polygons.foreach_set("material_index", P)
    import bmesh
    b = bmesh.new()
    b.from_mesh(me)
    b.verts.ensure_lookup_table()
    d = (v - HELM_C) / (HELM_R * .93)
    out = head & ((d ** 2).sum(1) > 1)
    bmesh.ops.delete(b, geom=[b.verts[i] for i in np.flatnonzero(out)], context="VERTS")      # the brim of its hard hat
    b.to_mesh(me)
    b.free()
    return me


HELM_C, HELM_R = np.array([0, -.014, 1.700]), np.array([.134, .168, .162])


def helmet(c1, c2, key):
    k = f"lmu_helmet_{key}"
    me = bpy.data.meshes.get(k)
    if me:
        return me
    nu, nv = 64, 40
    u, w = np.meshgrid(np.arange(nu) * 2 * math.pi / nu, np.linspace(0, math.radians(138), nv))
    x, y, z = np.sin(w) * np.sin(u), -np.sin(w) * np.cos(u), np.cos(w)
    r = np.ones_like(x)
    front = np.clip(-y, 0, 1)
    chin = front ** 3 * np.clip(-z + .05, 0, 1)
    r += .16 * chin                                              # the chin bar stands out
    vis = (np.abs(x) < .80) & (y < -.25) & (z < .33) & (z > -.30)
    edge = (np.abs(x) < .86) & (y < -.2) & (z < .40) & (z > -.38) & ~vis
    r = r - .035 * vis + .012 * edge
    V = np.stack([x * r * HELM_R[0], y * r * HELM_R[1], np.maximum(z * r, -.74) * HELM_R[2]], -1).reshape(-1, 3)
    F, M = [], []
    vf, xf, zf = vis.reshape(-1), x.reshape(-1), z.reshape(-1)
    for j in range(nv - 1):
        for i in range(nu):
            f = (j * nu + i, (j + 1) * nu + i, (j + 1) * nu + (i + 1) % nu, j * nu + (i + 1) % nu)
            F.append(f)
            M.append(1 if vf[list(f)].sum() > 2 else 2 if abs(xf[list(f)].mean()) < .20 and zf[list(f)].mean() > -.2 else 0)
    me = bpy.data.meshes.new(k)
    me.from_pydata((V + 0).tolist(), [], F)
    for m in (_mat(k + "_a", c1, .22), _mat("lmu_visor", (.01, .01, .012), .06), _mat(k + "_b", c2, .22)):
        m.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = .6
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.array(M, np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.set_sharp_from_angle(angle=math.radians(50))
    return me


def put_on(rig, me, coll):
    o = _obj("lmu_helmet", me, coll)
    b = rig.data.bones["Bip01 Head"]
    o.parent, o.parent_type, o.parent_bone = rig, "BONE", b.name
    o.matrix_parent_inverse = Matrix()
    o.matrix_basis = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted() @ Matrix.Translation(HELM_C.tolist())
    return o


class Stop:
    def __init__(self, root, objs, car, stop, J, g, t0, fps, n, colour, hubs, ends, half, skin, coll, rig_at=None):
        self.root, self.objs, self.car, self.J, self.g = root, objs, car, J, g
        self.T0, self.Tgo, self.ups = stop[0], stop[1], stop[2]
        self.t0, self.fps, self.n = t0, fps, n
        self.t = np.arange(t0 - .15, t0 + n / fps + .15, 1 / RATE)
        self.fr = 1 + (self.t - t0) * fps
        self.colour, self.hubs, self.ends, self.half, self.skin, self.coll, self.rig_at = colour, hubs, ends, half, skin, coll, rig_at
        self.seed = int(car.get("id") or 0) * 31
        self.colour, self.second = colour
        l = float(np.dot(self.colour, [.3, .6, .1]))
        if self.second is None:
            self.second = (.85, .55, .02) if .02 < l < .30 else (.75, .75, .75) if l <= .02 else (.02, .02, .025)
        self.key = str(car.get("id"))
        self.enter = stop[3] if len(stop) > 3 else self.T0 - 12
        self.enter = min(self.enter, self.T0 - 9)
        self.spots, self.gate, self.k = [], None, 0
        self.mend, self.den, self.wing_gone = [], None, False      # what else is changed (bodywork.py), where the old one goes, no rear wing on
        self.tyres_at = self.ups[-1][0]                          # when the wheels are done

    def man(self, path, face, yellow=False, start=None, until=None, held=()):
        """a member of the crew: waits in the garage until the car is in the pit lane (or until `start`), does its path, goes back when the
        car has left (or at `until`). held: when he carries something together with somebody"""
        self.seed += 1
        k, self.k = self.k, self.k + 1
        seats, self.pick, self.drop = (), -1e9, 1e9
        if k < len(self.spots):
            sx, sy, syaw, sits = self.spots[k]
            out, inn = self.gate
            at = lambda q: tuple(float(v) for v in q)
            w = path[0][1:3]
            first = path[1][0] if path[1][1:] == path[0][1:] else path[0][0]
            path = [q for q in path if q[0] > first] or path[-1:]
            go = self.enter + .4 + .35 * k if start is None else max(self.enter + .4 + .35 * k, start + .3 * (k % 4))
            up = go + (2.1 if sits else .2)
            side = np.clip((sy + w[1]) / 2 - inn[1], -2.1, 2.1)
            if self.den is not None:                             # past what lies there
                side = -self.den[2] * float(np.clip(-side * self.den[2], .35, 2.1))
            P = np.array([(sx, sy), (inn[0], inn[1] + side), (out[0], out[1] + side), w])
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            come = min(up + L[-1] / 1.75, first - .15)
            up = min(up, come - L[-1] / 4.0)
            go = min(go, up - 2.1) if sits else go
            there = [(up + (come - up) * l / L[-1], *at(q)) for l, q in zip(L, P)]
            path = [(-1e6, sx, sy)] + there + [(first, *w)] + path
            face = [(-1e6, syaw), (up, syaw), (come, face[0][1])] + [q for q in face[1:] if q[0] > come]
            self.pick = come + .1
            home = self.Tgo + 2.4 + .5 * k if until is None else until        # back in, when it has gone
            T = np.array([q[0] for q in path])
            last = np.array([np.interp(home, T, [q[j] for q in path]) for j in (1, 2)])
            P = np.array([last, (out[0], out[1] + side), (inn[0], inn[1] + side), (sx, sy)])
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            path = [q for q in path if q[0] < home] + [(home + l / 1.3, *at(q)) for l, q in zip(L, P)]
            end = home + L[-1] / 1.3
            path.append((end + 1e6, sx, sy))
            face = [q for q in face if q[0] < home] + [(home, face[-1][1]), (end, syaw), (end + 1e6, syaw)]
            self.drop = home - .5
            seats = ((-1e6, go), (end + 3.0, 1e7)) if sits else ()
        p = pf.Performer(self.t, path, face, seed=self.seed, seats=seats, held=held)
        p.hold = pf.ease(self.t, self.pick, self.pick + .7) * (1 - pf.ease(self.t, self.drop, self.drop + .6))
        rig, body = crowd_real.actor("Construction_Male_03", False, self.coll)
        body.data = suit("Construction_Male_03", self.colour, self.second, self.key)
        put_on(rig, helmet((.72, .62, .02), (.03, .03, .03), "fuel") if yellow else helmet(self.colour, self.second, self.key), self.coll)
        return p, rig

    def laid(self, p, X, D, place, way, floor):
        """a tool X (it points along D) lies at `place` until he picks it up, and on the ground where he puts it down afterwards"""
        if not len(self.spots):
            return X, D
        i = int(np.clip(np.searchsorted(self.t, self.drop), 0, len(self.t) - 1))
        after = X[i] * [1, 1, 0] + [0, 0, floor]
        late = (self.t > (self.pick + min(self.drop, self.t[-1] + 1e3)) / 2)[:, None]
        w = p.hold[:, None]
        flat = pf.nrm(D[i:i + 1] * [1, 1, 0] + 1e-6)[0]
        return (np.where(late, after, np.asarray(place, float)) * (1 - w) + X * w,
                pf.nrm(np.where(late, flat, np.asarray(way, float)) * (1 - w) + D * w + 1e-7))

    def done(self, p, rig):
        p.key(rig, self.fr, self.J)

    def at(self, x):
        return np.repeat(np.asarray(x, float)[None], len(self.t), 0)

    def body_axes(self, p):
        """which way a figure looks and where its left is"""
        o = np.zeros(len(self.t))
        return np.stack([np.sin(p.yaw), -np.cos(p.yaw), o], 1), np.stack([np.cos(p.yaw), np.sin(p.yaw), o], 1)

    def hang(self, o, local, to, sag, r, name, colour):
        """a hose from `local` on o to a place in job axes (or to a thing)"""
        a = bpy.data.objects.new(name + "_a", None)
        self.coll.objects.link(a)
        a.empty_display_size = .05
        a.parent, a.location = o, local
        b = to
        if not isinstance(to, bpy.types.Object):
            b = bpy.data.objects.new(name + "_b", None)
            self.coll.objects.link(b)
            b.empty_display_size = .05
            b.location = self.J[:3, :3] @ np.array(to, float) + self.J[:3, 3]
        hose(name, a, b, sag, r, _mat(name, colour, .5), self.coll)

    def still(self, name, me, at=(0, 0, 0)):
        o = _obj(name, me, self.coll)
        m = np.eye(4)
        m[:3, 3] = at
        o.matrix_world = Matrix((self.J @ m).tolist())
        return o

    # -------------------------------------------------------------------- one after the other
    def booms(self):
        """two arms from the garage out over the car, with the number on the front one"""
        g, k = self.g, _mat("lmu_boom", (.025, .025, .028), .4, .5)
        self.boom_y = {"F": self.ends[0] + .25, "R": self.hubs["R"][1] + .35}
        for e, y in self.boom_y.items():
            x0, x1, z = g * 5.7, -g * 2.1, BOOM
            wall = [((x0, y, 0), (x0, y, z + .25), .055, .055, k)]
            if len(self.spots):                                  # the door's open: it hangs on the wall over it
                x0 = float(self.gate[0][0] * .5 + self.gate[1][0] * .5) - g * .05
                wall = [((x0, y, z - .12), (x0, y, z + .42), .05, .05, k), ((x0, y, z + .42), (x0 - g * 1.5, y, z + .20), .012, .012, k)]
            parts = wall + [((x0, y, z), (x1, y, z), .030, .030, k), ((x0, y, z + .20), (x1 + g * 2.6, y, z + .20), .018, .018, k),
                     ((x1 + g * 2.6, y, z + .20), (x1 + g * 1.9, y, z), .018, .018, k)]
            for q in np.arange(x1 * g + 2.6, x0 * g - .3, .55) * g:
                parts += [((q, y, z + .20), (q + g * .28, y, z), .009, .009, k), ((q + g * .28, y, z), (q + g * .55, y, z + .20), .009, .009, k)]
            self.still("lmu_pit_boom", _tubes(f"lmu_boom_{self.key}_{e}", parts, 10))
        num = str(self.car.get("number") or "").strip()
        y, x = self.boom_y["F"], -g * 1.55
        W, H, D = .84, .50, .05
        me = bpy.data.meshes.new("lmu_pit_number")
        c = [(sx * W / 2, sy * D / 2, sz * H / 2) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        me.from_pydata(c, [], [(0, 1, 5, 4), (3, 2, 6, 7), (1, 3, 7, 5), (2, 0, 4, 6), (4, 5, 7, 6), (2, 3, 1, 0)])
        me.materials.append(_mat(f"lmu_board_{self.key}", self.colour, .4))
        o = self.still("lmu_pit_number", me, (x, y, BOOM - .36))
        self.still("lmu_pit_number_arms", _tubes(f"lmu_board_arms_{self.key}", [((x + d, y, BOOM), (x + d, y, BOOM - .12), .012, .012, k) for d in (-.3, .3)], 8))
        if num:
            l = float(np.dot(self.colour, [.3, .6, .1]))
            for side in (1, -1):
                f = bpy.data.curves.new("lmu_pit_no", "FONT")
                f.body, f.align_x, f.align_y, f.size, f.extrude = num, "CENTER", "CENTER", .46 if len(num) < 3 else .38, .002
                f.offset = .008
                q = _obj("lmu_pit_no", f, self.coll)
                q.data.materials.append(_mat("lmu_board_white", (.8, .8, .8), .45) if l < .35 else _mat("lmu_board_ink", (.01, .01, .01), .45))
                q.parent = o
                q.matrix_basis = Matrix.Translation((0, side * (D / 2 + .003), 0)) @ Matrix(((-side, 0, 0), (0, 0, side), (0, 1, 0))).to_4x4()

    def jacks(self):
        """the car's own legs: out while it's up"""
        t = self.t
        up = np.zeros(len(t))
        for a, b in self.ups:
            up = np.maximum(up, pf.ease(t, a - .12, a + .05) * (1 - pf.ease(t, b - .02, b + .25)))
        k, m = _mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), _mat("lmu_gun_black", (.02, .02, .022), .45)
        parts = []
        for x in (-1, 1):
            for y in (self.hubs["F"][1] + .62, self.hubs["R"][1] - .55):
                parts += [((x * .42, y, .008), (x * .42, y, .26), .021, .021, k), ((x * .42, y, 0), (x * .42, y, .012), .042, .042, m)]
        o = _obj("lmu_air_jacks", _tubes("lmu_air_jacks", parts, 14), self.coll)
        key_thing(o, self.fr, np.stack([0 * t, 0 * t, .13 * (1 - up)], 1), np.repeat(I3[None], len(t), 0), self.J)
        shown(o, (1 + (self.T0 - self.t0) * self.fps, 1 + (self.Tgo - .1 - self.t0) * self.fps), self.n)

    def lance(self):
        t, g = self.t, self.g
        ye = self.ends[1]
        sock = np.array([g * .55, ye - .04, .45])
        way = pf.nrm(np.array([[g * .45, 1.0, .08]]))[0]        # out of the car, along the lance
        spot = (sock[0] + way[0] * .82, sock[1] + way[1] * .82)
        wait = (g * 2.3, ye + .75)
        last = self.ups[-1][1]
        yaw = math.atan2(-way[0], way[1])
        aside = [("tail" in self.mend or "wing" in self.mend) and b - a > 14 for a, b in self.ups]      # they need the room: it stays up by itself
        far = (g * 4.6, 2.55)
        path = [(self.T0 - 30, *wait), (self.T0 - .9, *wait), (self.T0 + .25, *spot)]
        for (a, b), q in zip(self.ups, aside):
            if q:
                path += [(a + .7, *spot), (a + 2.6, *far), (b - 4.4, *far), (b - 2.2, *spot)]
        p, rig = self.man(path + [(last + .15, *spot), (last + 1.3, g * 2.5, ye + .8), (last + 60, g * 2.6, ye + .8)],
                          [(self.T0 - 30, yaw), (last + 60, yaw)])
        plugged = np.zeros(len(t))
        off = np.maximum(1 - pf.ease(t, self.T0 - .8, self.T0 + .1), pf.ease(t, last + .2, last + 1.0))
        for (a, b), q in zip(self.ups, aside):
            w = pf.ease(t, a - .42, a - .08) * (1 - pf.ease(t, b, b + .3))
            if q:
                w = w * np.maximum(1 - pf.ease(t, a + .35, a + .65), pf.ease(t, b - 1.5, b - 1.1))
                off = np.maximum(off, pf.ease(t, a + .6, a + 1.2) * (1 - pf.ease(t, b - 2.6, b - 1.9)))
            plugged = np.maximum(plugged, w)
        f, l = self.body_axes(p)
        X = sock + (1 - plugged[:, None]) * (way * .30 + [0, 0, .08])
        X = X * (1 - off[:, None]) + (np.c_[p.xy, np.full(len(t), .82)] + f * .55) * off[:, None]
        d = pf.nrm(way * (1 - off[:, None]) + (-f + [0, 0, .35]) * off[:, None])            # (the lance's own +y)
        X, d = self.laid(p, X, d, (g * 2.3, ye + 1.15, .03), (g, .15, 0), .03)
        R = pf.frame(d, self.at([.02, .05, 1.0]))[:, :, [1, 2, 0]]
        w = np.maximum(plugged, .45 * (1 - off))
        p.crouch(.27, .72, w, hands=(("L", X + d * .16, p.hold), ("R", X + d * .46, p.hold)))
        p.reach("L", X + d * .16, p.hold)
        p.reach("R", X + d * .46, p.hold)
        p.look(self.at(sock), .8 * (1 - off))
        self.done(p, rig)
        o = _obj("lmu_air_lance", lance_mesh(), self.coll)
        key_thing(o, self.fr, X, R, self.J)
        self.hang(o, (0, .58, 0), (g * 5.6, ye + 1.0, .02), .45, .011, "lmu_air_hose", (.02, .02, .022))

    def fuel(self):
        t, g = self.t, self.g
        a = next((b for _a, b in self.ups if b < self.ups[-1][0]), self.T0 + .6) + .9
        b = self.ups[-1][0] - (5.2 if self.four and not self.mend else .9)
        if b - a < 3:
            b = self.ups[-1][0] - .9
        if b - a < 3:
            return
        self.fuel_t = (a, b)
        y = self.hubs["R"][1] - .62
        port = np.array([g * (self.half - .02), y, .90])
        spot = (g * (self.half + .56), y + .16)
        wait = (g * 3.35, y + .5)
        p, rig = self.man([(self.T0 - 30, *wait), (a - 2.3, *wait), (a - .5, *spot), (b + .5, *spot), (b + 2.2, *wait), (b + 90, *wait)], [(self.T0 - 30, -g * math.pi / 2), (b + 90, -g * math.pi / 2)], True, until=b + 2.4 if self.mend else None)
        inn = pf.ease(t, a - .5, a) * (1 - pf.ease(t, b, b + .45))
        f, l = self.body_axes(p)
        carry = np.c_[p.xy, np.full(len(t), .98)] + f * .47
        near = pf.ease(t, a - 1.2, a - .4) * (1 - pf.ease(t, b + .4, b + 1.2))
        X = carry * (1 - near[:, None]) + (port + np.array([g * .30, 0, .05])) * near[:, None]
        X = X * (1 - inn[:, None]) + (port + np.array([g * .05, 0, 0])) * inn[:, None]
        hung = np.array([*(self.rig_at if self.rig_at is not None else (g * 4.9, y + 1.2, 0))[:2], 1.15]) - [g * .42, 0, 0]
        X, d = self.laid(p, X, self.at([-g, 0, 0]), hung, (-g * .5, 0, -.8), .08)
        y_ = pf.nrm(np.cross(self.at([0, 0, 1.0]), d))
        R = np.stack([d, y_, np.cross(d, y_)], -1)
        grips = [(s, X + np.array([g * .13, (1 if s == "L" else -1) * (-g) * .13, .03]), p.hold) for s in "LR"]      # (its left is towards -g y)
        p.crouch(.10, .50, near, hands=grips)
        for hand_ in grips:
            p.reach(*hand_)
        p.look(self.at(port), .9)
        self.done(p, rig)
        o = _obj("lmu_fuel_nozzle", nozzle_mesh(), self.coll)
        key_thing(o, self.fr, X, R, self.J)
        k, r = _mat("lmu_rig_grey", (.32, .33, .35), .4, .6), _mat("lmu_gun_red", (.45, .02, .02), .4)
        end = self.rig_at
        if end is None:                                          # no fuel tower of the track's own here: one of ours
            end = np.array([g * 4.9, y + 1.2, 1.9])
            wh = _mat("lmu_rig_white", (.62, .63, .65), .4)
            self.still("lmu_fuel_rig", _tubes("lmu_fuel_rig", [((0, 0, 0), (0, 0, 1.6), .05, .05, k), ((-.3, 0, 0), (.3, 0, 0), .04, .04, k), ((0, -.3, 0), (0, .3, 0), .04, .04, k), ((0, 0, 1.6), (0, 0, 2.45), .34, .34, wh),
                                                                ((0, 0, 2.45), (0, 0, 2.55), .34, .15, wh)], 24), (g * 5.15, y + 1.2, 0))
        self.hang(o, (-.36, 0, -.02), end, .85, .038, "lmu_fuel_hose", (.10, .10, .105))
        # and the man with the extinguisher
        spot = (g * 2.55, y + 1.45)
        p, rig = self.man([(self.T0 - 30, g * 3.5, y + 1.7), (a - 2.4, g * 3.5, y + 1.7), (a - .8, *spot), (b + .4, *spot), (b + 1.8, g * 3.6, y + 1.7), (b + 90, g * 3.6, y + 1.7)],
                          [(self.T0 - 30, -g * 1.2), (b + 90, -g * 1.2)], True, until=b + 2.0 if self.mend else None)
        f, l = self.body_axes(p)
        X = np.c_[p.xy, np.full(len(t), .62)] + f * .27
        X, _d = self.laid(p, X, f, (g * 3.55, y + 1.3, 0), (0, 1, 0), 0.0)
        p.reach("R", X + np.array([0, 0, .42]) - l * .03, p.hold)
        p.reach("L", X + f * .16 + l * .08 + np.array([0, 0, .46]), p.hold)
        p.look(self.at(port), .8)
        self.done(p, rig)
        k = _mat("lmu_gun_black", (.02, .02, .022), .45)
        o = _obj("lmu_extinguisher", _tubes("lmu_extinguisher", [((0, 0, 0), (0, 0, .36), .075, .075, r), ((0, 0, .36), (0, 0, .40), .075, .03, r), ((0, 0, .40), (0, 0, .46), .018, .018, k), ((-.07, 0, .46), (.07, 0, .48), .011, .011, k)], 20), self.coll)
        key_thing(o, self.fr, X, pf.rz(p.yaw), self.J)

    def screen(self):
        """someone leans over the front and wipes the windscreen while the fuel goes in"""
        if not hasattr(self, "fuel_t"):
            return
        t, g = self.t, self.g
        a, b = self.fuel_t
        a, b = a - .6, b - .2
        P = self.skin
        mid = P[np.abs(P[:, 0]) < .45]
        yy = np.arange(self.ends[0] + .3, .4, .1)
        z = np.array([mid[np.abs(mid[:, 1] - q) < .12, 2].max(initial=0) for q in yy])
        top = np.percentile(mid[:, 2], 99.5)
        rise = np.gradient(z)
        ok = (z > top * .72) & (z < top * .97)
        i = int(np.flatnonzero(ok)[np.argmax(rise[ok])]) if ok.any() else int(np.argmax(rise))
        y0, z0, slope = yy[i], z[i], float(np.clip(rise[i] / .1, .1, 1.2))
        ph = 2 * math.pi * (t - a) * .85
        sx, sy = np.sin(ph) * .20, np.sin(ph * .21) * .10
        X = np.stack([g * (.46 + 0 * t) + sx, y0 + sy, z0 + sy * slope + .035 - np.abs(sx) * .10], 1)
        spot = (g * (self.half + .22), y0 - .22)
        wait = (g * 3.1, y0 - .6)
        fc = -g * math.pi / 2
        p, rig = self.man([(self.T0 - 30, *wait), (a - 1.8, *wait), (a, *spot), (b, *spot), (b + 1.6, *wait), (b + 90, *wait)], [(self.T0 - 30, fc), (b + 90, fc)], until=b + 1.7 if self.mend else None)
        w = pf.ease(t, a - .4, a + .2) * (1 - pf.ease(t, b - .1, b + .4))
        both = (("R", X, w), ("L", self.at([g * (self.half - .28), y0 - .42, z0 - .16]), w))
        p.crouch(.04, .98, w, hands=both)
        for hand_ in both:
            p.reach(*hand_)
        p.look(X, .6 * w)
        self.done(p, rig)
        _f, l = self.body_axes(p)
        h = p.hand("R")
        o = _obj("lmu_cloth", _tubes("lmu_cloth", [((-.09, 0, 0), (.09, 0, 0), .045, .04, _mat("lmu_cloth_blue", (.10, .28, .62), .9))], 10), self.coll)
        o.scale = (1.0, 1.3, .35)
        key_thing(o, self.fr, h - [0, 0, .02], pf.rz(p.yaw), self.J)

    # -------------------------------------------------------------------- the tyres
    def corner(self, tag, W, frame):
        tyre, hub, R, _rim, L = W[tag]
        v = np.empty(len(tyre.data.vertices) * 3, np.float32)
        tyre.data.vertices.foreach_get("co", v)
        M = crash.in_car(tyre, self.root)[:3, :3]
        w2 = float(np.ptp(v.reshape(-1, 3) @ M.T, axis=0)[0]) / 2
        H = np.array([hub[0], hub[1], R + .062])
        P, Q = self.PQ
        if 0 <= frame < self.n and np.linalg.norm(P[frame][:2] - self.J[:2, 3]) < 1.2:       # where it really hangs on the jacks
            h = P[frame] + crash.qrot(Q[frame], crash.hub_track(tyre, self.root, self.n)[frame])
            H = np.linalg.inv(self.J)[:3, :3] @ (h - self.J[:3, 3])
        s = 1.0 if hub[0] > 0 else -1.0
        e = -1.0 if hub[1] < 0 else 1.0
        src = []
        for o in L:
            q, yes, no = o, False, False
            while q and q != self.root:
                yes |= bool(re.search(r"tire|tyre|rim|wheel", q.name, re.I))
                no |= bool(NOT_WHEEL.search(q.name))
                q = q.parent
            if yes and not no:
                src.append(o)
        return dict(tag=tag, tyre=tyre, H=H, R=R, w2=min(.20, max(.12, w2)), s=s, src=src,
                    at=lambda u, v, z=0.0: np.array([H[0] + s * v, H[1] + e * u, z]))

    def wheel_copy(self, c, X, A, i0, name, a, b):
        """a copy of the wheel that goes through the places X with its outer face towards A; it's on the hub at step i0. Seen from a to b (s)."""
        Rm = rolls(A, i0)
        e = bpy.data.objects.new(f"lmu_wheel_{name}_{c['tag']}", None)
        self.coll.objects.link(e)
        key_thing(e, self.fr, X, Rm, self.J)
        f_ = int(np.clip((self.t[i0] - self.t0) * self.fps, 0, self.n - 1))
        mid = crash.hub_track(c["tyre"], self.root, self.n)[f_]
        for o in c["src"]:
            if re.search(r"blur", o.name, re.I) or hidden(o, self.n)[f_]:
                continue
            m = crash.at_frame(o, self.root, f_)
            q = o.copy()
            self.coll.objects.link(q)
            q.animation_data_clear()
            for md in list(q.modifiers):
                if md.name.startswith("lmu_soft"):
                    q.modifiers.remove(md)
            m[:3, 3] -= mid
            q.parent = e
            q.matrix_parent_inverse = Matrix.Identity(4)
            q.delta_location, q.delta_rotation_quaternion = (0, 0, 0), (1, 0, 0, 0)
            q.matrix_basis = Matrix(m.tolist())
            g = tyre_look.groups(o.active_material)
            if g:
                tyre_look.frozen(q, 1.0 if name == "new" else 0.0, 0.0 if name == "new" else float(g[0].inputs["Amount"].default_value))
            shown(q, (1 + (a - self.t0) * self.fps, 1 + (b - self.t0) * self.fps), self.n)

    def pair(self, end, W):
        """the gun and the hands at one end of the car: far wheel, then round to the near one"""
        t, g = self.t, self.g
        U, Dn = self.tyres_at, self.ups[-1][1]
        ready = U - 11 if self.mend else None                      # after a repair: when that's done
        k = min((Dn - U) / 9.4, 1.25)
        T = lambda x: U + x * k
        tags = [q for q in W if (W[q][1][1] < 0) == (end == "F")]
        fr = lambda x: int((T(x) - self.t0) * self.fps)
        c1 = self.corner(next(q for q in tags if W[q][1][0] * g < 0), W, fr(.5))
        c2 = self.corner(next(q for q in tags if W[q][1][0] * g > 0), W, fr(7.0))
        e = -1.0 if end == "F" else 1.0
        P1, P2 = c1["at"], c2["at"]
        ye = self.ends[0 if end == "F" else 1]
        clear = .95 if end == "F" else 1.15
        side = self.half + .42
        turn = lambda s, more=0.0: (s * side, ye + e * (clear + more))
        yaw = lambda a, b: math.atan2(b[0] - a[0], -(b[1] - a[1]))
        xy = lambda q: (float(q[0]), float(q[1]))
        s1, s2 = c1["s"], c2["s"]
        home = {"F": (g * 3.2, ye + .1), "R": (g * 3.6, ye + .1)}[end]
        flat = np.array([0, 0, 1.0])
        out1, out2 = np.array([s1, 0, 0]), np.array([s2, 0, 0])
        near = lambda x: int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))

        # ---- the hands
        N1, O1 = P1(.95, 1.45, c1["w2"]), P1(.95, .64, c1["w2"])                 # new and old wheel at the far side
        N2, O2 = P2(-.90, 1.45, c2["w2"]), P2(-.92, .64, c2["w2"])               # and at the near one
        D = P2(.62, 2.05, c1["w2"])                                              # where he drops the first old wheel
        A1, A2 = P1(.42, .86), P2(-.42, .86)
        path = [(self.T0 - 40, *home), (U - 5.2, *home), (U - 4.1, *turn(g, .1)), (U - 2.9, *turn(-g, .1)), (U - 1.9, *xy(P1(1.62, 1.15))), (U - 1.0, *xy(P1(1.62, 1.15))), (U - .15, *xy(A1)), (T(1.05), *xy(A1)),
                (T(1.5), *xy(P1(.32, .98))), (T(1.75), *xy(P1(.30, 1.12))), (T(2.2), *xy(P1(.22, 1.05))), (T(2.6), *xy(P1(.12, .84))), (T(2.8), *xy(P1(.12, .84))), (T(3.05), *xy(P1(.34, .95))), (T(3.3), *xy(P1(.34, .95))),
                (T(3.95), *turn(s1, .12)), (T(4.75), *turn(s2, .12)), (T(5.2), *xy(P2(1.20, 1.72))), (T(5.45), *xy(P2(1.05, 1.62))), (T(6.0), *xy(A2)), (T(6.5), *xy(A2)), (T(6.95), *xy(P2(-.34, .98))),
                (T(7.2), *xy(P2(-.32, 1.12))), (T(7.6), *xy(P2(-.22, 1.05))), (T(8.0), *xy(P2(-.12, .84))), (T(8.25), *xy(P2(-.12, .84))), (T(8.9), *xy(P2(-.45, 1.55))), (Dn + .9, *xy(P2(-.45, 1.75))), (Dn + 60, *xy(P2(-.45, 1.9)))]
        at_ = lambda x: next(q[1:3] for q in reversed(path) if q[0] <= x + 1e-6)
        face = [(self.T0 - 40, -g * math.pi / 2)] + [(q, yaw(at_(q), b)) for q, b in
                [(U - 1.9, N1), (U - .7, N1), (U - .15, c1["H"]), (T(1.05), c1["H"]), (T(1.5), O1), (T(1.75), N1), (T(2.2), c1["H"] + [0, 0, 0]), (T(2.8), c1["H"]), (T(3.05), O1), (T(3.3), O1),
                 (T(5.2), D), (T(5.45), D), (T(6.0), c2["H"]), (T(6.5), c2["H"]), (T(6.95), O2), (T(7.2), N2), (T(7.6), c2["H"]), (T(8.25), c2["H"]), (T(8.9), c2["H"]), (Dn + 60, c2["H"])]]
        p, rig = self.man(path, face, start=ready)
        f, l = self.body_axes(p)
        carry, held = np.c_[p.xy, np.full(len(t), .95)] + f * (.20 + c1["w2"]), pf.nrm(f + [0, 0, .12])

        rest = np.array([home[0] - g * .62, home[1] + e * .1, c1["w2"]])

        def way(keys, *spans):
            """keys (time, place, outer face); spans: when he carries it instead"""
            X, A = pf.track(t, [(q[0], q[1]) for q in keys]), pf.track(t, [(q[0], q[2]) for q in keys])
            w = np.zeros(len(t))
            for a0, a1, b0, b1 in spans:
                w = np.maximum(w, pf.ease(t, a0, a1) * (1 - pf.ease(t, b0, b1)))
            return X * (1 - w[:, None]) + carry * w[:, None], pf.nrm(A * (1 - w[:, None]) + held * w[:, None] + 1e-6)

        def mount(P, O, N, H, out, q, x0):
            """(old wheel's keys, new wheel's keys) of one corner, x0: when the old one starts to move"""
            up = pf.nrm(out + [0, 0, .5])
            sd = pf.nrm(out + [0, 0, 1.2])
            old = [(T(x0), H, out), (T(x0 + .42), P(0, .50, H[2] - .02), out), (T(x0 + .66), P(q * .46, .66, .50), up), (T(x0 + .98), O, flat)]
            new = [(T(x0 + 1.12), N, flat), (T(x0 + 1.50), P(q * .42, .98, .46), sd), (T(x0 + 1.80), P(q * .05, .55, H[2] + .01), out), (T(x0 + 2.0), P(0, .30, H[2]), out), (T(x0 + 2.15), H, out)]
            return old, new
        o1, n1 = mount(P1, O1, N1, c1["H"], out1, 1.0, .66)
        o2, n2 = mount(P2, O2, N2, c2["H"], out2, -1.0, 6.02)
        old1, old1a = way(o1 + [(T(3.0), O1, flat), (T(5.3), D, flat)], (T(3.0), T(3.35), T(5.05), T(5.45)))
        new1, new1a = way([(U - 40, N1, flat)] + n1, (U - 41, U - 40.5, U - 1.75, U - 1.05))
        if len(self.spots):                                      # it lies ready where he'll stand
            w = (pf.ease(t, self.pick, self.pick + .7) * (t < U - 1.8) + (t >= U - 1.8))[:, None]
            new1, new1a = rest * (1 - w) + new1 * w, pf.nrm(flat * (1 - w) + new1a * w + 1e-7)
        old2, old2a = way(o2)
        new2, new2a = way([(U - 40, N2, flat)] + n2)
        down = pf.track(t, [(U - 2.0, 0.0), (U - 1.45, .46), (U - .9, .42), (U - .3, .40), (T(.9), .40), (T(1.5), .46), (T(1.8), .46), (T(2.3), .30), (T(2.65), .38), (T(2.85), .38), (T(3.05), .45), (T(3.4), .04),
                            (T(4.9), .04), (T(5.3), .46), (T(5.5), .42), (T(5.75), .20), (T(6.0), .40), (T(6.4), .40), (T(6.95), .46), (T(7.25), .46), (T(7.7), .30), (T(8.0), .38), (T(8.25), .38), (T(8.8), 0.0)])
        both, hands = {"L": 1.0, "R": -1.0}, []
        seg = [(max(self.T0 - 40, self.pick + .3), U - 1.0, new1, new1a), (T(.48), T(1.62), old1, old1a), (T(1.74), T(2.82), new1, new1a), (T(2.98), T(5.47), old1, old1a), (T(5.88), T(7.0), old2, old2a), (T(7.12), T(8.2), new2, new2a)]
        for h, sgn in both.items():
            grips = []
            for a, b, X, A in seg:
                L = pf.nrm(l - (l * A).sum(1, keepdims=True) * A)
                u = pf.nrm(np.array([0, 0, 1.0]) - A * A[:, 2:3] + f * .001)
                low = np.clip(1 - np.abs(A[:, 2:3]) * 1.3, 0, 1)                 # upright: one hand lower than the other
                grips.append((a, b, X + L * sgn * c1["R"] * .90 + A * c1["w2"] * .35 + u * low * (-.10 if sgn > 0 else .10) * c1["R"] * 2))
            hands.append((h, *follow(t, grips)))
        p.crouch(down, .30 + 1.05 * down, np.clip(down / .15, 0, 1), hands=hands)
        for hand_ in hands:
            p.reach(*hand_)
        eyes = pf.track(t, [(U - 1.5, N1), (U - .3, c1["H"]), (T(1.2), c1["H"]), (T(1.6), N1), (T(2.1), c1["H"]), (T(2.9), O1), (T(5.0), D), (T(5.7), c2["H"]), (T(6.6), O2), (T(7.2), N2), (T(7.7), c2["H"])])
        p.look(eyes, pf.ease(t, U - 2.2, U - 1.6) * (1 - .9 * pf.ease(t, T(3.3), T(3.6)) * (1 - pf.ease(t, T(4.7), T(5.0)))) * (1 - .5 * pf.ease(t, Dn, Dn + 1)))
        self.done(p, rig)

        # ---- the gun
        B1, B2 = P1(-.66, .66), P2(.64, .66)
        path = [(self.T0 - 40, home[0] + g * .1, home[1] - e * .85), (U - 5.6, home[0] + g * .1, home[1] - e * .85), (U - 4.4, *turn(g)), (U - 3.2, *turn(-g)), (U - 2.4, *xy(P1(.5, 1.9))), (U - 1.5, *xy(B1)), (T(3.35), *xy(B1)),
                (T(3.95), *xy(P1(.75, 1.55))), (T(4.35), *turn(s1)), (T(5.0), *turn(s2)), (T(5.4), *xy(B2)), (T(8.75), *xy(B2)), (T(9.2), *xy(P2(.75, 1.35))), (Dn + .8, *xy(P2(.85, 1.7))), (Dn + 60, *xy(P2(.85, 1.8)))]
        face = [(self.T0 - 40, -g * math.pi / 2), (U - 1.6, yaw(B1, c1["H"])), (T(3.35), yaw(B1, c1["H"])), (T(5.4), yaw(B2, c2["H"])), (Dn + 60, yaw(B2, c2["H"]))]
        p, rig = self.man(path, face, start=ready)
        f, l = self.body_axes(p)
        nut = lambda c, more: c["H"] + [c["s"] * (c["w2"] - .03 + .20 + more), 0, 0]
        keys, buzz = [], np.zeros(len(t), bool)
        ready = {1: P1(-.34, .62, .52), 2: P2(.34, .62, .52)}
        for c, i, spans in ((c1, 1, ((-.10, .52), (2.82, 3.22))), (c2, 2, ((5.50, 5.90), (8.18, 8.62)))):
            for a, b in spans:
                keys += [(T(a - .38), ready[i]), (T(a - .12), nut(c, .10)), (T(a), nut(c, 0)), (T(b), nut(c, 0)), (T(b + .10), nut(c, .10)), (T(b + .32), ready[i])]
                buzz |= (t > T(a)) & (t < T(b))
        G = pf.track(t, keys)
        d = pf.track(t, [(T(3.9), [-s1, 0, 0]), (T(4.6), [-s2 * .3 - s1 * .3, -e, 0]), (T(5.2), [-s2, 0, 0])])
        w = np.maximum(1 - pf.ease(t, U - 1.5, U - .8), pf.ease(t, T(3.4), T(3.7)) * (1 - pf.ease(t, T(5.0), T(5.35))))
        w = np.maximum(w, pf.ease(t, T(8.75), T(9.1)))
        G = G * (1 - w[:, None]) + (np.c_[p.xy, np.full(len(t), .98)] + f * .36 - l * .02) * w[:, None]
        d = pf.nrm(d * (1 - w[:, None]) + (f + l * .5 + [0, 0, -.25]) * w[:, None] + 1e-6)
        G, d = self.laid(p, G, d, (home[0] + g * .1 - g * .35, home[1] - e * .85, 1.12), (0, .25, -1.0), .07)
        G = G + buzz[:, None] * np.random.default_rng(self.seed).normal(0, .0035, (len(t), 3))
        y_ = pf.nrm(np.cross(self.at([.02, 0, 1.0]), d))
        Rg = np.stack([d, y_, np.cross(d, y_)], -1)
        down = pf.track(t, [(U - 1.5, 0.0), (U - .8, .42), (T(3.3), .42), (T(3.65), .03), (T(5.05), .03), (T(5.4), .42), (T(8.7), .42), (T(9.05), 0.0)])
        X = G + np.einsum("kij,j->ki", Rg, [.03, 0, .065])
        up = pf.ease(t, T(8.95), T(9.2)) * (1 - pf.ease(t, Dn + .5, Dn + 1.0))    # hand up: done
        hi = np.c_[p.xy, np.full(len(t), 1.95)] + f * .15 + l * .32
        hands = (("R", G + np.einsum("kij,j->ki", Rg, [-.105, 0, -.12]), p.hold), ("L", X * (1 - up[:, None]) + hi * up[:, None], p.hold))
        p.crouch(down, .25 + 1.0 * down, np.clip(down / .12, 0, 1), hands=hands)
        for hand_ in hands:
            p.reach(*hand_)
        eyes = pf.track(t, [(T(3.2), c1["H"]), (T(4.2), c2["H"])])
        p.look(eyes, pf.ease(t, U - 2.2, U - 1.6) * (1 - .7 * pf.ease(t, Dn, Dn + 1)))
        self.done(p, rig)
        gun = _obj("lmu_wheel_gun", gun_mesh(), self.coll)
        key_thing(gun, self.fr, G, Rg, self.J)
        # it hangs on a hose from the boom, on a roller that comes along
        k_ = np.hanning(17)[1:-1]
        rx = np.convolve(np.pad(np.clip(G[:, 0] * 1.05, -2.0 if g > 0 else -3.0, 3.0 if g > 0 else 2.0), 7, "edge"), k_ / k_.sum(), "valid")
        ro = bpy.data.objects.new("lmu_roller", None)
        self.coll.objects.link(ro)
        ro.empty_display_size = .05
        key_thing(ro, self.fr, np.stack([rx, np.full(len(t), self.boom_y[end]), np.full(len(t), BOOM - .03)], 1), np.repeat(I3[None], len(t), 0), self.J)
        self.hang(gun, (-.12, 0, -.24), ro, .42, .0125, "lmu_gun_hose", (.72, .60, .02))

        # ---- the wheels: the car's own is gone while it has none on, or a copy
        for c, X, A, Xn, An, x0 in ((c1, old1, old1a, new1, new1a, .66), (c2, old2, old2a, new2, new2a, 6.02)):
            a, b = T(x0), T(x0 + 2.15)
            self.wheel_copy(c, X, A, near(a), "old", a, 1e9)
            self.wheel_copy(c, Xn, An, near(b), "new", -1e9, b)
            for o in c["src"]:
                shown(o, (1 + (a - self.t0) * self.fps, 1 + (b - self.t0) * self.fps), self.n, inside=False)
            f = lambda q: 1 + (q - self.t0) * self.fps
            tyre_look.changed(c["src"], f(b), f(self.Tgo + 1.0), 6.0 * self.fps)


BOOM = 2.95


def paint(objs):
    """The team's two colours, out of the car's livery: (overalls and helmet, stripes). None when the car has no livery picture."""
    P, W = [], []
    for o in objs:
        if o.type != "MESH" or not o.data.uv_layers:
            continue
        for i, sl in enumerate(o.material_slots):
            m = sl.material
            if m is None or not m.node_tree or not re.match(r"(DASHLIVE_)?WCCARBODY", m.name, re.I):
                continue
            im = next((x.image for x in m.node_tree.nodes if x.type == "TEX_IMAGE" and x.image and x.image.colorspace_settings.name != "Non-Color" and not re.search(r"__(ao|normal|rough|metal|orm|mr)|finish", x.image.name, re.I)), None)
            if im is None:
                continue
            me = o.data
            n = len(me.polygons)
            mi, ls, ar = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n, np.float32)
            me.polygons.foreach_get("material_index", mi)
            me.polygons.foreach_get("loop_start", ls)
            me.polygons.foreach_get("area", ar)
            uv = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers[0].data.foreach_get("uv", uv)
            k = mi == i
            if not k.any():
                continue
            c = im.copy()
            c.scale(256, 256)
            px = np.empty(256 * 256 * 4, np.float32)
            c.pixels.foreach_get(px)
            bpy.data.images.remove(c)
            px = px.reshape(256, 256, 4)[..., :3]
            t = (np.mod(uv.reshape(-1, 2)[ls[k]], 1) * 255).astype(int)
            P.append(px[t[:, 1], t[:, 0]])
            W.append(ar[k])
    if not P:
        return None
    P, W = np.concatenate(P), np.concatenate(W)
    W = W / max(1e-9, W.sum())
    hi, lo = P.max(1), P.min(1)
    sat = (hi - lo) / np.maximum(hi, 1e-6)
    r, g, b = P.T
    d = np.maximum(hi - lo, 1e-6)
    h = np.where(hi == r, ((g - b) / d) % 6, np.where(hi == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    lively = (sat > .38) & (hi > .18)
    B = np.floor(h * 14 + .5).astype(int) % 14
    got = sorted(((W[lively & (B == q)].sum(), q) for q in range(14)), reverse=True)

    def of(q):
        k = lively & (B == q)
        c = np.average(P[k], axis=0, weights=W[k] * sat[k] * hi[k] + 1e-9)
        return tuple(np.clip(np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4), .006, .8).tolist())
    black, white = (.014, .014, .016), (.72, .72, .72)
    a, q = got[0]
    a2, q2 = got[1]
    dark = W[(hi < .22)].sum()
    if a > .20 and not (dark > 1.6 * a):
        one = of(q)
        lum = float(np.dot(one, [.3, .6, .1]))
        return one, (of(q2) if a2 > .05 and abs((q - q2 + 7) % 14 - 7) > 1 else white if lum < .30 else black)
    if a > .03:
        return black, of(q)
    return black, (.55, .55, .56)


def hidden(o, n):
    """on which frames something is out of sight already (rims that are swapped for blurred ones at speed)"""
    c = next((c for c in crash._curves(o) if c.data_path == "hide_render"), None)
    return np.full(n, bool(o.hide_render)) if c is None else np.array([c.evaluate(k) > .5 for k in range(1, n + 1)])


def shown(o, span, n, inside=True):
    """visible inside (or outside) the frames of span, and never when it was out of sight anyway"""
    f = np.arange(1, n + 1)
    v = (f >= round(max(-1e8, span[0]))) & (f < round(min(1e8, span[1])))
    h = ~(v if inside else ~v) | hidden(o, n)
    k = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
    o.hide_render = o.hide_viewport = bool(h[0])
    if len(k) > 1:
        for p in ("hide_render", "hide_viewport"):
            ANIMATE[0](o, p, [h[k].astype(float).tolist()], f[k].astype(np.float32), "CONSTANT")


def run(cars, shot, paths, ground, animate, cam, lane=None, rig_at=None, track_objs=(), boxes=None, tv=None):
    """cars: [(root, its objects, car with its health)], everybody in the shot. lane: where cars drive past (lanes()). rig_at(J, side):
    where the track has a fuel tower, in job axes. boxes: {car: its pit box and visits} (car_health.pits)."""
    if os.environ.get("LMU_PIT", "1") == "0" or not os.path.exists(crowd_real.LIB):
        return 0
    ANIMATE[0] = animate
    FPS[0] = float(shot["fps"])
    t0, fps, n = float(shot.get("start_time") or 0), float(shot["fps"]), int(shot["frame_count"])
    t1 = t0 + n / fps
    boxes = boxes or {}
    todo = []
    for (root, objs, car), (P, Q) in zip(cars, paths):
        stops = [x for x in (car.get("health") or {}).get("stops") or [] if x[1] > t0 and x[0] < t1 or len(x) > 4 and x[3] < t1 and x[4] > t0]
        at = boxes.get(int(car.get("id", -1)), {}).get("box")
        at = np.array([at[0], -at[2], at[1]]) if at else None
        if at is None and stops:
            f = np.clip([int((stops[0][0] + 1 - t0) * fps), int((stops[0][1] - .5 - t0) * fps)], 0, n - 1)
            at = P[(f[0] + f[1]) // 2]
        if at is None:
            continue
        near = 0.0 if cam is None else float(np.linalg.norm(cam[::max(1, len(cam) // 60)] - at, axis=1).min())
        todo.append((near, root, objs, car, P, Q, stops, at))
    todo.sort(key=lambda q: q[0])
    if not todo or todo[0][0] > 160:
        return 0
    halls = garages(todo, track_objs, tv, lane)
    done = 0
    for near, root, objs, car, P, Q, stops, at in todo:
        hall = halls.get(id(car))
        if near > 90:
            continue
        put = False
        for stop in stops[:2]:
            f0, f1 = (int(np.clip((q - t0) * fps, 0, n - 1)) for q in (stop[0] + .7, stop[1] - .3))
            here = [f for f in range(f0, f1 + 1) if np.linalg.norm(P[f][:2] - at[:2]) < 1.5] if f1 >= f0 else []
            if here:                                             # it stands there: its own place and direction
                low = here[int(P[here, 2].argmin())]
                p = P[low]
                y = crash.qrot(Q[low], np.array([0, 1.0, 0]))
            else:                                                # not yet, or not any more in this shot
                p = at
                back = lane.back(at[:2]) if lane else None
                if back is None:
                    continue
                y = np.array([*back, 0])
            gz = ground(p[0], p[1], p[2])
            ya = math.atan2(-y[0], y[1])
            J = np.eye(4)
            J[:2, :2] = [[math.cos(ya), -math.sin(ya)], [math.sin(ya), math.cos(ya)]]
            J[:3, 3] = [p[0], p[1], gz]
            pt = np.concatenate([x[1] for x in crash.skin(root, objs)])
            ends = np.percentile(pt[:, 1], .3), np.percentile(pt[:, 1], 99.7)
            W = crash.wheels(root, objs, n)
            if len(W) < 4:
                continue
            g = (hall and float(np.sign((np.linalg.inv(J) @ hall["M"][:, 3])[0]))) or (lane and lane(p[:2], J[:2, 0], J[:2, 1])) or -1.0
            coll = bpy.data.collections.new(f"lmu_pit_{car.get('id')}")
            bpy.context.scene.collection.children.link(coll)
            c = team(objs, car)
            hub = {"F": np.mean([w[1] for w in W.values() if w[1][1] < 0], 0), "R": np.mean([w[1] for w in W.values() if w[1][1] >= 0], 0)}
            half = float(np.percentile(np.abs(pt[:, 0]), 99))
            pt = pt + [0, 0, np.mean([w[2] - w[1][2] for w in W.values()])]          # (standing on its wheels)
            st = Stop(root, objs, car, stop, J, g, t0, fps, n, c, hub, ends, half, pt, coll, rig_at(J, g) if rig_at else None)
            st.PQ = (P, Q)
            if hall and hall["spots"]:
                I = np.linalg.inv(J) @ hall["M"]
                for x, y_, w, sits in hall["spots"]:
                    v = I @ np.array([x, y_, 0, 1.0])
                    st.spots.append((v[0], v[1], w + math.atan2(I[1, 0], I[0, 0]), sits))
                st.gate = tuple((I @ np.array([0, q, 0, 1.0]))[:2] for q in (-.5, .5))
            st.W = W
            up = stop[2][-1]
            st.mend = list(stop[5]) if len(stop) > 5 and os.environ.get("LMU_REPAIR", "1") != "0" else []
            if st.mend and up[1] - up[0] < 15:
                st.mend = []
            st.four = four = up[1] - up[0] > (30 if st.mend else 6)
            if st.mend:
                proto = float(np.percentile(pt[np.abs(pt[:, 0]) < .5][:, 2], 99)) < 1.2 and not re.search(r"gt3|gte", str(car.get("model")), re.I)
                st.wing_gone = bool(((car.get("health") or {}).get("off") or [(0, 0)])[0][1] & 32) or any(b_ & 32 and t0 + f_ / fps < up[0] for f_, b_ in (car.get("health") or {}).get("off") or [])
                st.mend = bodywork.kinds_for(st.mend, proto)
                if four:
                    st.tyres_at = up[1] - 10.4
                if hall and hall["spots"]:
                    s_ = -float(np.sign(np.mean([q[0] for q in hall["spots"][:5]])) or 1.0)       # away from the chairs
                    I = np.linalg.inv(J) @ hall["M"]
                    st.den = (s_, I, float(np.sign((I[:3, :3] @ np.array([s_, 0, 0]))[1])))
                    for j in range(2 * len(st.mend) + 1):        # and where some more wait
                        v = I @ np.array([-s_ * (.35 + .55 * j), 1.45 + .35 * (j % 2), 0, 1.0])
                        st.spots.append((v[0], v[1], math.pi * .98 + math.atan2(I[1, 0], I[0, 0]), False))
            st.booms()
            st.jacks()
            if four:                                             # (they have the chairs: they wait longest)
                for end in "FR":
                    st.pair(end, W)
            st.lance()
            st.fuel()
            st.screen()
            for j, kind in enumerate(st.mend):
                bodywork.change(st, kind, proto, up[0], (st.tyres_at - 1.6) if four else up[1] - .8, 4.5 * j, len(st.mend) > 1)
            put = True
            done += 1
            print(f"pit stop: car {car.get('id')} {stop[1] - stop[0]:.0f} s, " + ("fuel and tyres" if four else "fuel only") + f", garage on its {'left' if g > 0 else 'right'}", flush=True)
        if not put and hall and hall["spots"] and near < 60:
            waiting(hall, objs, car, fps, n)
    return done


def team(objs, car):
    c = paint(objs)
    if c is None:
        c = tuple(np.clip(np.array(car.get("color") or (.1, .1, .12), float) ** 2.2 * .8 + .008, .008, .7)), None
    if c[1] is None:
        l = float(np.dot(c[0], [.3, .6, .1]))
        c = c[0], (.85, .55, .02) if .02 < l < .30 else (.75, .75, .75) if l <= .02 else (.02, .02, .025)
    return c


def waiting(hall, objs, car, fps, n):
    """a crew with nothing to do: on their chairs in front of the screens, some on their feet"""
    rng = np.random.default_rng(int(car.get("id") or 0) + 900)
    c1, c2 = team(objs, car)
    key, M = str(car.get("id")), hall["M"]
    for i, (x, y, w, sits) in enumerate(hall["spots"]):
        rig, body = crowd_real.actor("Construction_Male_03", False, hall["coll"])
        body.data = suit("Construction_Male_03", c1, c2, key)
        put_on(rig, helmet((.72, .62, .02), (.03, .03, .03), "fuel") if i == 6 else helmet(c1, c2, key), hall["coll"])
        C = crowd_real.clips("m", "sit" if sits else "idle")
        crowd_real.play(rig, [(C[rng.integers(len(C))], n / fps + 16)], fps, -rng.uniform(0, 14))
        stand(rig, M, x - (.43 * math.sin(w) if sits else 0), y + (.43 * math.cos(w) if sits else 0), w)


def stand(rig, M, x, y, w):
    v = M @ np.array([x, y, 0, 1.0])
    rig.rotation_mode = "XYZ"
    rig.location, rig.rotation_euler, rig.scale = v[:3].tolist(), (0, 0, w + math.atan2(M[1, 0], M[0, 0])), (1, 1, 1)


def garages(todo, track_objs, tv, lane):
    """opens the shutter by each team's box and fits the nearest ones out (garage.py): {id(car): dict(M, spots, coll)}"""
    import garage
    if os.environ.get("LMU_GARAGE", "1") == "0" or not track_objs:
        return {}
    doors = garage.shutters([o for o in track_objs if not o.hide_render])
    if not doors:
        return {}
    got, used = {}, set()
    for q in todo:
        near, car, at = q[0], q[3], q[7]
        L = sorted((float(np.linalg.norm(d[1][:2] - at[:2])), k) for k, d in doors.items() if k not in used)
        if not L or L[0][0] > 16:
            continue
        used.add(L[0][1])
        got[id(car)] = (near, q, doors[L[0][1]])
    if not got:
        return {}
    fitted = sorted(got.values(), key=lambda q: q[0])[:int(os.environ.get("LMU_GARAGES", "12"))]
    fitted = [q for q in fitted if q[0] < 75]
    walls, props = [], []
    for o in track_objs if fitted else ():
        if o.type != "MESH" or o.hide_render or not 3 < len(o.data.polygons) < 300000 or any(o is d[0] for d in doors.values()):
            continue
        b = np.array([tuple(o.matrix_world @ Vector(c)) for c in o.bound_box])
        if not any((b.min(0)[:2] < q[2][1][:2] + 14).all() and (b.max(0)[:2] > q[2][1][:2] - 14).all() for q in fitted):
            continue
        (props if re.search(r"pitbox_?props|garage_?props", o.name, re.I) else walls).append(o)
    cast = garage.rays(walls) if fitted else None
    out = {}
    rng = np.random.default_rng(77)
    for near, q, d in got.values():
        d[0].hide_render = d[0].hide_viewport = True
    for i, (near, q, d) in enumerate(fitted):
        root, objs, car, at = q[1], q[2], q[3], q[7]
        M = garage.frame(d, at)
        x, y, m = M[:3, 0], M[:3, 1], M[:3, 3]
        up = np.array([0, 0, 1.0])
        L, R = (min(cast(m + y * 4 + up * 1.2, s * x) or 9, 3.16) - .03 for s in (-1, 1))
        deep = min((cast(m + y * .4 + up * 2.2, y) or 0) + .3, 9.4)
        high = min((cast(m + y * 4 + up * 1.2, up) or 1.8) + 1.2, 3.6)
        if L < 1.7 or R < 1.7 or deep < 4.6 or high < 2.4:      # nothing behind that door
            continue
        coll = bpy.data.collections.new(f"lmu_garage_{car.get('id')}")
        bpy.context.scene.collection.children.link(coll)
        garage.tidy(props, M, -L - .1, R + .1, -.2, deep + .2)
        c = team(objs, car)
        key = str(car.get("id"))
        spots = garage.fit(M, L, R, deep - .05, high, c, car.get("number"), driver(car), model_name(car), key, coll, tv or garage.screens({}),
                           wheel_set(root, objs, key), int(car.get("id") or 0) + 3)
        out[id(car)] = dict(M=M, spots=spots, coll=coll)
        if near < 45:
            wide = 1 if R >= L else -1
            X = L if wide > 0 else R
            for x_, y_, w, kinds in ((-wide * (X - .98), rng.uniform(2.6, 4.4), wide * math.pi / 2, ("idle", "talk")), (rng.uniform(-.9, .9), deep - 2.0, math.pi + rng.uniform(-.3, .3), ("idle", "drink")),
                                     (-wide * (X - .95), 1.9, wide * math.pi * .55, ("film",)))[:3 if near < 28 else 2]:
                casual(coll, M, x_, y_, w, kinds, c, key, rng, q)
    print(f"garages: {len(got)} open, {len(out)} fitted out", flush=True)
    return out


SHIRTS = ("Male_Adult_01", "Male_Adult_03", "Male_Adult_05", "Male_Adult_08", "Male_Adult_11", "Male_Adult_14")


def shirt(name, c1, key):
    """somebody's clothes as a team shirt and black trousers. A mesh to share."""
    k = f"lmu_team_{key}_{name}"
    me = bpy.data.meshes.get(k)
    if me:
        return me
    L = crowd_real.library()
    src = L["ob"][name]
    me = src.data.copy()
    me.name = k
    n = len(me.vertices)
    v = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    B = L["ob"]["rig_" + L["people"][name]["g"]].data.bones
    waist = float(B["Bip01 Pelvis"].head_local[2]) + .075
    nm = {g.index: g.name[6:] for g in src.vertex_groups}
    dom = [nm.get(max(x.groups, key=lambda q: q.weight).group, "") if len(x.groups) else "" for x in me.vertices]
    arm = np.array([any(q in d for q in ("Arm", "arm", "Hand", "Finger", "Clavicle")) for d in dom])
    a = me.attributes.new("lmu_waist", "FLOAT", "POINT")
    a.data.foreach_set("value", np.where(arm, .5, v[:, 2] - waist).astype(np.float32))
    for i, m in enumerate(crowd_real._suit(name, c1, f"team_{key}_{name}")):
        if m is None or i >= len(me.materials):
            continue
        me.materials[i] = m
        if m.name.startswith("lmu_suit_") and not m.get("lmu_shirt"):
            m["lmu_shirt"] = 1
            nt = m.node_tree
            bs = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
            top = next((x for x in nt.nodes if x.type == "VECT_MATH" and x.operation == "SCALE"), None)
            if top is None:
                continue
            at, gt, mx = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeMath"), nt.nodes.new("ShaderNodeMix")
            at.attribute_name = "lmu_waist"
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = 0.0
            nt.links.new(at.outputs["Fac"], gt.inputs[0])
            mx.data_type = "RGBA"
            nt.links.new(gt.outputs[0], mx.inputs["Factor"])
            mx.inputs["A"].default_value, mx.inputs["B"].default_value = (.018, .018, .02, 1), (*c1, 1)
            nt.links.new(mx.outputs["Result"], top.inputs[0])
    return me


def casual(coll, M, x, y, w, kinds, c, key, rng, q):
    """team people without helmets"""
    P = crowd_real.library()["people"]
    nm = [k for k in SHIRTS if k in P] or [k for k in P if k.startswith("Male_Adult")]
    nm = nm[int(rng.integers(len(nm)))]
    rig, body = crowd_real.actor(nm, False, coll)
    body.data = shirt(nm, c[0], key)
    C = crowd_real.clips(P[nm]["g"], *kinds) or crowd_real.clips(P[nm]["g"], "idle")
    crowd_real.play(rig, [(C[int(rng.integers(len(C)))], 600)], FPS[0], -float(rng.uniform(0, 14)))
    stand(rig, M, x, y, w)


FPS = [30.0]


def driver(car):
    return re.sub(r"#\d+$", "", str(car.get("name") or "")).strip()


def model_name(car):
    v = re.search(r"Vehicles/([^/]+)/", str(car.get("model") or ""))
    v = re.sub(r"\s+", " ", re.sub(r"_?(19|20)\d\d$", "", v[1]).replace("_", " ")).strip() if v else ""
    return re.sub(r"(?<=[a-z0-9])(?=GT3|Evo|LMGT3|RSR)", " ", v)


def wheel_set(root, objs, key):
    """the car's own wheels as things to stack: [collection of a front one, of a rear one], on new tyres, outside at -x"""
    out = []
    W = crash.wheels(root, objs, 1)
    for tag, (tyre, _h, _R, _rim, L) in W.items():
        if tyre is None or crash.in_car(tyre, root)[0, 3] > 0:  # (the right side's)
            continue
        c = bpy.data.collections.new(f"lmu_wheel_{key}_{tag}")
        mid = crash.hub_track(tyre, root, 1)[0]
        for o in L:
            q, yes, no = o, False, False
            while q and q != root:
                yes |= bool(re.search(r"tire|tyre|rim|wheel", q.name, re.I))
                no |= bool(NOT_WHEEL.search(q.name))
                q = q.parent
            if not yes or no or re.search("blur", o.name, re.I):
                continue
            m = crash.at_frame(o, root, 0)
            m[:3, 3] -= mid
            q = o.copy()
            c.objects.link(q)
            q.animation_data_clear()
            q.hide_render = q.hide_viewport = False
            for md in list(q.modifiers):
                if md.name.startswith("lmu_soft"):
                    q.modifiers.remove(md)
            q.parent = None
            q.delta_location, q.delta_rotation_quaternion, q.delta_scale = (0, 0, 0), (1, 0, 0, 0), (1, 1, 1)
            q.matrix_basis = Matrix(m.tolist())
            tyre_look.frozen(q, 1.0, 0.0)
        if len(c.objects):
            out.append(c)
    return out


def lanes(shot):
    """tells on which side of a pit box the cars drive past, out of the whole replay"""
    import json, subprocess
    got = {}

    def load():
        exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "target", "release", "vcrdump")
        tmp = os.path.join(shot["out_dir"], "positions_pit.bin")
        try:
            subprocess.run([exe, shot["replay_path"], "--positions", tmp, "8"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=True)
            with open(tmp, "rb") as fh:
                h = json.loads(fh.readline())
                A = np.frombuffer(fh.read(), "<f4").reshape(len(h["cars"]), h["n"], 3)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        B = np.stack([A[..., 0], -A[..., 2]], -1)
        S = np.zeros(B.shape[:2], np.float32)
        S[:, 1:-1] = np.linalg.norm(B[:, 2:] - B[:, :-2], axis=-1) * h["hz"] / 2
        ok = (S > 8) & (S < 30)
        V = np.zeros_like(B)
        V[:, 1:-1] = B[:, 2:] - B[:, :-2]
        got["B"], got["V"] = B[ok].astype(float), V[ok].astype(float)

    def ready():
        try:
            if "B" not in got:
                load()
        except Exception as e:  # noqa: BLE001
            print(f"pit stop: which side the garage is on: {type(e).__name__} {e}", flush=True)
            got["B"] = got["V"] = np.zeros((0, 2))

    def back(p):
        """against the way cars go past this place"""
        ready()
        k = np.linalg.norm(got["B"] - p, axis=1) < 7
        if k.sum() < 3:
            return None
        v = -np.median(got["V"][k], axis=0)
        return v / max(1e-6, np.linalg.norm(v))

    def lane(p, x, y):
        ready()
        D = got["B"] - p
        al, la = D @ y, D @ x
        la = la[(np.abs(al) < 5) & (np.abs(la) > 2.0) & (np.abs(la) < 14)]
        return None if len(la) < 5 else -1.0 if np.median(la) > 0 else 1.0
    lane.back = back
    return lane


def towers(track_objs):
    """the track's own fuel towers"""
    P = []
    for o in track_objs:
        if o.type == "MESH" and re.search(r"fuel.?(rig|tower)", o.name, re.I) and len(o.data.vertices):
            v = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", v)
            M = np.array(o.matrix_world)
            P.append(v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
    P = np.concatenate(P) if P else np.zeros((0, 3))

    def at(J, g):
        q = (P - J[:3, 3]) @ J[:3, :3]
        q[:, 0] *= g
        q = q[(q[:, 0] > 2.2) & (q[:, 0] < 9.5) & (np.abs(q[:, 1] - .5) < 5.6) & (q[:, 2] > -.5) & (q[:, 2] < 4)]
        if len(q) < 20:
            return None
        c = np.median(q[np.abs(q[:, 1] - q[np.argmin(np.abs(q[:, 1] - 1.0)), 1]) < .8], 0)          # the nearest one
        n_ = q[np.linalg.norm(q[:, :2] - c[:2], axis=1) < 1.0]
        b = n_[(n_[:, 2] > 1.2) & (n_[:, 2] < 2.3)]
        z = 1.75 if len(b) else float(np.percentile(n_[:, 2], 60))
        x = float(np.percentile((b if len(b) else n_)[:, 0], 5))
        return np.array([g * x, c[1], z])
    return at
