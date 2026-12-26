"""A pit stop, timed by the replay: it knows when a car stands in its box, when it goes up on its air jacks and when it's dropped
(car_health: stops).  Done the way WEC crews do it: a fueller and a man with an extinguisher, someone at the windscreen, one on the
air lance, and for the tyres two pairs (a gun and a pair of hands), one at each end of the car, who do the far wheel first and then
run round to the near one.  Their guns hang on yellow hoses from booms over the car.   LMU_PIT=0 leaves them out.
Job axes: the car's, standing still on flat ground: x across, y backwards, z up from the road."""
import math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import types
import bodywork, crash, crowd_real, dress, jack, push, sides, space, strip, suspension, tyre_look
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


def around(path, discs, held=(), r=.57):
    """The same way, but round the wheels that lie there: discs [(x, y, from, to)]"""
    T = np.array([q[0] for q in path], float)
    a, b = max(T[0], min(T[1:].min() if len(T) > 1 else T[0], T[-1]) - 1.0), T[-1]
    if not discs or len(path) < 2:
        return path
    b = min(b, a + 400.0)
    u = np.arange(a, b + .05, .1)
    x = np.stack([np.interp(u, T, [q[k] for q in path]) for k in (1, 2)], 1)
    free = np.ones(len(u), bool)
    for h0, h1 in held:
        free &= ~((u > h0) & (u < h1))
    y = x.copy()
    k = np.hanning(9)[1:-1]
    k /= k.sum()
    hit = False
    for _ in range(5):
        for cx, cy, t0, t1 in discs:
            d = y - [cx, cy]
            D = np.linalg.norm(d, axis=1)
            on = (D < r) & (u > t0 - .2) & (u < t1 + .2) & free
            if not on.any():
                continue
            hit = True
            v = np.gradient(y, axis=0)
            side = np.stack([-v[:, 1], v[:, 0]], 1)
            i = np.flatnonzero(on)
            for run in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1):       # one side for the whole of it
                m = run[int(np.argmin(D[run]))]
                w = d[m] if D[m] > .06 else side[m] / max(1e-6, np.linalg.norm(side[m]))
                w = w / max(1e-6, np.linalg.norm(w))
                q = d[run] + np.outer(np.maximum(0, .22 - D[run]), w)
                y[run] = np.array([cx, cy]) + q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6) * r
        o = y - x
        o = np.stack([np.convolve(np.pad(o[:, j], 3, "edge"), k, "valid") for j in (0, 1)], 1)
        y = x + o * free[:, None]
    if not hit:
        return path
    return [q for q in path if q[0] < a - 1e-6] + [(float(p), float(q[0]), float(q[1])) for p, q in zip(u, y)] + [q for q in path if q[0] > b + 1e-6]


def follow(t, segs, fade=.28):
    """What a hand holds on to: segs [(from, to, K x 3, which way the palm looks, which way the fingers go (or None), how far they
    close)], going from one to the next. Returns what Performer.work wants to know about that hand."""
    K = len(t)
    segs = sorted(segs, key=lambda q: q[0])
    V = lambda v: np.broadcast_to(np.asarray(v, float), (K, 3)).astype(float)
    firm, shut = np.zeros(K), np.zeros(K)
    for q in segs:
        a, b = q[:2]
        firm = np.maximum(firm, pf.ease(t, a - fade, a) * (1 - pf.ease(t, b, b + fade)))
        shut = np.maximum(shut, pf.ease(t, a - .05, a + .09) * (1 - pf.ease(t, b - .07, b + .06)))
    X, palm, point, grip = V(segs[0][2]), V(segs[0][3]), V(segs[0][4]), np.full(K, float(segs[0][5]))
    for (_a0, b0, *_p), (a1, _b1, P, m, d, g) in zip(segs[:-1], segs[1:]):      # there when it's time for the next one, and it lets go early if that's soon
        near = a1 - b0 < 1.1
        u = pf.ease(t, min(b0 - .02, a1 - .40) if near else (a1 + b0) / 2 - .3, a1 if near else (a1 + b0) / 2 + .3)
        U = u[:, None]
        X, palm, point, grip = X * (1 - U) + V(P) * U, palm * (1 - U) + V(m) * U, point * (1 - U) + V(d) * U, grip * (1 - u) + g * u
        if near:                                                 # it doesn't let the arm drop in between
            firm = np.maximum(firm, ((t > b0) & (t < a1)) * 1.0)
    return dict(X=X, w=firm, palm=pf.nrm(palm + 1e-6), point=pf.nrm(point + 1e-6), grip=grip, shut=shut)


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
    if dress.there():
        return dress.overalls(key, k, c1, _mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0))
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


def lid_for(car, fuel, c1, c2, key):
    """What he has on his head, as in the pit lane: plain black for the mechanics, white (some teams: yellow) for those at the fuel, so
    that everybody sees who's who; Ferrari's mechanics wear red.   LMU_CREW_HELMETS=team: painted like the drivers' instead"""
    m = str((car or {}).get("model") or "")
    if fuel:
        return helmet(*(((.78, .60, .02), (.03, .03, .03), "fuel_y") if re.search(r"9x8|peugeot|499p|ferrari", m, re.I) else ((.80, .80, .79), (.03, .03, .03), "fuel_w")))
    if os.environ.get("LMU_CREW_HELMETS") == "team":
        return helmet(c1, c2, key)
    return helmet((.42, .010, .012), (.60, .42, .02), "mech_r") if re.search(r"499p|ferrari", m, re.I) else helmet((.014, .014, .015), (.03, .03, .03), "mech")


def helmet(c1, c2, key):
    k = f"lmu_helmet_{key}"
    me = bpy.data.meshes.get(k)
    if me:
        return me
    if dress.there():
        return dress.helmet(key, k, c1, _mat("lmu_visor", (.01, .01, .012), .06), str(key).startswith(("fuel", "mech")), str(key) == "mech")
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
    o.matrix_basis = (b.matrix_local @ Matrix.Translation((0, b.length, 0))).inverted() @ (Matrix.Translation((0, -.010, 1.605)) @ Matrix.Scale(1.04, 4) if dress.there() else Matrix.Translation(HELM_C.tolist()))
    return o


class Stop:
    def __init__(self, root, objs, car, stop, J, g, t0, fps, n, colour, hubs, ends, half, skin, coll, rig_at=None):
        self.root, self.objs, self.car, self.J, self.g = root, objs, car, J, g
        self.T0, self.Tgo, self.ups = stop[0], stop[1], stop[2]
        self.turn = None                                         # (how it's turned before it goes: run)
        self.t0, self.fps, self.n = t0, fps, n
        self.t = np.arange(t0 - .15, t0 + n / fps + .15, 1 / RATE)
        self.fr = 1 + (self.t - t0) * fps
        self.colour, self.hubs, self.ends, self.half, self.skin, self.coll, self.rig_at = colour, hubs, ends, half, skin, coll, rig_at
        self.seed = int(car.get("id") or 0) * 31
        self.colour, self.second = colour
        l = float(np.dot(self.colour, [.3, .6, .1]))
        if self.second is None:
            self.second = (.85, .55, .02) if .02 < l < .30 else (.75, .75, .75) if l <= .02 else (.02, .02, .025)
        self.wear = np.array(self.colour, float)                 # a black car with a colour on it: they wear that colour, not black
        b_ = np.array(self.second, float)
        if self.wear.max() < .06 and np.ptp(b_) > .5 * b_.max() > .02:
            self.wear = b_ * (.17 / b_.max())
        self.wear = tuple(self.wear.tolist())
        self.key = str(car.get("id"))
        self.enter = stop[3] if len(stop) > 3 else self.T0 - 12
        self.enter = min(self.enter, self.T0 - 9)
        self.spots, self.gate, self.k = [], None, 0
        self.discs = []                                          # wheels that lie on the ground: (x, y, from, to)
        self.trip = None                                         # it's pushed into the garage meanwhile (push.py)
        self.log = dict(tracks=[], off=None, i=0)                # where everybody goes, and how far out of each other's way (space.py)
        self.cuts = {}                                           # what was cut off the car
        self.mended = {}                                         # what stayed on it and is straightened out: {object: [(when, where, how it looks then)]}
        self.wall, self.wall_h = None, .9                         # how far the pit wall is, where there's no garage
        self.mend, self.den, self.wing_gone = [], None, False      # what else is changed (bodywork.py), where the old one goes, no rear wing on
        self.tyres_at = self.ups[-1][0]                          # when the wheels are done

    def man(self, path, face, yellow=False, start=None, until=None, held=(), band=True, coat=None, free=False):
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
            if self.den is not None:                             # past what lies there, or stands there
                side = -self.den[2] * float(np.clip(-side * self.den[2], 1.62 if self.trip else .35, 2.1))
            into = np.array(inn, float) - np.array(out, float)
            into = into / max(1e-6, np.linalg.norm(into))
            outside = (np.array([sx, sy]) - out) @ into < .3     # he waits beside the door
            P = np.array([(sx, sy), (inn[0], inn[1] + side), (out[0], out[1] + side), w] if not outside else [(sx, sy), w])
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            come = min(up + L[-1] / (3.5 if start is not None else 2.2), first - .15)      # (called out in the middle of it: he runs)
            up = min(up, come - L[-1] / 4.0)
            go = min(go, up - 2.1) if sits else go
            there = [(up + (come - up) * l / L[-1], *at(q)) for l, q in zip(L, P)]
            path = [(-1e6, sx, sy)] + there + [(first, *w)] + path
            face = [(-1e6, syaw), (up, syaw), (come, face[0][1])] + [q for q in face[1:] if q[0] > come]
            self.pick = come + .1
            home = self.Tgo + 2.4 + .5 * k if until is None else until        # back in, when it has gone
            back_ = 1.35 if until is None else 3.1
            T = np.array([q[0] for q in path])
            last = np.array([np.interp(home, T, [q[j] for q in path]) for j in (1, 2)])
            P = np.array([last, (out[0], out[1] + side), (inn[0], inn[1] + side), (sx, sy)])
            if (last - out) @ into > .8:                         # he's in the garage already: along the door, round what lies there
                P[1] = last - into * ((last - out) @ into - .75)
            if outside:
                P = np.array([last, (sx, sy)])
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            path = [q for q in path if q[0] < home] + [(home + l / back_, *at(q)) for l, q in zip(L, P)]
            end = home + L[-1] / back_
            path.append((end + 1e6, sx, sy))
            face = [q for q in face if q[0] < home] + [(home, face[-1][1]), (end, syaw), (end + 1e6, syaw)]
            self.drop = home - 1.25
            seats = ((-1e6, go), (end + 3.0, 1e7)) if sits else ()
        if self.wall:                                            # nobody goes through that
            lim = self.wall - .40
            path = [(q[0], self.g * min(q[1] * self.g, lim), q[2]) for q in path]
            if len(path) > 2 and path[-1][1] * self.g > lim - .25 and path[-1][0] > self.Tgo:           # (where they stand when they're done: not lined up like soldiers)
                r_ = np.random.default_rng(self.seed * 7 + 3)
                dx, dy = float(r_.uniform(0, .62)), float(r_.uniform(-.22, .22))
                i_ = len(path) - 1
                while i_ > 0 and path[i_ - 1][1:] == path[-1][1:]:
                    i_ -= 1
                path = path[:i_] + [(q[0], q[1] - self.g * dx, q[2] + dy) for q in path[i_:]]
                turn_ = float(r_.uniform(-.55, .55))
                face = [q for q in face if q[0] < path[i_][0]] + [(path[i_][0] - .3, face[-1][1]), (path[i_][0] + .7, face[-1][1] + turn_)]
                face.sort(key=lambda q: q[0])
        path = path if free else around(path, self.discs, held)
        if free:                                                 # (he's on the car: nobody he has to make room for)
            pass
        elif DRY[0]:
            self.log["tracks"].append(dict(path=path, held=held, J=self.J))
        elif self.log["off"]:
            i, self.log["i"] = self.log["i"], self.log["i"] + 1
            if i in self.log.get("room", {}):
                path, face = space.room_for(path, face, self.log["room"][i])
            path = space.moved(path, self.log["off"][i]) if i < len(self.log["off"]) else path
        p = pf.Performer(self.t, path, face, seed=self.seed, seats=seats, held=held)
        p.hold = pf.ease(self.t, self.pick, self.pick + .7) * (1 - pf.ease(self.t, self.drop, self.drop + .6))
        if DRY[0]:
            return p, None
        rig, body = crowd_real.actor("Construction_Male_03", False, self.coll)
        body.data = suit("Construction_Male_03", coat or self.wear, self.second, f"{self.key}_lead" if coat else self.key)
        if dress.there():
            dress.put(body)
            dress.arms(body, rig)
        body["lmu_band"] = float(band and not yellow)
        put_on(rig, lid_for(self.car, yellow, self.colour, self.second, self.key), self.coll)
        return p, rig

    def stoop(self, p):
        """he bends down for what lies there, and puts it down again: 0..1"""
        if not len(self.spots):
            return np.zeros(len(self.t))
        e = pf.ease
        return np.maximum(e(self.t, self.pick - .50, self.pick - .04) * (1 - e(self.t, self.pick + .12, self.pick + .75)),
                          e(self.t, self.drop - .10, self.drop + .52) * (1 - e(self.t, self.drop + .68, self.drop + 1.20)))

    def laid(self, p, X, D, place, way, floor, flat_=False):
        """a tool X (it points along D) lies at `place` until he picks it up, and on the ground where he puts it down afterwards"""
        if not len(self.spots):
            return X, D
        i = int(np.clip(np.searchsorted(self.t, self.drop), 0, len(self.t) - 1))
        after = X[i] * [1, 1, 0] + [0, 0, floor]
        if flat_:                                                # (a bit in front of his feet)
            f, _l = self.body_axes(p)
            after = np.r_[p.xy[i], floor] + f[i] * .48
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

    def heard(self, kind, a, b, x):
        """something that makes a noise at that place (job axes) from a to b (s)"""
        if not DRY[0]:
            w = self.J[:3, :3] @ np.asarray(x, float) + self.J[:3, 3]
            HEARD.append([kind, round(float(a), 3), round(float(b), 3), *[round(float(v), 2) for v in w], self.key])

    def jacks(self):
        """the car's own legs: out while it's up"""
        t = self.t
        up = np.zeros(len(t))
        for a, b in (self.lifts if self.turn else self.ups) if not self.trip else self.ups[:-1] + [(self.ups[-1][0], self.trip["p0"] - .45), (self.trip["q1"] + .15, self.ups[-1][1])]:
            if b - a > .5:
                self.heard("up", a - .12, a + .45, (0, self.ends[1] - .2, .4))
                self.heard("down" if not (self.trip and abs(b - self.trip["p0"]) < 1) else "eased", b - .02, b + .6, (0, 0, .3))
            up = np.maximum(up, pf.ease(t, a - .12, a + .05) * (1 - pf.ease(t, b - .02, b + .25)))
        k, m = _mat("lmu_gun_steel", (.55, .55, .57), .28, 1.0), _mat("lmu_gun_black", (.02, .02, .022), .45)
        parts = []
        for x in (-1, 1):
            for y in (self.hubs["F"][1] + .62, self.hubs["R"][1] - .55):
                parts += [((x * .42, y, .008), (x * .42, y, .26), .021, .021, k), ((x * .42, y, 0), (x * .42, y, .012), .042, .042, m)]
        o = _obj("lmu_air_jacks", _tubes("lmu_air_jacks", parts, 14), self.coll)
        c_, a_ = self.turning(t)
        key_thing(o, self.fr, np.c_[c_, .13 * (1 - up)], pf.rz(a_), self.J)
        shown(o, (1 + (self.T0 - self.t0) * self.fps, 1 + (self.Tgo - .1 - self.t0) * self.fps), self.n)
        if self.trip:
            f = lambda x: 1 + (x - self.t0) * self.fps
            shown(o, (f(self.trip["p0"] - .1), f(self.trip["q1"] + .1)), self.n, inside=False)

    def turning(self, x):
        """at the times x: where its middle is and how far it's turned, in the box's axes"""
        x = np.asarray(x, float)
        if not self.turn:
            return np.zeros((len(x), 2)), np.zeros(len(x))
        k = jack.ease(x, self.turn["a"], self.turn["b"])
        k = k * (.55 + .45 * k)
        return np.outer(k, self.turn["d"]), self.turn["an"] * k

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
        far = (g * 4.6, 2.55) if not self.trip else (g * 1.6, ye + 2.4)          # (not where the car goes)
        if self.wall:                                            # (between the car and the wall: past where the new tail waits)
            far = (g * (self.wall - .45), 2.42)
            wait = (g * 1.55, ye + .45)
        path = [(self.T0 - 30, *wait), (self.T0 - .9, *wait), (self.T0 + .25, *spot)]
        away = bool(self.turn and aside and aside[-1])           # (it stays up by itself till it goes: he isn't needed again)
        for (a, b), q in zip(self.ups, aside):
            if q:
                path += [(a + .7, *spot), (a + 2.6, *far)] + ([(b - 4.4, *far), (b - 2.2, *spot)] if not (away and b == last) else [])
        p, rig = self.man(path + ([(last + 60, *far)] if away else [(last + .15, *spot), (last + 1.3, g * 2.5, ye + (.8 if not self.wall else -.2)), (last + 60, g * 2.6, ye + (.8 if not self.wall else -.2))] if not self.turn else [(last + .15, *spot), (last + 1.1, g * 1.9, ye + 1.35), (last + 60, g * 1.9, ye + 1.35)]),
                          [(self.T0 - 30, yaw), (last + 60, yaw)])
        plugged = np.zeros(len(t))
        off = np.maximum(1 - pf.ease(t, self.T0 - .8, self.T0 + .1), pf.ease(t, last + .2, last + 1.0))
        for (a, b), q in zip(self.ups, aside):
            w = pf.ease(t, a - .42, a - .08) * (1 - pf.ease(t, b, b + .3))
            if q:
                again = not (away and b == last)
                w = w * np.maximum(1 - pf.ease(t, a + .35, a + .65), pf.ease(t, b - 1.5, b - 1.1) * again)
                off = np.maximum(off, pf.ease(t, a + .6, a + 1.2) * (1 - pf.ease(t, b - 2.6, b - 1.9) * again))
            plugged = np.maximum(plugged, w)
        f, l = self.body_axes(p)
        X = sock + (1 - plugged[:, None]) * (way * .30 + [0, 0, .08])
        X = X * (1 - off[:, None]) + (np.c_[p.xy, np.full(len(t), .82)] + f * .55) * off[:, None]
        d = pf.nrm(way * (1 - off[:, None]) + (-f + [0, 0, .35]) * off[:, None])            # (the lance's own +y)
        X, d = self.laid(p, X, d, (g * 2.3, ye + 1.15, .03), (g, .15, 0), .03)
        R = pf.frame(d, self.at([.02, .05, 1.0]))[:, :, [1, 2, 0]]
        w = np.maximum(plugged, .45 * (1 - off))
        f, l = self.body_axes(p)
        across = pf.nrm(np.cross(d, self.at([0, 0, 1.0])) + 1e-6)
        across = across * np.sign((across * f).sum(1, keepdims=True) + 1e-6)
        p.work(.27, .72, w, [dict(s="L", X=X + d * .16 - [0, 0, .02], w=p.hold, palm=self.at([0, 0, 1.0]), point=across, grip=.95),
                             dict(s="R", X=X + d * .46 + [0, 0, .02], w=p.hold, palm=self.at([0, 0, -1.0]), point=across, grip=.95)])
        p.look(self.at(sock), .8 * (1 - off))
        self.done(p, rig)
        o = _obj("lmu_air_lance", lance_mesh(), self.coll)
        key_thing(o, self.fr, X, R, self.J)
        self.hang(o, (0, .58, 0), (g * 5.6, ye + 1.0, .02) if not self.wall else (g * (self.wall + .06), ye + .9, self.wall_h + .02), .45, .011, "lmu_air_hose", (.02, .02, .022))

    def fuel(self):
        t, g = self.t, self.g
        a = self.T0 + 1.5
        if self.trip:
            b = self.ups[-1][0] - 1.0
        elif self.mend:                                          # it goes in while they work at the front
            b = min(a + 38, self.tyres_at - 1.7 if self.four else self.Tgo - (1.9 if not self.turn else 4.2))
        else:
            b = self.tyres_at - (5.2 if self.four else 1.9)
            if b - a < 3:
                b = self.tyres_at - .9
        if b - a < 3:
            return
        self.fuel_t = (a, b)
        self.heard("couple", a, a + .2, (g * self.half, self.hubs["R"][1] - .62, .9))
        self.heard("uncouple", b, b + .3, (g * self.half, self.hubs["R"][1] - .62, .9))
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
        side = lambda s: (1 if s == "L" else -1) * (-g)          # (its left is towards -g y)
        p.work(.10, .50, near, [dict(s=s, X=X + np.array([g * .06, side(s) * .13, .03]), w=p.hold, palm=self.at([0, -side(s), 0]), point=self.at([-g, 0, -.25]), grip=.85) for s in "LR"])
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
        self.fireman(a, b, y)

    def standby(self):
        """no fuel this time: the two from the tower stand there all the same"""
        g, y = self.g, self.hubs["R"][1] - .62
        a, b = self.T0 + 1.5, self.Tgo - 1.5
        if b - a < 3:
            return
        x = g * (3.05 if not self.wall else max(2.2, self.wall - .75))
        p, rig = self.man([(self.T0 - 30, x, y + .1), (b + 90, x, y + .1)], [(self.T0 - 30, -g * math.pi / 2), (b + 90, -g * math.pi / 2)], True)
        p.look(pf.track(self.t, [(a, np.array([0, y - 1.0, .8])), (a + .45 * (b - a), np.array([0, self.ends[0] + .8, .7])), (b, np.array([0, y, .8]))]), .7)
        self.done(p, rig)
        self.fireman(a, b, y, x)

    def fireman(self, a, b, y, x=None):
        """the one with the extinguisher"""
        t, g = self.t, self.g
        port = np.array([g * (self.half - .02), y, .90])
        r = _mat("lmu_gun_red", (.45, .02, .02), .4)
        spot = (g * 2.55 if x is None else x, y + 1.45)
        p, rig = self.man([(self.T0 - 30, g * 3.5, y + 1.7), (a - 2.4, g * 3.5, y + 1.7), (a - .8, *spot), (b + .4, *spot), (b + 1.8, g * 3.6, y + 1.7), (b + 90, g * 3.6, y + 1.7)],
                          [(self.T0 - 30, -g * 1.2), (b + 90, -g * 1.2)], True, until=b + 2.0 if self.mend else None)
        f, l = self.body_axes(p)
        X = np.c_[p.xy, np.full(len(t), .62)] + f * .27
        X, _d = self.laid(p, X, f, (g * 3.55, y + 1.3, 0), (0, 1, 0), 0.0)
        p.reach("R", X + np.array([0, 0, .42]) - l * .03, p.hold, grip=.8)
        p.reach("L", X + f * .16 + l * .08 + np.array([0, 0, .46]), p.hold, grip=.8)
        p.look(self.at(port), .8)
        self.done(p, rig)
        k = _mat("lmu_gun_black", (.02, .02, .022), .45)
        o = _obj("lmu_extinguisher", _tubes("lmu_extinguisher", [((0, 0, 0), (0, 0, .36), .075, .075, r), ((0, 0, .36), (0, 0, .40), .075, .03, r), ((0, 0, .40), (0, 0, .46), .018, .018, k), ((-.07, 0, .46), (.07, 0, .48), .011, .011, k)], 20), self.coll)
        key_thing(o, self.fr, X, pf.rz(p.yaw), self.J)

    def board(self):
        """The one with the stop board on its pole: he stands off to the side and holds it low in front of the car, shows the driver where to
        stop, keeps it there while they work, checks that nothing comes along the lane, and lifts it when he's good to go. Only while the nose
        is off and on again he's in the way: he lifts the pole, steps out into the lane, and comes back to hold it down as before."""
        t, g, y0 = self.t, self.g, self.ends[0]
        T0, Tgo = self.T0, self.Tgo
        T_ = self.when.get("nose") if not self.trip else None
        busy = (self.trip["p0"] - 1.0, self.trip["q1"] + .5) if self.trip else (T_["up"][0] - .75, T_["end"] + .4) if T_ else None
        if busy and Tgo - busy[1] < 2.2:
            busy = (busy[0], Tgo + 1.5)
        s0 = -g if busy else g
        spot, aside = (lambda s: (s * 1.86, y0 - 1.55)), (-g * 2.80, y0 - 2.45)
        w_ = self.wall
        wait = (g * 3.2, y0 - 2.6) if not w_ else (g * (w_ - .75), y0 - (3.75 if "nose" in self.mend else 2.0))
        end_ = (g * (3.0 if not w_ else w_ - .55), y0 - 1.75)
        path = [(T0 - 30, *wait), (T0 - 5.6, *wait), (T0 - 3.4, *spot(s0))]
        eyes = [(T0 - 6, np.array([-g * 2.0, 9.0, .6])), (T0 - 2.0, np.array([0, y0 + 3, .6])), (T0 + 1.0, np.array([0, y0 + 1.2, .8]))]
        if busy:
            b0, b1 = busy
            path += [(b0, *spot(s0)), (b0 + .85, *aside), (b1, *aside)] + ([(b1 + 1.7, *spot(g))] if b1 < Tgo else [])
            eyes += [(b0, np.array([0, y0 - .3, .6])), (b1, np.array([0, y0 - .3, .6]))]
        if not busy or busy[1] < Tgo:
            path += [(Tgo - .30, *spot(g)), (Tgo + .60, g * 2.35, y0 - 1.65), (Tgo + 2.2, *end_)]
        eyes += [(Tgo - 5.0, np.array([0, y0 + 1.2, .8])), (Tgo - 3.6, np.array([-g * 3.0, 14.0, .8])), (Tgo - 2.4, np.array([-g * 3.0, 14.0, .8])), (Tgo - 1.8, np.array([0, y0 + 1.2, .8])), (Tgo + .8, np.array([-g * 1.5, y0 - 4.0, .7])), (Tgo + 4, np.array([-g * 2.5, y0 - 16.0, .7]))]
        eyes = [q for i, q in enumerate(eyes) if i == 0 or q[0] > eyes[i - 1][0]]
        yaw = lambda a, b: math.atan2(b[0] - a[0], -(b[1] - a[1]))
        car = (0.0, y0 + .4)
        face = [(T0 - 30, yaw(wait, car)), (T0 - 3.4, yaw(spot(s0), car))]
        if busy:
            face += [(busy[0], yaw(spot(s0), car)), (busy[0] + .85, yaw(aside, car)), (busy[1], yaw(aside, car))] + ([(busy[1] + 1.7, yaw(spot(g), car))] if busy[1] < Tgo else [])
        face += [(max(Tgo - .3, face[-1][0] + .1), face[-1][1])]
        out = [face[0]]
        for q, a in face[1:]:
            out.append((q, out[-1][1] + math.remainder(a - out[-1][1], 2 * math.pi)))
        c_ = np.array(self.wear, float)                          # (whoever stops the car is dressed differently from the rest)
        lead = (.10, .008, .018) if c_[0] > 1.6 * max(c_[1:]) else tuple((c_ * 1.25).tolist()) if c_[2] > 1.25 * c_[0] else tuple((c_ * .45 + .01).tolist())
        if c_[2] > 1.25 * c_[0]:                                 # (Alpine's: blue, with red trousers)
            dress.LEGS[f"{self.key}_lead"] = (.40, .010, .016)
        p, rig = self.man(path, out + [(Tgo + 90, out[-1][1])], until=Tgo + 2.3, band=False, coat=lead)
        f, l = self.body_axes(p)
        side = np.sign(p.xy[:, :1] + 1e-6)
        up1 = 1 - pf.ease(t, Tgo - .72, Tgo - .30)               # good to go: up with it
        if busy:                                                 # in front of the car, but for while the nose is off
            down_ = pf.ease(t, T0 - 3.6, T0 - 2.6) * (1 - pf.ease(t, busy[0] - .55, busy[0] - .05))
            if busy[1] < Tgo:
                down_ = np.maximum(down_, pf.ease(t, busy[1] + 1.45, busy[1] + 2.15) * up1)
        else:
            down_ = pf.ease(t, T0 - 3.6, T0 - 2.6) * up1
        wave = np.exp(-((t - T0 + 1.7) / .95) ** 4)
        z = 1.02 + wave * .13 * np.sin(2 * math.pi * 1.7 * t) - .16 * pf.ease(t, T0 - .5, T0 - .1) * (1 - pf.ease(t, T0 + .8, T0 + 2.0)) + .012 * np.sin(t * 1.1)
        B = np.stack([.12 * side[:, 0] + .03 * np.sin(t * .8), np.full(len(t), y0 - 1.62), z], 1)
        hold = np.c_[p.xy, 1.04 + .26 * np.exp(-((t - Tgo - .15) / .70) ** 4)] + f * .30 - l * .10
        up_ = pf.nrm(np.stack([.10 * np.sin(t * .7) + 0 * t, 0 * t + .06, 1 + 0 * t], 1))
        k = down_[:, None]
        d = pf.nrm(pf.nrm(B - hold) * k + up_ * (1 - k) + f * (k * (1 - k)) * .8)
        X = hold + d * -.25 * (1 - k) + l * .06 * (1 - k)
        n = np.tile([0.0, -float(s0), 0.0], (len(t), 1))         # it looks to the driver, and the word's the right way up while the pole's level
        n = pf.nrm(n - (n * d).sum(1, keepdims=True) * d)
        if busy and busy[1] < Tgo:                               # (on the other side the pole points the other way: he turns it in his hands)
            q_ = math.pi * pf.ease(t, busy[0] + 1.0, busy[0] + 2.2)[:, None]
            n = n * np.cos(q_) + np.cross(d, n) * np.sin(q_)
        R = np.stack([d, n, np.cross(d, n)], -1)
        h2 = X + d * .52
        lo = pf.nrm(np.array([0, 0, 1.0]) - d * d[:, 2:3] + f * .4)
        p.work(.03, .10, np.full(len(t), .4), [dict(s="R", X=X, w=np.ones(len(t)), palm=lo, point=pf.nrm(np.cross(lo, d)), grip=.95), dict(s="L", X=h2, w=np.ones(len(t)), palm=-lo, point=pf.nrm(np.cross(-lo, d)), grip=.95)], wide=.35)
        p.look(pf.track(t, eyes), .9)
        self.done(p, rig)
        if DRY[0]:
            return
        # A tall panel with the car's number and arrows down to where the nose has to stop: it hangs from the end of the pole nearly to the
        # ground, so the driver has it right in front of him.   LMU_STOP_BOARD=round: a red round one with STOP on it
        w, k_ = _mat("lmu_board_white", (.8, .8, .8), .45), _mat("lmu_boom", (.025, .025, .028), .4, .5)
        L, num = 1.62, str(self.car.get("number") or "").strip()

        def word(s, size, at_, ink):
            for m_ in (1.0, -1.0):
                fc = bpy.data.curves.new("lmu_stop_text", "FONT")
                fc.body, fc.align_x, fc.align_y, fc.size, fc.extrude, fc.offset = s, "CENTER", "CENTER", size, .0015, .006
                q = _obj("lmu_stop_text", fc, self.coll)
                q.data.materials.append(ink)
                q.parent = o
                u_ = np.array([0, 0, 1.0])
                M = np.eye(4)
                M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(u_, [0, m_, 0]), u_, [0, m_, 0], [L, m_ * .0165, at_]
                q.matrix_basis = Matrix(M.tolist())
        if os.environ.get("LMU_STOP_BOARD") == "round" or not num:
            r = _mat("lmu_stop_red", (.55, .012, .012), .4)
            o = _obj("lmu_stop_board", _tubes("lmu_stop_board", [((-.12, 0, 0), (L - .30, 0, 0), .014, .014, k_), ((L, -.012, 0), (L, .012, 0), .315, .315, w), ((L, -.015, 0), (L, .015, 0), .285, .285, r)], 40), self.coll)
            word("STOP", .205, 0.0, w)
        else:
            o = _obj("lmu_stop_board", _tubes("lmu_stop_board", [((-.12, 0, 0), (L - .10, 0, 0), .014, .014, k_)], 40), self.coll)
            c1 = np.array(self.colour, float)
            if c1.max() < .06:
                c1 = np.array(self.second, float)
            c1 = np.clip(c1 * min(4.0, .55 / max(1e-3, c1.max())), .01, .8)      # (it has to be seen: brighter than the car)
            edge, face_ = _mat(f"lmu_board_edge_{self.key}", tuple(c1.tolist()), .4), _mat("lmu_board_dark", (.016, .016, .018), .5)

            def plate(q, y_, mats):                              # a flat shape (x, z) y_ thick on both sides
                q = np.array(q, float)
                m = len(q)
                V = np.r_[np.c_[q[:, 0] + L, np.full(m, -y_), q[:, 1]], np.c_[q[:, 0] + L, np.full(m, y_), q[:, 1]]]
                F = [tuple(range(m)), tuple(range(2 * m - 1, m - 1, -1))] + [(i, m + i, m + (i + 1) % m, (i + 1) % m) for i in range(m)]
                me = bpy.data.meshes.new("lmu_stop_plate")
                me.from_pydata(V.tolist(), [], F)
                me.materials.append(mats)
                e = _obj("lmu_stop_plate", me, self.coll)
                e.parent = o
            h_, n_, s_ = .225, .075, .125                        # a wide head with the number, a narrow tail with arrows, a point on the ground
            plate([(-h_, .30), (h_, .30), (h_, -.03), (n_, -.24), (n_, -.76), (s_, -.76), (0, -.90), (-s_, -.76), (-n_, -.76), (-n_, -.24), (-h_, -.03)], .010, edge)
            plate([(-h_ + .022, .278), (h_ - .022, .278), (h_ - .022, .0), (-h_ + .022, .0)], .0125, face_)
            for i in range(4):
                z_ = -.17 - .14 * i
                plate([(-.05, z_), (0, z_ - .045), (.05, z_), (.05, z_ - .045), (0, z_ - .090), (-.05, z_ - .045)], .0125, w)
            word(num, .27 if len(num) < 3 else .20, .135, w)
        key_thing(o, self.fr, X, R, self.J)

    def rag(self, p, s="R"):
        """a bright cloth in his hand"""
        o = _obj("lmu_cloth", _tubes("lmu_cloth", [((-.10, 0, 0), (.10, 0, 0), .050, .045, _mat("lmu_cloth_green", (.34, .74, .05), .9))], 10), self.coll)
        o.scale = (1.0, 1.4, .32)
        key_thing(o, self.fr, p.hand(s) - [0, 0, .02], pf.rz(p.yaw), self.J)

    def on_the_nose(self):
        """A prototype's windscreen is out of reach from the side: one gets onto the nose, kneels down in front of it and wipes, while another
        one kneels before the car and gets the leaves, rubber and grass out of its air intakes (as Ferrari, Genesis and Peugeot do it)."""
        t, g = self.t, self.g
        a, b = self.fuel_t
        a, b = a + .3, min(b - .4, a + 15.0)
        if b - a < 5:
            return
        P, front = self.skin, self.ends[0]
        mid = P[np.abs(P[:, 0]) < .30]
        yy = np.arange(front + .2, .5, .06)
        cx = np.floor((mid[:, 0] + .30) / .05).astype(int)
        z = []                                                   # (the height most of the width has: an aerial on the nose isn't its surface)
        for v in yy:
            q = np.abs(mid[:, 1] - v) < .07
            c = [mid[q & (cx == k), 2].max() for k in range(12) if (q & (cx == k)).any()]
            z.append(float(np.median(c)) if len(c) > 2 else z[-1] if z else .3)
        z = np.array(z)
        z = np.convolve(np.pad(z, 2, "edge"), np.ones(5) / 5, "valid")
        top = z.max()
        i = int(np.argmax(z > .42 * top + .58 * np.median(z[:8])))      # half way up the windscreen
        y1, z1 = float(yy[i]), float(z[i])
        ky = max(front + .75, y1 - .78)                          # where his knees are
        h = float(np.interp(ky + .05, yy, z)) - .012
        print(f"pit crew: car {self.key}: windscreen {y1 - front:.2f} m behind the front, {z1:.2f} m high; he kneels {ky - front:.2f} m behind it at {h:.2f} m", flush=True)
        up0, up1, dn0, dn1 = a + .55, a + 1.15, b - 1.0, b - .45
        wait, foot, on = (g * 3.05, front - .7), (g * .62, front - .30), (g * .06, ky)
        yaw = math.pi
        p, rig = self.man([(self.T0 - 30, *wait), (a - 1.5, *wait), (a + .30, *foot), (up1 + .15, *on), (dn0 - .1, *on), (dn1 + .25, *foot), (dn1 + 2.0, *wait), (b + 90, *wait)],
                          [(self.T0 - 30, -g * math.pi / 2), (a - .9, -g * math.pi / 2), (a + .3, yaw if g < 0 else -yaw), (dn1 + .4, yaw if g < 0 else -yaw), (b + 90, yaw if g < 0 else -yaw)],
                          free=True, until=b + 2.4 if self.mend else None)
        e = pf.ease
        p.lift = h * e(t, up0, up1) * (1 - e(t, dn0 + .1, dn1 + .1))
        kn = e(t, up1 + .05, up1 + .65) * (1 - e(t, dn0 - .55, dn0 - .05))
        ph = 2 * math.pi * (t - a) * .95
        sx, sy = np.sin(ph) * .27, np.sin(ph * .23) * .12
        slope = float(np.clip((z[min(i + 2, len(z) - 1)] - z[max(i - 2, 0)]) / .24, .1, 1.2))
        X = np.stack([g * .05 + sx, y1 + sy, z1 + sy * slope + .045 - np.abs(sx) ** 2 * .55], 1)
        w = kn * e(t, up1 + .3, up1 + .8)
        near = np.stack([g * .06 + .30 + 0 * t, ky + .42 + 0 * t, np.interp(ky + .42, yy, z) + .03 + 0 * t], 1)
        p.work(.06 * (1 - kn) + .40 * kn, .15 + .62 * kn, np.maximum(kn, .5 * e(t, a, a + .3) * (1 - e(t, dn1, dn1 + .4))), [dict(s="R", X=X, w=w, palm=self.at([0, .55, -.85]), grip=.12), dict(s="L", X=near, w=w, palm=self.at([0, .1, -1.0]), grip=.10)], knee=1.0)
        p.look(X, .75 * w)
        self.done(p, rig)
        self.rag(p)
        # the one before the car
        a2, b2 = a + .8, min(b, a + 9.5)
        spot, wait = (-g * .42, front - .50), (g * 3.0, front - 1.15)
        f_ = yaw if g < 0 else -yaw
        p, rig = self.man([(self.T0 - 30, *wait), (a2 - 2.2, *wait), (a2, *spot), (b2, *spot), (b2 + 2.0, *wait), (b + 90, *wait)], [(self.T0 - 30, -g * math.pi / 2), (a2 - .8, -g * math.pi / 2), (a2, f_), (b2, f_), (b + 90, f_)], until=b + 2.4 if self.mend else None)
        kn = e(t, a2 - .15, a2 + .50) * (1 - e(t, b2 - .45, b2 + .10))
        ph = 2 * math.pi * (t - a2) * .8
        low = float(np.percentile(P[P[:, 1] < front + .25][:, 2], 40))
        X = np.stack([-g * .42 + .10 + np.sin(ph * .31) * .22 + np.sin(ph) * .05, front + .03 + .03 * np.sin(ph * 1.3), low + .02 + .05 * np.sin(ph * .7)], 1)
        Y = np.stack([-g * .42 - .28 + 0 * t, front - .02 + 0 * t, low + .16 + 0 * t], 1)
        p.work(.44 * kn, .95 * kn, kn, [dict(s="R", X=X, w=kn, palm=self.at([0, .9, -.4]), grip=.25), dict(s="L", X=Y, w=kn, palm=self.at([0, .6, -.8]), grip=.15)], knee=1.0)
        p.look(X, .7 * kn)
        self.done(p, rig)
        self.rag(p)

    def screen(self):
        """someone leans over the front and wipes the windscreen while the fuel goes in"""
        if not hasattr(self, "fuel_t") or "nose" in self.mend:
            return
        if getattr(self, "proto", False) and os.environ.get("LMU_ON_NOSE", "1") != "0":
            return self.on_the_nose()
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
        p.work(.04, .98, w, [dict(s="R", X=X - [0, 0, .03], w=w, palm=self.at([0, 0, -1.0]), grip=.10), dict(s="L", X=self.at([g * (self.half - .28), y0 - .42, z0 - .16]), w=w, palm=self.at([g * .2, 0, -1.0]), grip=.12)])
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
        if DRY[0]:
            return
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

    def runner(self, X2, F2, N2, at_, R, w2):
        """brings a wheel out of the garage and lays it down at N2 at the time at_"""
        t, g, M = self.t, self.g, 0.0
        spot = (N2[0] + g * .52, N2[1] + .10)
        door = (g * 4.9, N2[1] + 1.15)
        yaw = -g * math.pi / 2
        lies = np.array([door[0] - g * .62, door[1], w2])         # it lies by the door
        k_, was_, self.k = self.k, (self.pick, self.drop), max(0, len(self.spots) - 1)
        p, rig = self.man([(self.T0 - 40, *door), (at_ - 2.15, *door), (at_ - .55, *spot), (at_ + .22, *spot), (at_ + .75, spot[0] + g * 1.2, spot[1] + .5)], [(self.T0 - 40, yaw), (at_ + 1, yaw)], start=at_ - 8.8, until=at_ + .76)
        self.k = k_
        self.pick, self.drop = was_
        up0 = at_ - 2.85
        f, l = self.body_axes(p)
        nose = lambda q: pf.nrm(np.asarray(q, float) + 1e-7)
        up_ = np.array([0, 0, 1.0])
        low = np.maximum(pf.ease(t, at_ - .62, at_ - .05) * (1 - pf.ease(t, at_ + .12, at_ + .6)), pf.ease(t, up0 - .40, up0) * (1 - pf.ease(t, up0 + .10, up0 + .62)))
        hug = np.c_[p.xy, np.full(len(t), .80)] + f * (.17 + .8 * R + .6 * w2 - .02) + l * .05
        A_ = nose(-f * .62 + up_ * .78 + l * .10)
        k = pf.ease(t, at_ - .55, at_)[:, None]
        X, A = hug * (1 - k) + np.asarray(N2) * k, nose(A_ * (1 - k) + up_ * k)
        k = (1 - pf.ease(t, up0, up0 + .55))[:, None]
        X, A = X * (1 - k) + lies * k, nose(A * (1 - k) + up_ * k)
        f_, l_ = nose(f - (f * A).sum(1, keepdims=True) * A), nose(l - (l * A).sum(1, keepdims=True) * A)
        w = pf.ease(t, up0 - .30, up0 - .02) * (1 - pf.ease(t, at_ + .02, at_ + .20))
        p.work(.14 + .33 * low, .12 + .85 * low, np.maximum(low, .9 * pf.ease(t, up0, up0 + .3) * (1 - pf.ease(t, at_, at_ + .5))), [dict(s=h, X=X + A * (w2 - .02) - f_ * .06 + l_ * s_ * .165, w=w, palm=-A, point=nose(f_ - l_ * s_ * .5), grip=.95) for h, s_ in (("L", 1.0), ("R", -1.0))], knee=False, wide=.5 * low)
        p.look(np.broadcast_to(np.asarray(N2, float), X.shape), .7 * low)
        self.done(p, rig)
        b = (t < at_)[:, None]
        return np.where(b, X, X2), np.where(b, A, F2)

    def pair(self, end, W):
        """Two men at one end of the car, far wheel first, then round to the near one, the way WEC crews do it. The gun: undoes the nut bent
        over with his feet far apart, pulls the old wheel off himself and lays it down beside him, kneels to do the new one up. The wheel
        man stands ready with the new one in his arms, steps in when the old one's gone, squats and pushes it on; then he takes the old
        one along with a hand through its spokes."""
        t, g = self.t, self.g
        U, Dn = self.tyres_at, self.ups[-1][1]
        own_ = np.random.default_rng(self.seed + (7 if end == "F" else 19))      # two teams, each at its own pace: nobody moves in step
        U = U + (float(own_.uniform(0, .10)) if end == "F" else float(own_.uniform(.38, .55)))
        ready = U - 8.4 if self.mend else None                      # after a repair: when that's done
        k = float(np.clip((Dn - U) / 8.7, .70, 1.25)) * (1.0 if end == "R" else float(own_.uniform(.93, .97)))
        T = lambda x: U + x * k
        B0 = (0.0, 4.75)                                           # when each wheel begins
        tags = [q for q in W if (W[q][1][1] < 0) == (end == "F")]
        fr = lambda x: int((T(x) - self.t0) * self.fps)
        C = [self.corner(next(q for q in tags if W[q][1][0] * g < 0), W, fr(.4)), self.corner(next(q for q in tags if W[q][1][0] * g > 0), W, fr(5.1))]
        e = -1.0 if end == "F" else 1.0
        P1, P2 = C[0]["at"], C[1]["at"]
        s1, s2 = C[0]["s"], C[1]["s"]
        w2, R = C[0]["w2"], C[0]["R"]
        ye = self.ends[0 if end == "F" else 1]
        clear = .95 if end == "F" else 1.15
        side = self.half + .42
        turn = lambda s, more=0.0: (s * side, ye + e * (clear + more))
        yaw = lambda a, b: math.atan2(b[0] - a[0], -(b[1] - a[1]))
        xy = lambda q: (float(q[0]), float(q[1]))
        home = {"F": (g * 3.95, ye + .1), "R": (g * 4.15, ye + .1)}[end]
        if self.wall:
            home = (g * min(abs(home[0]), self.wall - .42), home[1])
        late_ = end == "F" and "nose" in self.mend and not self.trip               # nothing lies about where they come round with the new nose
        if late_:
            home = (g * 4.95, ye + 2.0)
        flat, up_ = np.array([0, 0, 1.0]), np.array([0, 0, 1.0])
        near = lambda x: int(np.clip(np.searchsorted(t, x), 0, len(t) - 1))
        O = [c["at"](-.22, 1.38, w2) for c in C]                   # where the old ones are laid down
        more = .40 if self.trip else 0.0                           # (the car comes by there with men at its sides)
        N2, D = P2(.86 + more, 1.62, w2), P2(1.42 + more, 2.52, w2)               # the second new one, and where he drops the first old one
        V = lambda q: np.broadcast_to(np.asarray(q, float), (len(t), 3))

        def nose(q):
            return pf.nrm(np.asarray(q, float) + 1e-7)

        # ---- the wheels' ways, but for when they're in his arms
        old, new = [], []
        for c, b, o in zip(C, B0, O):
            P, H, out = c["at"], c["H"], np.array([c["s"], 0, 0])
            old.append([(T(b + .72), H, out), (T(b + .90), P(-.02, .30, H[2] - .02), out), (T(b + 1.08), P(-.10, .74, .47), nose(out + up_ * .55)), (T(b + 1.24), P(-.19, 1.14, .33), nose(out * .35 + up_)), (T(b + 1.34), o, flat)])
            new.append([(T(b + 1.30), P(.16, .74, H[2] + .10), nose(out + [0, e * .25, .06])), (T(b + 1.56), P(.02, .34, H[2] + .02), out), (T(b + 1.74), P(0, .10, H[2] + .006), out), (T(b + 1.90), H, out)])

        rest_ = np.array([home[0] - g * .62, home[1] + e * .1])
        pk = self.enter if ready is None else ready
        self.discs += [(*xy(N2), -1e9 if not late_ else U - 7.2, T(5.55)), (*xy(O[0]), T(1.30), T(3.05)), (*xy(D), T(4.98), 1e9), (*xy(O[1]), T(B0[1] + 1.30), T(7.8)), (*xy(P2(-.12, 2.02)), T(8.5), 1e9)] + ([(*xy(rest_), -1e9, pk + 3.0)] if len(self.spots) else [])
        # ==== the wheel man
        R1 = P1(1.10, 1.62)
        A1, A2 = P1(.20, .98), P2(.20, .98)
        S_d, S_n = P2(2.05 + more, 2.12), P2(1.50 + more, 1.62)                  # where he stands to drop the one and take the other
        path = [(self.T0 - 40, *home), (U - (4.5 if late_ else 3.45), *home), (U - 2.45, *turn(g, .15)), (U - 1.35, *turn(-g, .15)), (U - .45, *xy(R1)), (T(.90), *xy(R1)), (T(1.36), *xy(A1)), (T(2.62), *xy(A1)),
                (T(2.86), *xy(P1(.44, 1.36))), (T(3.12), *xy(P1(.46, 1.40))), (T(3.72), *turn(s1, .25)), (T(4.28), *turn(s2, .25)), (T(4.72), *xy(S_d)), (T(4.98), *xy(S_d)), (T(5.22), *xy(S_n)), (T(5.44), *xy(S_n)),
                (T(5.88), *xy(P2(.55, 1.36))), (T(6.10), *xy(A2)), (T(7.36), *xy(A2)), (T(7.62), *xy(P2(.42, 1.40))), (T(7.88), *xy(P2(.42, 1.44))), (T(8.45), *xy(P2(.56, 2.36))), (T(8.95), *xy(P2(.74, 2.50))), (Dn + 60, *xy(P2(.76, 2.52)))]
        at_ = lambda x: np.array([np.interp(x, [q[0] for q in path], [q[i] for q in path]) for i in (1, 2)])
        look = [(U - .5, C[0]["H"]), (T(2.55), C[0]["H"]), (T(2.84), O[0]), (T(3.14), O[0]), (T(4.70), D), (T(4.98), D), (T(5.20), N2), (T(5.46), N2), (T(5.80), C[1]["H"]), (T(7.30), C[1]["H"]), (T(7.60), O[1]), (Dn + 60, O[1])]
        p, rig = self.man(path, [(self.T0 - 40, -g * math.pi / 2)] + [(q, yaw(at_(q), b)) for q, b in look], start=ready, held=[(T(7.62), T(8.6))])
        f, l = self.body_axes(p)
        S = lambda *q: pf.track(t, [(self.T0 - 2.5, q[0]), (self.T0 - 1.5, q[1]), (U - 3.6, q[1]), (U - 3.2, q[2]), (U - .7, q[2]), (U - .35, q[3])] + [(T(a), v) for a, v in zip(
            (.88, 1.12, 1.40, 1.96, 2.40, 2.58, 2.80, 3.00, 3.26, 4.44, 4.76, 4.98, 5.18, 5.38, 5.66, 6.00, 6.22, 6.72, 7.16, 7.34, 7.64, 7.86, 8.30, 8.90), q[4:])])
        #        waits, runs, ready  .88  1.12 1.40 1.96 2.40 2.58 2.80 3.00 3.26 4.44 4.76 4.98 5.18 5.38 5.66 6.00 6.22 6.72 7.16 7.34 7.64 7.86 8.30 8.90
        down = S(0, .11, 0, .15, .15, .16, .46, .47, .46, .20, .26, .26, .02, .02, .22, .26, .22, .24, .02, .20, .46, .47, .46, .22, .38, .34, .16, 0)
        lean = S(.1, .45, .05, .20, .22, .45, .60, .62, .60, .72, 1.20, 1.10, .02, .02, .85, 1.15, 1.10, 1.12, .05, .45, .60, .62, .60, .75, 1.15, 1.0, .55, .1)
        wide = S(0, .6, 0, .55, .50, .1, .30, .30, .30, .5, .85, .8, 0, 0, .6, .8, .7, .8, .1, .1, .30, .30, .30, .45, .45, .40, .2, .1)
        # a wheel in his arms: tilted, its face to him, the tyre on his hip, both hands in the spokes
        step = np.sin(np.cumsum(p.speed) * (t[1] - t[0]) * 4.6)[:, None] * np.clip(p.speed / 2.5, 0, 1)[:, None] if hasattr(p, "speed") else 0
        hug_x = np.c_[p.xy, 1.03 - .85 * down] + f * (.17 + .8 * R + .6 * w2 - .02) + l * .05 + step * np.array([0, 0, .018])
        hug_a = nose(-f * .62 + up_ * .78 + l * .10 + step * l * .06)

        def way(keys, *spans):
            """keys (time, place, outer face); spans: when it's in his arms instead"""
            X, A = pf.track(t, [(q[0], q[1]) for q in keys]), pf.track(t, [(q[0], q[2]) for q in keys])
            w = np.zeros(len(t))
            for a0, a1, b0, b1 in spans:
                w = np.maximum(w, pf.ease(t, a0, a1) * (1 - pf.ease(t, b0, b1)))
            w = w[:, None]
            hop = np.sin(np.clip(w, 0, 1) * np.pi) * .05
            return X * (1 - w) + hug_x * w + hop * up_, nose(A * (1 - w) + hug_a * w)
        rest = np.array([home[0] - g * .62, home[1] + e * .1, w2])
        X1, F1 = way(new[0], (U - 41, U - 40.5, T(1.00), T(1.36)))
        if len(self.spots):                                      # it lies ready where he'll stand
            w = (pf.ease(t, self.pick, self.pick + .6) * (t < U - 1.8) + (t >= U - 1.8))[:, None]
            X1, F1 = rest * (1 - w) + X1 * w, nose(flat * (1 - w) + F1 * w)
        X1o, F1o = way(old[0] + [(T(2.92), O[0], flat), (T(4.98), D, flat)], (T(2.98), T(3.28), T(4.62), T(4.97)))
        X2, F2 = way([(U - 40, N2, flat), (T(5.36), N2, flat)] + new[1], (T(5.38), T(5.68), T(5.80), T(6.08)))
        if late_ and len(self.spots):                            # somebody brings the other one out when the front's done
            X2, F2 = self.runner(X2, F2, N2, U - 6.6, R, w2)
        X2o, F2o = way(old[1] + [(T(7.74), O[1], flat), (T(8.45), P2(-.10, 1.98, w2 + .10), nose(flat + np.array([-s2 * .28, 0, 0]))), (T(8.75), P2(-.12, 2.02, w2), flat)])

        def grips(X, A, sgn):
            """both hands on the tread: at the sides when he looks at the wheel's face, round the front, one low and one high, when he hugs it"""
            L = nose(l - (l * A).sum(1, keepdims=True) * A)
            u = nose(up_ - A * A[:, 2:3] + f * .001)
            lies = np.abs(A[:, 2:3])
            ang = np.clip(1 - lies * 1.3, 0, 1) * (-.30 if sgn > 0 else .34)
            a_ = nose(L * sgn * np.cos(ang) + u * np.sin(ang))
            h = np.clip((np.abs((A * l).sum(1, keepdims=True)) - .45) / .35, 0, 1)
            b_ = f * .80 + up_ * .60 if sgn > 0 else f * .50 - up_ * .86
            r = a_ * (1 - h) + b_ * h
            r = nose(r - (r * A).sum(1, keepdims=True) * A)
            po = (f * (1.1 - lies) - up_ * .9 * lies) * (1 - h) - l * sgn * h
            return X + r * (R + .004) + A * sgn * .05 * h, -r, nose(po), .38

        def spoke(X, A, sgn=0.0):
            """a hand through the spokes"""
            f_ = nose(f - (f * A).sum(1, keepdims=True) * A)
            l_ = nose(l - (l * A).sum(1, keepdims=True) * A)
            return X + A * (w2 - .02) - f_ * (.185 if not sgn else .06) + l_ * sgn * .165, -A, nose(f_ - l_ * sgn * .5), .95
        air = np.c_[p.xy, np.full(len(t), 1.02)] + l * .66 + f * .05     # the free arm, for balance
        seg = {"L": [], "R": []}
        for h, sgn in (("L", 1.0), ("R", -1.0)):
            seg[h].append((max(self.T0 - 40, self.pick + .3), T(1.08), *spoke(X1, F1, sgn)))
            seg[h].append((T(1.26), T(1.98), *grips(X1, F1, sgn)))
            seg[h].append((T(2.93), T(4.95), *spoke(X1o, F1o, sgn)))
            seg[h].append((T(5.33), T(5.90), *spoke(X2, F2, sgn)))
            seg[h].append((T(6.06), T(6.72), *grips(X2, F2, sgn)))
            seg[h].append((T(7.70), T(8.72), *(spoke(X2o, F2o) if h == "R" else (air, -up_, l, .12))))
        p.work(down, lean, np.clip(down / .06, 0, 1), [dict(s=h, **follow(t, seg[h], .20)) for h in "LR"], knee=False, wide=wide)
        eyes = pf.track(t, [(q, b) for q, b in look])
        go = lambda a, b: pf.ease(t, T(a), T(a + .2)) * (1 - pf.ease(t, T(b - .2), T(b)))
        p.look(eyes, pf.ease(t, U - 1.2, U - .6) * (1 - .9 * go(3.2, 4.6)) * (1 - .5 * pf.ease(t, Dn, Dn + 1)))
        self.done(p, rig)

        # ==== the gun
        B = [c["at"](-.60, .84) for c in C]
        back = [c["at"](-.74, 1.16) for c in C]
        path = [(self.T0 - 40, home[0] + g * .1, home[1] - e * .85), (U - (4.8 if late_ else 3.75), home[0] + g * .1, home[1] - e * .85), (U - 2.75, *turn(g)), (U - 1.75, *turn(-g)), (U - 1.0, *xy(P1(.55, 1.50))), (U - .42, *xy(B[0]))]
        for q, b in enumerate(B0):
            path += [(T(b + .66), *xy(B[q])), (T(b + 1.10), *xy(back[q])), (T(b + 1.40), *xy(back[q])), (T(b + 1.78), *xy(B[q])), (T(b + 2.62), *xy(B[q]))]
            if q == 0:
                path += [(T(2.90), *xy(P1(.02, .74))), (T(3.14), *xy(P1(.70, .80))), (T(3.50), *turn(s1)), (T(3.98), *turn(s2)), (T(4.36), *xy(P2(.45, 1.36))), (T(4.68), *xy(B[1]))]
        path += [(T(7.75), *xy(P2(-.72, 1.25))), (Dn + .8, *xy(P2(-.98, 1.5))), (Dn + 60, *xy(P2(-1.0, 1.55)))]
        face, eye = [(self.T0 - 40, -g * math.pi / 2)], []
        for q, b in enumerate(B0):
            h = C[q]["H"]
            face += [(T(b - .25), yaw(B[q], h)), (T(b + .70), yaw(B[q], h)), (T(b + 1.12), yaw(back[q], O[q])), (T(b + 1.38), yaw(back[q], O[q])), (T(b + 1.70), yaw(B[q], h)), (T(b + 2.62), yaw(B[q], h))]
            eye += [(T(b - .3), h), (T(b + .72), h), (T(b + 1.15), O[q]), (T(b + 1.40), O[q]), (T(b + 1.70), h), (T(b + 2.55), h)]
        p, rig = self.man(path, face + [(Dn + 60, yaw(B[1], C[1]["H"]))], start=ready)
        f, l = self.body_axes(p)
        nut = lambda c, more: c["H"] + [c["s"] * (c["w2"] - .03 + .20 + more), 0, 0]
        keys, dirs, buzz = [], [], np.zeros(len(t), bool)
        low = np.c_[p.xy, np.full(len(t), .74)] + f * .24 - l * .27          # by his hip when he runs, and while he has the wheel in the other hand
        away = np.zeros(len(t))
        for q, (c, b) in enumerate(zip(C, B0)):
            for a, z in ((b, b + .62), (b + 2.02, b + 2.62)):
                keys += [(T(a - .30), c["at"](-.22, .60, .50)), (T(a - .08), nut(c, .08)), (T(a), nut(c, 0)), (T(z), nut(c, 0)), (T(z + .08), nut(c, .10)), (T(z + .26), c["at"](-.26, .66, .52))]
                buzz |= (t > T(a)) & (t < T(z))
                self.heard("gun", T(a), T(z), c["H"])
            self.heard("wheel", T(b + 1.32), T(b + 1.4), O[q])
            dirs += [(T(b - .3), [-c["s"], 0, 0]), (T(b + 2.7), [-c["s"], 0, 0])]
            away = np.maximum(away, pf.ease(t, T(b + .72), T(b + .94)) * (1 - pf.ease(t, T(b + 1.55), T(b + 1.82))))
        away = np.maximum.reduce([away, 1 - pf.ease(t, U - .62, U - .22), pf.ease(t, T(2.72), T(2.95)) * (1 - pf.ease(t, T(4.36), T(4.60))), pf.ease(t, T(7.46), T(7.75))])
        G, d = pf.track(t, keys), pf.track(t, dirs)
        w = away[:, None]
        G = G * (1 - w) + low * w
        d = nose(d * (1 - w) + (f * .75 + l * .15 - up_ * .55) * w)
        put = (home[0] + g * .1 - g * .52, home[1] - e * .85, .058)
        G, d = self.laid(p, G, d, put, (-g * .55, e * .8, 0), .058, True)
        G = G + buzz[:, None] * np.random.default_rng(self.seed).normal(0, .0035, (len(t), 3))
        y_ = pf.nrm(np.cross(self.at([.02, 0, 1.0]), d))
        z_ = np.cross(d, y_)
        lies = (1 - p.hold) * math.pi / 2 if len(self.spots) else 0 * t           # (on its side)
        cl, sl = np.cos(lies)[:, None], np.sin(lies)[:, None]
        y_, z_ = y_ * cl + z_ * sl, z_ * cl - y_ * sl
        Rg = np.stack([d, y_, z_], -1)
        rg = lambda v: np.einsum("kij,j->ki", Rg, np.array(v, float))
        # the left hand: on the gun, on the car when he gets there, on the wheel, up in the air when it's done
        left = [(max(self.T0 - 40, self.pick + .3), U - .75, G + rg([.03, 0, .065]), rg([0, .25, -1.0]), rg([.45, -1.0, 0]), .62)]
        for q, (c, b, (X, A)) in enumerate(zip(C, B0, ((X1o, F1o), (X2o, F2o)))):
            car = np.array(c["at"](-.34, -.03, 0))
            near_ = self.skin[np.linalg.norm(self.skin[:, :2] - car[:2], axis=1) < .13]
            car[2] = float(near_[:, 2].max()) + .062 if len(near_) else .80
            left.append((T(b - .52), T(b - .14), V(car), -up_, nose(np.array([-c["s"], 0, -.1])), .10))
            left.append((T(b + .02), T(b + .60), G + rg([.03, 0, .065]), rg([0, .25, -1.0]), rg([.45, -1.0, 0]), .62))
            u = nose(up_ - A * A[:, 2:3] - f * np.abs(A[:, 2:3]))
            left.append((T(b + .74), T(b + 1.33), X + A * (w2 - .02) + u * .185, -A, nose(-u - (-u * A).sum(1, keepdims=True) * A), .95))
            left.append((T(b + 1.98), T(b + 2.60), G + rg([.03, 0, .065]), rg([0, .25, -1.0]), rg([.45, -1.0, 0]), .62))
            if q == 0:
                left.append((T(2.98), T(4.20), np.c_[p.xy, np.full(len(t), 1.02)] + l * .34 + f * (.16 + .20 * np.sin(t * 8.5))[:, None], -l, f, .55))      # (that arm swings)
        left.append((T(7.85), Dn + .6, np.c_[p.xy, np.full(len(t), 2.02)] + f * .18 + l * .42, f, up_, .05))
        S = lambda *q: pf.track(t, [(self.T0 - 2.5, q[0]), (self.T0 - 1.5, q[1] + .05), (U - 3.9, q[1] + .05), (U - 3.5, 0.0), (U - 1.0, 0.0)] + [(T(b + a), v) for b in B0 for a, v in zip((-.34, -.06, .62, .80, 1.08, 1.36, 1.62, 1.86, 2.58, 2.84), q[2:])] + [(T(7.95), 0.0)])
        #              -.34 -.06  .62  .80 1.08 1.36 1.62 1.86 2.58 2.84
        down = S(0, .06, .10, .25, .27, .16, .20, .34, .34, .42, .42, .05)
        lean = S(.1, .25, .55, 1.12, 1.15, .80, .88, 1.10, .85, .82, .82, .30)
        wide = S(0, 0, .6, 1.0, 1.0, .8, .9, .9, .3, 0, 0, 0)
        knee = np.zeros(len(t))
        for b in B0:
            knee = np.maximum(knee, ((t > T(b + 1.55)) & (t < T(b + 2.62))) * 1.0)
        bow = self.stoop(p)
        down, lean = np.maximum(down, .40 * bow), np.maximum(lean, .95 * bow)
        p.work(down, lean, np.clip(down / .06, 0, 1), [dict(s="R", X=G + rg([-.122, -.021, -.11]), w=np.maximum(p.hold, np.clip(bow * 1.6, 0, 1)), palm=rg([0, 1.0, 0]), point=rg([1.0, 0, -.25]), grip=1.0),
                                                       dict(s="L", **follow(t, left, .18))], knee=knee, wide=wide)
        p.look(pf.track(t, eye), pf.ease(t, U - 1.7, U - 1.0) * (1 - .9 * pf.ease(t, T(2.75), T(2.95)) * (1 - pf.ease(t, T(4.2), T(4.45)))) * (1 - .7 * pf.ease(t, Dn, Dn + 1)))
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
        for c, b0, X, A, Xn, An in ((C[0], B0[0], X1o, F1o, X1, F1), (C[1], B0[1], X2o, F2o, X2, F2)):
            a, b = T(b0 + .72), T(b0 + 1.90)
            self.wheel_copy(c, X, A, near(a), "old", a, 1e9)
            self.wheel_copy(c, Xn, An, near(b), "new", -1e9, b)
            for o in c["src"]:
                shown(o, (1 + (a - self.t0) * self.fps, 1 + (b - self.t0) * self.fps), self.n, inside=False)
            q = lambda x: 1 + (x - self.t0) * self.fps
            if not DRY[0]:
                tyre_look.changed(c["src"], q(b), q(self.Tgo + 1.0), 6.0 * self.fps)


BOOM = 2.95
PROTO = re.compile(r"a424|valkyrie|hybrid_v8|v-lmdh|cadillac|499p|gmr001|tipo6|sc63|oreca|9x8|_963|gr10|sgc|vandervell|lmp|ligier|jsp|duqueine|g61|adess", re.I)      # their nose and tail come off in one piece
DRY = [False]           # only to see where everybody goes: nothing is built or keyed
JOBS = {}               # {car: where its box is: 4 x 4}
HEARD = []              # what makes a noise: [kind, from, to, where (x, y, z), the car] -> pit_events.json, for pit_audio.py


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
    if DRY[0]:
        return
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
    HEARD.clear()
    JOBS.clear()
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
            pt = np.concatenate([x[1] for x in crash.skin(root, objs)])
            W = crash.wheels(root, objs, n)
            if len(W) < 4:
                continue
            way_ = jack.turned(P, Q, stop, t0, fps, n) if here and os.environ.get("LMU_TURN", "1") != "0" else (0.0, 0.0)
            turns = abs(way_[0]) > math.radians(4) and way_[1] < 3.0               # (the game turns it towards the lane on its jacks before it lets it go)
            own = plan_of(car, stop, pt, W, hall, turns)
            if here:
                f_ = jack.settle(root, objs, W, P, Q, stop, own.lifts, t0, fps, n, animate, cam, turns)
                if f_ is not None:
                    p, y = P[f_] * 1.0, crash.qrot(Q[f_], np.array([0, 1.0, 0]))
            gz = ground(p[0], p[1], p[2])
            ya = math.atan2(-y[0], y[1])
            J = np.eye(4)
            J[:2, :2] = [[math.cos(ya), -math.sin(ya)], [math.sin(ya), math.cos(ya)]]
            J[:3, 3] = [p[0], p[1], gz]
            ends = np.percentile(pt[:, 1], .3), np.percentile(pt[:, 1], 99.7)
            g = (hall and float(np.sign((np.linalg.inv(J) @ hall["M"][:, 3])[0]))) or (lane and lane(p[:2], J[:2, 0], J[:2, 1])) or -1.0
            coll = bpy.data.collections.new(f"lmu_pit_{car.get('id')}")
            bpy.context.scene.collection.children.link(coll)
            c = team(objs, car)
            dress.look_up(car.get("id"), objs)
            hub = {"F": np.mean([w[1] for w in W.values() if w[1][1] < 0], 0), "R": np.mean([w[1] for w in W.values() if w[1][1] >= 0], 0)}
            half = float(np.percentile(np.abs(pt[:, 0]), 99))
            pt = pt + [0, 0, np.mean([w[2] - w[1][2] for w in W.values()])]          # (standing on its wheels)
            st = Stop(root, objs, car, stop, J, g, t0, fps, n, c, hub, ends, half, pt, coll, rig_at(J, g) if rig_at else None)
            st.PQ, st.lift = (P, Q), jack.LIFT
            JOBS[st.key] = np.asarray(J).round(4).tolist()
            st.ups, st.lifts, st.tyres_at = own.ups, own.lifts, own.tyres_at
            if hall and hall["spots"]:
                I = np.linalg.inv(J) @ hall["M"]
                for x, y_, w, sits in hall["spots"]:
                    v = I @ np.array([x, y_, 0, 1.0])
                    st.spots.append((v[0], v[1], w + math.atan2(I[1, 0], I[0, 0]), sits))
                st.gate = tuple((I @ np.array([0, q, 0, 1.0]))[:2] for q in (-.5, .5))
            st.W = W
            if turns:
                M_ = np.eye(4)
                f1_ = int(np.clip(round((stop[1] - t0) * fps), 0, n - 1))
                M_[:3, :3], M_[:3, 3] = np.stack([crash.qrot(Q[f1_], v) for v in np.eye(3)], 1), P[f1_]
                M_ = np.linalg.inv(J) @ M_
                st.turn = dict(a=stop[1] - jack.TURN[0], b=stop[1] - jack.TURN[1], an=math.atan2(M_[1, 0], M_[0, 0]), d=M_[:2, 3].copy(), size=(half, *ends))
                print(f"pit box: car {st.key} is turned by {math.degrees(st.turn['an']):.0f} deg and moved {np.linalg.norm(st.turn['d']):.2f} m on its jacks before it goes", flush=True)
            if not hall:                                         # a wall instead of a garage: how much room that leaves
                w_ = beside(track_objs, J, g, *ends)
                if w_ is not None and w_[0] > 2.0:
                    st.wall, st.wall_h = w_
                    print(f"pit stop: car {st.key} has a wall {w_[0]:.2f} m from its middle, {w_[1]:.2f} m high", flush=True)
            up, proto = own.ups[-1], own.proto
            st.mend, st.four, st.sides = own.mend, own.four, own.sides
            st.proto = proto
            four = st.four
            if st.mend:
                st.wing_gone = bool(((car.get("health") or {}).get("off") or [(0, 0)])[0][1] & 32) or any(b_ & 32 and t0 + f_ / fps < up[0] for f_, b_ in (car.get("health") or {}).get("off") or [])
                if hall and hall["spots"]:
                    s_ = -float(np.sign(np.mean([q[0] for q in hall["spots"][:5]])) or 1.0)       # away from the chairs
                    I = np.linalg.inv(J) @ hall["M"]
                    st.den = (s_, I, float(np.sign((I[:3, :3] @ np.array([s_, 0, 0]))[1])))
                    for i_, (x, y_, w, sits) in enumerate(hall["spots"]):          # (the way past the chairs stays free)
                        if not sits and x * -s_ > .3:
                            v = I @ np.array([-s_ * .30, y_, 0, 1.0])
                            st.spots[i_] = (v[0], v[1], *st.spots[i_][2:])
                    for j in range(5 * len(st.mend) + 2):        # and where some more wait: in the middle, two by two
                        v = I @ np.array([-s_ * (.02 + .66 * (j % 2)), 1.55 + .22 * (j % 2) + .66 * (j // 2), 0, 1.0])
                        st.spots.append((v[0], v[1], math.pi * .98 + math.atan2(I[1, 0], I[0, 0]), False))
            trip = push.plan(st, hall, st.mend, proto) if own.trip else None
            if trip:                                             # nobody stands about where the car goes
                for rig, body, x, y_ in hall["people"]:
                    if abs(x) < 1.7:
                        body.hide_render = body.hide_viewport = True
            st.booms()
            st.jacks()
            def crew():
                if four:                                             # (they have the chairs: they wait longest)
                    for end in "F" if bare else "FR":            # (the rear ones are new before the tail goes on)
                        st.pair(end, W)
                if trip:
                    trip[3]()
                if st.lifts:
                    st.lance()
                if four or not (st.mend or st.sides):            # (a stop for repairs alone: nothing goes in)
                    st.fuel()
                    st.screen()
                elif not trip:
                    st.standby()
                done_ = None
                for j, kind in enumerate(sorted(st.mend, key=lambda q: q == "wing") if trip else sorted(st.mend, key=lambda q: q != "nose") if st.wall else st.mend):
                    if trip:
                        trip[0].seed = st.seed + 40 + 10 * j
                        late = kind == "tail" and "wing" in st.mend  # (the wing goes on when the tail's there)
                        z_ = bodywork.change(trip[0], kind, proto, trip[1] if kind != "wing" or done_ is None else done_ + .5, trip[2] - (7.5 if late else 0), .5 * (kind == "nose"), False)
                        done_ = z_ if kind == "tail" else done_
                        continue
                    bodywork.change(st, kind, proto, own.ups[0][0] + .40, (st.tyres_at - 2.1) if four else stop[1] - 1.9, (4.5 if not st.wall else 2.6) * j, len(st.mend) > 1)
                if bare and st.when.get("tail"):
                    strip.rear(st, W, st.when["tail"], bent)
                if not trip:
                    for j, side_ in enumerate(sorted(st.sides, key=lambda q: (q == "left") != (g > 0))):
                        sides.change(st, side_, W, stop[0] + 1.1 + 1.2 * j, stop[1] - 1.9)
                if bent and not trip and not (bare and bent[1] == "R"):                          # as soon as the bodywork over it is off, and done before the new one comes
                    T_ = st.when.get("tail" if bent[1] == "R" else "nose")
                    end_ = (st.tyres_at - 2.5) if four else stop[1] - 2.2
                    if T_ and bent[1] == "R" and T_["bring"][0] - T_["out"][0] > 13:
                        suspension.mend(st, W, bent, T_["out"][0] + .55, T_["bring"][0] - .35)
                    else:
                        suspension.mend(st, W, bent, (T_["end"] if T_ else own.ups[0][0]) + 1.2, end_)
                if os.environ.get("LMU_STOP_BOARD", "1") != "0":
                    st.board()
            bent = next((q for q in (stop[6] if len(stop) > 6 else []) if q in W or q[::-1] in W), None) if st.mend and os.environ.get("LMU_BENT", "1") != "0" else None
            bent = bent if bent is None or bent in W else bent[::-1]
            st.when = {}
            st.bare = bare = not trip and bodywork.strips(st, st.mend, proto, own.ups[0][0] + .40, (st.tyres_at - 2.1) if four else stop[1] - 1.9)
            st.split = bare
            if trip:
                trip[0].bare, trip[0].split = False, bodywork.strips(trip[0], st.mend, proto, trip[1], trip[2])
            st.bent_at = 0 if not bent or bent[1] != "R" else 1.0 if W[bent][1][0] > 0 else -1.0
            was = st.seed, st.k
            crowd_real.library()                                 # (there before the rehearsal: what that makes is thrown away)
            old_ = set(bpy.data.objects)
            DRY[0], pf.DRY[0], ANIMATE[0] = True, True, lambda *a, **k: None
            try:
                crew()
            finally:
                DRY[0], pf.DRY[0], ANIMATE[0] = False, False, animate
            kept = {o.name for c_ in st.cuts.values() for o in c_["keep"]}
            for o in [o for o in bpy.data.objects if o not in old_ and o.name not in kept]:
                bpy.data.objects.remove(o)
            st.log["room"] = space.swing(st.log["tracks"], st, half) if st.turn and not trip else {}
            for i_, r_ in st.log["room"].items():
                st.log["tracks"][i_]["path"] = space.room_for(st.log["tracks"][i_]["path"], [], r_)[0]
            st.log["off"] = space.part(st.log["tracks"], max(stop[0] - 14, st.t[0]), min(stop[1] + 8, st.t[-1]),
                                       (J, half, ends[0], ends[1], stop[0], stop[1]) if not trip else None) if os.environ.get("LMU_SPACE", "1") != "0" else None
            st.seed, st.k = was
            st.discs, st.log["i"] = [], 0
            if trip:
                trip[0].k, trip[0].discs = was[1], []
                trip[0].parked.clear()
                trip[0].chain.clear()
            crew()
            put = True
            done += 1
            print(f"pit stop: car {car.get('id')} {stop[1] - stop[0]:.0f} s, " + ("fuel and tyres" if four else "fuel only") + f", garage on its {'left' if g > 0 else 'right'}", flush=True)
        if not put and hall and hall["spots"] and near < 60:
            waiting(hall, objs, car, fps, n)
    if shot.get("out_dir") and os.path.isdir(shot["out_dir"]):
        import json
        with open(os.path.join(shot["out_dir"], "pit_events.json"), "w") as f:
            json.dump(dict(start_time=t0, events=sorted(HEARD, key=lambda q: q[1]), boxes=JOBS), f)
    return done


def beside(objs, J, g, y0, y1):
    """The wall on the garage's side: (how far it is from the middle of the box, how high), or None: nothing within 6 m. Measured on the track."""
    from mathutils.bvhtree import BVHTree
    I = np.linalg.inv(J)
    V, F = [], []
    for o in objs:
        if o.type != "MESH" or not len(o.data.polygons) or o.hide_render and not (o.animation_data and o.animation_data.action):
            continue
        m = I @ np.array(o.matrix_world)
        b = np.array(o.bound_box) @ m[:3, :3].T + m[:3, 3]
        lo, hi = b.min(0), b.max(0)
        if hi[0] * g < .8 and lo[0] * g < .8 or min(lo[0] * g, hi[0] * g) > 6.2 or hi[1] < y0 - 5 or lo[1] > y1 + 5 or hi[2] < .3 or lo[2] > 1.0:
            continue
        me = o.data
        if len(me.polygons) > 400000:
            continue
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        me.calc_loop_triangles()
        t = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        t = t.reshape(-1, 3)
        q = v[t]
        a, z = q.min(1), q.max(1)
        k = (np.maximum(a[:, 0] * g, z[:, 0] * g) > .8) & (np.minimum(a[:, 0] * g, z[:, 0] * g) < 6.5) & (z[:, 1] > y0 - 5) & (a[:, 1] < y1 + 5) & (z[:, 2] > .2) & (a[:, 2] < 2.2)
        if k.any():
            n = sum(len(x) for x in V)
            V.append(q[k].reshape(-1, 3))
            F.append(np.arange(k.sum() * 3).reshape(-1, 3) + n)
    if not V:
        return None
    T = BVHTree.FromPolygons(np.concatenate(V).tolist(), np.concatenate(F).tolist())
    D = [T.ray_cast(Vector((g * .9, y, z)), Vector((g, 0, 0)), 5.3)[3] for y in np.arange(y0 - 3.5, y1 + 3.6, .6) for z in (.40, .62)]
    D = [q + .9 for q in D if q is not None]
    if len(D) < 5:
        return None
    x = float(np.percentile(D, 12))
    H = [T.ray_cast(Vector((g * (x + .08), y, 2.0)), Vector((0, 0, -1)), 2.0)[0] for y in np.arange(y0, y1, .5)]
    H = [q[2] for q in H if q is not None]
    return x, float(np.median(H)) if H else .9


def plan_of(car, stop, pt, W, hall, turns=False):
    """what's done at a stop, and when the car is up on its jacks for it. The replay has it up (for new tyres 6 s and longer, for a
    repair much longer) at the end of its stop; a crew has it up as long as they work at it.
    LMU_FORCE_REPAIR=4:nose+wing: car 4 gets a new nose and wing, whatever the replay says (to look at them)."""
    T0, Tgo = stop[0], stop[1]
    up = max(stop[2], key=lambda q: q[1] - q[0]) if stop[2] else (Tgo - .6, Tgo - .6)
    long_ = up[1] - up[0]
    mend = list(stop[5]) if len(stop) > 5 and os.environ.get("LMU_REPAIR", "1") != "0" else []
    force = os.environ.get("LMU_FORCE_REPAIR", "")
    if force.split(":")[0] == str(car.get("id")):
        mend = force.split(":")[1].split("+")
    pt = pt + [0, 0, np.mean([w[2] - w[1][2] for w in W.values()])]
    nm = str(car.get("model"))
    proto = bool(PROTO.search(nm)) or not re.search(r"gt3|gte|gt4|cup|992s|challenge|camaro|c8r|rsr|vantage", nm, re.I) and float(np.percentile(pt[np.abs(pt[:, 0]) < .5][:, 2], 99)) < 1.2
    four = long_ > (30 if mend else 6)
    sides_ = [k for k in ("left", "right") if k in mend]
    mend = bodywork.kinds_for(mend, proto) if mend else []
    done = min(up[1], Tgo - .35)
    if turns:                                                    # (hands off before it's turned, and it's let down after that)
        done = min(done, Tgo - jack.TURN[0] - .25)
    tyres_at = done - 10.4 if mend and four else up[0] if four else Tgo - .6
    trip = bool(mend and four and hall and hall.get("spots") and "tail" in mend and long_ > push.LIFT and os.environ.get("LMU_PUSH", "1") != "0")
    if not mend:
        lifts = [(up[0], done)] if four else []
    elif trip:
        lifts = [(max(up[0], T0 + 1.2), done)]
    elif mend == ["nose"]:
        ready = bodywork.front_times(T0 + .95, proto, not proto)["end"] + .5
        if four:
            lifts = [(T0 + .55, ready), (tyres_at - 1.15, done)] if tyres_at - 1.15 - ready > 6 else [(T0 + .55, done)]
        else:
            lifts = [(T0 + .55, min(ready, Tgo - 1.0))]
    else:
        lifts = [(T0 + .55, done if four else Tgo - .8)]
    ups = lifts or [(Tgo - .6, Tgo - .6)]
    if turns:
        down = Tgo - jack.TURN[1] + .18
        if lifts and lifts[-1][1] > Tgo - jack.TURN[0] - 1.5:
            ups = lifts[:-1] + [(lifts[-1][0], min(lifts[-1][1], Tgo - jack.TURN[0] - .25))]          # (for the crew it's over then)
            lifts = lifts[:-1] + [(lifts[-1][0], down)]
        else:                                                    # (only up for that)
            lifts = lifts + [(Tgo - jack.TURN[0] - .30, down)]
    return types.SimpleNamespace(sides=sides_, mend=mend, proto=proto, four=four, trip=trip, tyres_at=tyres_at, lifts=lifts, ups=ups)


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
    dress.look_up(car.get("id"), objs)
    key, M = str(car.get("id")), hall["M"]
    for i, (x, y, w, sits) in enumerate(hall["spots"]):
        rig, body = crowd_real.actor("Construction_Male_03", False, hall["coll"])
        body.data = suit("Construction_Male_03", c1, c2, key)
        if dress.there():
            dress.put(body)
            dress.arms(body, rig)
        body["lmu_band"] = float(i in (0, 2, 3))
        put_on(rig, lid_for(car, i == 6, c1, c2, key), hall["coll"])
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
        out[id(car)] = dict(M=M, spots=spots, coll=coll, left=L, right=R, deep=deep, people=[])
        if near < 45:
            wide = 1 if R >= L else -1
            X = L if wide > 0 else R
            for x_, y_, w, kinds in ((-wide * (X - .98), rng.uniform(2.6, 4.4), wide * math.pi / 2, ("idle", "talk")), (rng.uniform(-.9, .9), deep - 2.0, math.pi + rng.uniform(-.3, .3), ("idle", "drink")),
                                     (-wide * (X - .95), 1.9, wide * math.pi * .55, ("film",)))[:3 if near < 28 else 2]:
                out[id(car)]["people"].append(casual(coll, M, x_, y_, w, kinds, c, key, rng, q))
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
    return rig, body, x, y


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
