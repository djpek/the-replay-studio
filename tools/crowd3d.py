"""3D spectators instead of LMU's flat cards: every card is one person, so each gets a figure (tools/people.py) in the same place,
of the same height, facing the same way. They sit, stand, film, clap, wave and turn after the cars. One copy of each pose is in
memory; the people are instances. Marshals (already 3D in the game) turn after the cars too.
LMU_CROWD=0 keeps the cards, LMU_CROWD_MAX = how many at most (the nearest as the lens sees it)."""
import json, math, os, re
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "..", "models", "people", "people.npz")
CARD = re.compile(r"^(crowd|spectator|people|tso_crowd|audience)", re.I)
PARTS = ("skin", "hair", "top", "legs", "shoe", "hat", "dark")
rng = np.random.default_rng(11)

TOPS = np.array([[.02, .02, .025]] * 4 + [[.10, .11, .13], [.22, .23, .25], [.62, .62, .60], [.70, .70, .68], [.55, .57, .60], [.02, .035, .09], [.03, .05, .15],
                 [.06, .13, .30], [.12, .22, .38], [.38, .02, .02], [.50, .03, .025], [.28, .02, .05], [.42, .15, .03], [.45, .31, .06], [.05, .10, .05], [.09, .13, .06],
                 [.20, .15, .09], [.33, .26, .17], [.45, .10, .18], [.12, .05, .15]])
LEGS = np.array([[.025, .035, .07]] * 4 + [[.05, .07, .13]] * 3 + [[.015, .015, .018]] * 3 + [[.08, .085, .09], [.22, .18, .12], [.12, .10, .07]])
SKIN = np.array([[.55, .33, .23], [.60, .38, .27], [.48, .28, .18], [.38, .21, .13], [.24, .12, .07], [.12, .06, .035]])
HAIR = np.array([[.012, .008, .006]] * 3 + [[.035, .018, .009], [.08, .04, .018], [.035, .018, .009], [.16, .095, .042], [.24, .23, .22]])
HATS = np.array([[.02, .02, .025], [.03, .05, .15], [.45, .03, .025], [.62, .62, .60], [.02, .02, .025], [.05, .10, .05], [.10, .11, .13]])


def cards(o, mats):
    """Every card of a mesh: middle of its foot, height, the way it faces, whether it sits."""
    me = o.data
    n = len(me.polygons)
    mi = np.empty(n, np.int32)
    me.polygons.foreach_get("material_index", mi)
    f = np.flatnonzero(np.isin(mi, list(mats)))
    if not len(f):
        return None
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(o.matrix_world)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    ls, lt = np.empty(n, np.int32), np.empty(n, np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    vi = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vi)
    # corners at the same place are the same corner; faces that share one are one card
    _, key = np.unique(np.round(co * 500).astype(np.int64), axis=0, return_inverse=True)
    key = key.ravel()
    up = {}

    def root(a):
        while up.setdefault(a, a) != a:
            up[a] = up[up[a]]
            a = up[a]
        return a
    for i in f:
        c = [root(int(key[v])) for v in vi[ls[i]:ls[i] + lt[i]]]
        for x in c[1:]:
            up[root(x)] = root(c[0])
    G = {}
    for i in f:
        G.setdefault(root(int(key[vi[ls[i]]])), []).append(i)
    nr = np.empty(n * 3)
    me.polygons.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3) @ M[:3, :3].T
    out = []
    for fs in G.values():
        p = np.concatenate([co[vi[ls[i]:ls[i] + lt[i]]] for i in fs])
        lo, hi = p.min(0), p.max(0)
        w = np.linalg.norm(hi[:2] - lo[:2])
        if not .7 < hi[2] - lo[2] < 2.6 or w > 1.8:
            continue                                       # a whole row painted on one card: left as it is
        foot = p[p[:, 2] < lo[2] + .15].mean(0)
        k = nr[fs[0]]
        out.append((foot[0], foot[1], lo[2], hi[2] - lo[2], math.atan2(k[0], -k[1]), mats[mi[fs[0]]], fs))
    return out


def _material(part):
    m = bpy.data.materials.new("lmu_people_" + part)
    m.use_nodes = True
    nt = m.node_tree
    bs = nt.nodes["Principled BSDF"]
    bs.inputs["Roughness"].default_value = {"skin": .52, "hair": .42, "dark": .25, "shoe": .5}.get(part, .85)
    if part in ("dark", "shoe"):
        bs.inputs["Base Color"].default_value = (.012, .012, .014, 1) if part == "dark" else (.05, .045, .04, 1)
        return m
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_type, at.attribute_name = "INSTANCER", "c_" + part
    col = at.outputs["Color"]
    if part in ("top", "legs"):
        # folds, and on some tops a print or stripes
        tc = nt.nodes.new("ShaderNodeTexCoord")
        no = nt.nodes.new("ShaderNodeTexNoise")
        no.inputs["Scale"].default_value = 11.0
        no.inputs["Detail"].default_value = 2.0
        nt.links.new(tc.outputs["Object"], no.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = .55, .05
        nt.links.new(no.outputs["Fac"] if "Fac" in no.outputs else no.outputs[0], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bs.inputs["Normal"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        nt.links.new(no.outputs[0], mr.inputs["Value"])
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = .3, .7
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = .62, 1.25
        mx = nt.nodes.new("ShaderNodeVectorMath")
        mx.operation = "SCALE"
        nt.links.new(col, mx.inputs[0])
        nt.links.new(mr.outputs[0], mx.inputs["Scale"])
        col = mx.outputs[0]
        bs.inputs["Sheen Weight"].default_value = .15
    nt.links.new(col, bs.inputs["Base Color"])
    return m


def _library():
    z = np.load(NPZ)
    acts = json.loads(str(z["actions"]))
    names = list(acts)
    col = bpy.data.collections.new("lmu_people")
    bpy.context.scene.collection.children.link(col)
    col.hide_render = col.hide_viewport = True
    mats = [_material(p) for p in PARTS]
    V, F, L = z["v"], z["f"].astype(np.int32), z["l"].astype(np.int32)
    first = {}
    for k, (b, a, f, v0, nv, f0, nf) in enumerate(z["table"].tolist()):
        me = bpy.data.meshes.new(f"people_{k:04d}")
        me.vertices.add(nv)
        me.vertices.foreach_set("co", V[v0:v0 + nv].ravel())
        me.loops.add(nf * 3)
        me.loops.foreach_set("vertex_index", F[f0:f0 + nf].ravel())
        me.polygons.add(nf)
        me.polygons.foreach_set("loop_start", np.arange(nf, dtype=np.int32) * 3)
        me.polygons.foreach_set("material_index", L[f0:f0 + nf])
        me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
        for m in mats:
            me.materials.append(m)
        me.update()
        ob = bpy.data.objects.new(me.name, me)
        col.objects.link(ob)
        first.setdefault((b, names[a]), k)
    return col, first, acts, z["heights"]


def _nodes(ob, col, target, fps):
    ng = bpy.data.node_groups.new("lmu_people", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")

    def attr(name, kind="FLOAT"):
        n = N("GeometryNodeInputNamedAttribute")
        n.data_type = kind
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def math_(op, a, b=None, c=None):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]
    t = N("GeometryNodeInputSceneTime").outputs["Seconds"]
    ph = math_("FRACT", math_("ADD", math_("MULTIPLY", t, attr("rate")), attr("phase")))
    index = math_("ADD", attr("first"), math_("FLOOR", math_("MULTIPLY", ph, attr("count"))))
    # after the car: as far as they turn without moving their feet
    tn = N("GeometryNodeObjectInfo")
    tn.transform_space = "ORIGINAL"
    tn.inputs["Object"].default_value = target
    d = N("ShaderNodeVectorMath")
    d.operation = "SUBTRACT"
    L(tn.outputs["Location"], d.inputs[0])
    L(N("GeometryNodeInputPosition").outputs[0], d.inputs[1])
    s = N("ShaderNodeSeparateXYZ")
    L(d.outputs[0], s.inputs[0])
    want = math_("ARCTAN2", s.outputs["X"], math_("MULTIPLY", s.outputs["Y"], -1.0))
    yaw = attr("yaw")
    off = math_("WRAP", math_("SUBTRACT", want, yaw), math.pi, -math.pi)
    lim = attr("turn")
    off = math_("MINIMUM", math_("MAXIMUM", math_("MULTIPLY", off, .6), math_("MULTIPLY", lim, -1.0)), lim)
    sway = math_("MULTIPLY", math_("SINE", math_("ADD", math_("MULTIPLY", t, attr("swing")), math_("MULTIPLY", attr("phase"), 40.0))), 1.0)
    e = N("ShaderNodeCombineXYZ")
    L(math_("MULTIPLY", sway, .012), e.inputs["X"])
    L(math_("MULTIPLY", sway, .016), e.inputs["Y"])
    # (figures look along -y, yaw counts from there)
    L(math_("ADD", math_("ADD", yaw, off), math_("MULTIPLY", sway, .05)), e.inputs["Z"])
    er = N("FunctionNodeEulerToRotation")
    L(e.outputs[0], er.inputs[0])
    ci = N("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = col
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    ip = N("GeometryNodeInstanceOnPoints")
    ip.inputs["Pick Instance"].default_value = True
    L(gi.outputs[0], ip.inputs["Points"])
    L(ci.outputs[0], ip.inputs["Instance"])
    L(index, ip.inputs["Instance Index"])
    L(er.outputs[0], ip.inputs["Rotation"])
    L(attr("size"), ip.inputs["Scale"])
    L(ip.outputs[0], go.inputs[0])
    md = ob.modifiers.new("people", "NODES")
    md.node_group = ng


def add_crowd(shot, track_objs, view, car_at, road=None):
    """`view`(points Nx3) -> how far off each looks through the lens at its nearest (metres of a normal lens), inf if never seen.
    `car_at`: per frame, the place of the car people look at."""
    # (off until the people look real: LMU_CROWD=1 turns them on)
    if os.environ.get("LMU_CROWD", "0") == "0" or not os.path.exists(NPZ):
        return None
    P, src = [], []
    for o in track_objs:
        if o.type != "MESH" or not o.data.polygons:
            continue
        mats = {}
        for i, m in enumerate(o.data.materials):
            if m and CARD.match(m.name) and not re.search(r"building|stand|barrier|bridge|fence", m.name, re.I):
                mats[i] = "sit" in m.name.lower()
        if not mats:
            continue
        for c in cards(o, mats) or ():
            P.append(c[:6])
            src.append((o, c[6]))
    if not P:
        return None
    A = np.array(P, float)
    far = view(A[:, :3] + [0, 0, 1.0])
    cap = int(os.environ.get("LMU_CROWD_MAX", "6000"))
    keep = np.flatnonzero(far < float(os.environ.get("LMU_CROWD_M", "260")))
    keep = keep[np.argsort(far[keep])][:cap]
    print(f"crowd: {len(A)} spectators on this track, {len(keep)} of them in 3D", flush=True)
    if not len(keep):
        return None
    # their cards go
    drop = {}
    for k in keep:
        o, fs = src[k]
        drop.setdefault(o.name, []).extend(int(f) for f in fs)
    import bmesh
    for name, fs in drop.items():
        o = bpy.data.objects[name]
        if o.data.users > 1:
            o.data = o.data.copy()
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[f] for f in sorted(set(fs))], context="FACES")
        bm.to_mesh(o.data)
        bm.free()
    col, first, acts, tall = _library()
    A = A[keep]
    # a card shows from both sides, so its own direction says nothing: they face the track
    R = np.asarray(road if road is not None and len(road) else car_at, float)[:, :2]
    _, u = np.unique(np.round(R / 4), axis=0, return_index=True)
    R = R[u]
    for i in range(len(A)):
        d = R - A[i, :2]
        j = int((d ** 2).sum(1).argmin())
        if math.sin(A[i, 4]) * d[j, 0] - math.cos(A[i, 4]) * d[j, 1] < 0:
            A[i, 4] += math.pi
    n = len(A)
    sit = A[:, 5] > .5
    H = A[:, 3]
    stand_h = np.where(sit, H / .765, H)
    kid = stand_h < 1.52
    body = np.where(kid, 5, rng.choice([0, 0, 1, 1, 2, 3, 3, 4], n))
    s_names, s_p = ["idle", "pockets", "crossed", "film", "clap", "wave", "cheer"], [.30, .22, .17, .17, .06, .05, .03]
    t_names, t_p = ["sit", "sitlean", "sitfilm", "sitclap", "sitcheer"], [.47, .27, .13, .09, .04]
    act = [t_names[rng.choice(5, p=t_p)] if s else s_names[rng.choice(7, p=s_p)] for s in sit]
    fr = np.array([first[int(b), a] for b, a in zip(body, act)])
    cnt = np.array([acts[a][1] for a in act])
    loop = np.array([acts[a][2] for a in act])
    live = cnt > 4
    phase = rng.random(n)
    # the quiet ones stay in one pose and sway; the others run through theirs
    first_ = np.where(live, fr, fr + (phase * cnt).astype(int))
    data = dict(first=first_, count=np.where(live, cnt, .001), rate=np.where(live, 1 / (loop * rng.uniform(.85, 1.2, n)), 0.0), phase=phase,
                yaw=A[:, 4] + rng.normal(0, .12, n), turn=np.where(sit, rng.uniform(.1, .55, n), rng.uniform(.2, .9, n)), swing=rng.uniform(.5, 1.3, n),
                size=np.clip(stand_h / tall[body], .8, 1.2))
    vary = lambda pal: np.clip(pal[rng.integers(0, len(pal), n)] * rng.uniform(.75, 1.25, (n, 1)), 0, .85)
    cols = dict(c_top=vary(TOPS), c_legs=vary(LEGS), c_skin=vary(SKIN), c_hair=vary(HAIR), c_hat=vary(HATS))
    me = bpy.data.meshes.new("lmu_crowd")
    me.vertices.add(n)
    me.vertices.foreach_set("co", A[:, :3].astype(np.float32).ravel())
    for k, v in data.items():
        me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", v.astype(np.float32))
    for k, v in cols.items():
        me.attributes.new(k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", v.astype(np.float32).ravel())
    ob = bpy.data.objects.new("lmu_crowd", me)
    bpy.context.scene.collection.objects.link(ob)
    tg = bpy.data.objects.new("lmu_crowd_looks_at", None)
    bpy.context.scene.collection.objects.link(tg)
    step = max(1, len(car_at) // 400)
    for i in list(range(0, len(car_at), step)) + [len(car_at) - 1]:
        tg.location = car_at[i]
        tg.keyframe_insert("location", frame=i + 1)
    _nodes(ob, col, tg, shot.get("fps") or 30)
    ob["lmu_near_m"] = float(far[keep].min())
    return ob


def marshals_look(track_objs, car_at, view):
    """The marshals, starter and photographers standing there in 3D follow the cars with their body."""
    n = 0
    step = max(1, min(6, len(car_at) // 60 or 1))
    for o in track_objs:
        if o.type != "MESH" or not re.search(r"(corner|starter|flag)worker|marshal_|photograph|cameraman", o.name, re.I) or o.animation_data or o.parent:
            continue
        b = np.array([tuple(o.matrix_world @ __import__("mathutils").Vector(c)) for c in o.bound_box])
        size = b.max(0) - b.min(0)
        if not 1.2 < size[2] < 3.2 or max(size[:2]) > 2.6:
            continue
        mid = (b.min(0) + b.max(0)) / 2
        if view(mid[None])[0] > 260:
            continue
        piv = bpy.data.objects.new(o.name + "_turn", None)
        piv.location = (mid[0], mid[1], b[:, 2].min())
        bpy.context.scene.collection.objects.link(piv)
        W = o.matrix_world.copy()
        o.parent = piv
        o.matrix_parent_inverse = __import__("mathutils").Matrix.Translation(-piv.location)
        o.matrix_world = W
        ang = np.unwrap([math.atan2(p[0] - mid[0], -(p[1] - mid[1])) for p in car_at])
        ang = ang - ang[len(ang) // 2]
        k = np.ones(9) / 9
        ang = np.convolve(np.pad(np.clip(ang * .55, -.6, .6), 4, mode="edge"), k, "valid") if len(ang) > 9 else np.clip(ang * .55, -.6, .6)
        ph = rng.random() * 6
        for i in range(0, len(ang), step):
            piv.rotation_euler = (0, .012 * math.sin(i / 30 * 1.1 + ph), float(ang[i]) + .03 * math.sin(i / 30 * .8 + ph))
            piv.keyframe_insert("rotation_euler", frame=i + 1)
        n += 1
    if n:
        print(f"marshals: {n} turn after the cars", flush=True)
