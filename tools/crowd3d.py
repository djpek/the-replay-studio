"""3D spectators instead of LMU's flat cards: every card is one person, so each gets a real one (crowd_real.py) in the same place,
of the same height, facing the track. They sit, stand, film, clap, wave, get up, and turn after the cars.
LMU_CROWD=0 keeps the cards, LMU_CROWD_MAX = how many at most (the nearest as the lens sees it)."""
import json, math, os, re
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = re.compile(r"^(crowd|spectator|people|tso_crowd|audience)", re.I)
rng = np.random.default_rng(11)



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
    index = attr("first")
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
    e = N("ShaderNodeCombineXYZ")
    # (figures look along -y, yaw counts from there)
    L(math_("ADD", yaw, off), e.inputs["Z"])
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


def add_crowd(shot, track_objs, view, car_at, road=None, ground=None):
    """`view`(points Nx3) -> how far off each looks through the lens at its nearest (metres of a normal lens), inf if never seen.
    `car_at`: per frame, the place of the car people look at."""
    import crowd_real
    if os.environ.get("LMU_CROWD", "1") == "0" or not os.path.exists(crowd_real.LIB):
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
    fps = float(shot.get("fps") or 30)
    frames = int(shot["frame_count"])
    if ground is not None:                                      # one flat card has several people on it: on a slope each gets down (or up) to the grass
        st = np.flatnonzero(A[:, 5] < .5)
        if len(st):
            z = ground(A[st, :3] + [0, 0, .35]) - A[st, 2]
            on = np.isfinite(z) & (z > -1.6) & (z < .3)
            A[st[on], 2] += z[on]
            print(f"crowd: {on.sum()} of {len(st)} standing ones set on the ground, {np.percentile(z[on], 5) if on.any() else 0:.2f} to {np.percentile(z[on], 95) if on.any() else 0:.2f} m", flush=True)
    # some are on their way somewhere: along the stand, or leaving
    if ground is not None:
        st = np.flatnonzero((A[:, 5] < .5) & (far[keep] < 160))
        if len(st) > 30:
            coll = bpy.data.collections.new("lmu_walkers")
            crowd_real.library()["col"].children.link(coll)
            crowd_real.library()["col"].hide_render = False
            w = crowd_real.walkers(A[st, :3], A[st, 3], R, ground, fps, frames, coll, min(70, len(st) // 12))
            out = np.ones(len(A), bool)
            out[st[w]] = False
            A, keep = A[out], keep[out]
            print(f"crowd: {len(w)} walking about", flush=True)
    gulf = re.search(r"qatar|lusail|losail|bahrain|sakhir", str(shot.get("track_name")) + str(shot.get("replay")), re.I)
    crowd_real.RARE_SHARE[0] = 1.6 if gulf else .12
    col, hidden, data, cols, k = crowd_real.crowd(A, far[keep], R, car_at, fps, frames, None)
    cols = dict(c_dye=cols)
    n = len(A)
    print(f"crowd: {k} actors play {n} people", flush=True)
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
