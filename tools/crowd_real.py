"""Real people (Microsoft Rocketbox, MIT) as spectators, marshals and pit crew: scanned bodies and clothes on a skeleton, moving
with recorded motions. models/people/rocketbox.blend holds everybody once; an "actor" is one of them doing one thing, and the
crowd is made of copies of the actors.  LMU_CROWD=0 keeps the game's flat cards."""
import json, math, os, re
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "models", "people", "rocketbox.blend")
RARE = {"Male_Adult_15", "Male_Adult_19", "Male_Adult_21", "Female_Adult_16", "Female_Adult_06", "Female_Adult_10"}
rng = np.random.default_rng(21)
_L = {}
RARE_SHARE = [.12]                                              # (set by the track: crowd3d)


def library():
    if _L:
        return _L
    with bpy.data.libraries.load(LIB, link=False) as (src, dst):
        dst.objects = list(src.objects)
        dst.actions = [a for a in src.actions if a.startswith("rb_")]
        dst.texts = ["rocketbox.json"]
    J = json.loads(dst.texts[0].as_string())
    col = bpy.data.collections.new("lmu_actors")
    bpy.context.scene.collection.children.link(col)
    _L.update(ob={o.name.split(".")[0]: o for o in dst.objects if o}, act={a.name.split(".")[0]: a for a in dst.actions if a}, col=col,
              people={p["name"]: p for p in J["people"]}, clips=J["clips"])
    for m in {s.material for o in dst.objects if o and o.type == "MESH" for s in o.material_slots if s.material}:
        if m.get("part") == "body":
            _dye(m)
    return _L


def _dye(m):
    """clothes (the picture's alpha says where) in other colours, per copy: c_dye = (hue, saturation, brightness)"""
    nt = m.node_tree
    t, bs = nt.nodes.get("tex"), next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if t is None:
        return
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_type, at.attribute_name = "INSTANCER", "c_dye"
    # (nobody set it: 0 0 0 = as it is)
    sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(at.outputs["Vector"], sp.inputs[0])
    hs = nt.nodes.new("ShaderNodeHueSaturation")
    for i, k in enumerate(("Hue", "Saturation", "Value")):
        ad = nt.nodes.new("ShaderNodeMath")
        ad.inputs[1].default_value = .5 if i == 0 else 1.0
        nt.links.new(sp.outputs[i], ad.inputs[0])
        nt.links.new(ad.outputs[0], hs.inputs[k])
    nt.links.new(t.outputs["Color"], hs.inputs["Color"])
    nt.links.new(t.outputs["Alpha"], hs.inputs["Fac"] if "Fac" in hs.inputs else hs.inputs["Factor"])
    nt.links.new(hs.outputs[0], bs.inputs["Base Color"])


def clips(g, *kinds):
    return [c for c in library()["clips"] if c["g"] == g and c["kind"] in kinds]


def play(rig, parts, fps, start=0.0):
    """parts: [(clip, how many times or seconds to fill)], one after the other from `start` seconds (replay time runs at `fps`
    frames a second, slow motion too)."""
    A = library()["act"]
    rig.animation_data_clear()
    ad = rig.animation_data_create()
    at = 1 + start * fps
    for i, (c, secs) in enumerate(parts):
        tr = ad.nla_tracks.new()
        st = tr.strips.new(c["name"], 100000 + i, A[c["name"]])
        k = fps / 30.0
        st.scale = k
        one = c["len"] * k
        st.repeat = max(1.0, secs * fps / one) if secs else 1.0
        length = one * st.repeat
        st.frame_end = 200000 + at + length                     # (moved in two steps: an end must stay behind its start)
        st.frame_start = at
        st.frame_end = at + length
        st.scale = k
        st.extrapolation = "HOLD" if i == 0 else "HOLD_FORWARD"
        if i:
            st.blend_in = min(.25 * fps, length * .3)
        at += length - (min(.25 * fps, length * .3) if i else 0)
    return at


def actor(name, far, coll):
    """(skeleton, body) of one person, new copies"""
    L = library()
    g = L["people"][name]["g"]
    rig = L["ob"]["rig_" + g].copy()
    body = L["ob"][name + ("_far" if far and name + "_far" in L["ob"] else "")].copy()
    for o in (rig, body):
        coll.objects.link(o)
    rig.name = f"lmu_rig_{name}"
    body.name = f"lmu_person_{name}"
    body.parent = rig
    body.matrix_parent_inverse = Matrix()
    for m in body.modifiers:
        if m.type == "ARMATURE":
            m.object = rig
    return rig, body


def cast(kind, count, secs, fps, far, coll):
    """`count` actors doing `kind` of thing, everyone a different person, each somewhere else in the motion"""
    P = library()["people"]
    names = [n for n in P if re.match(r"(Fem|M)ale_Adult", n)]
    w = np.array([.18 if n in RARE else 1.0 for n in names])
    out = []
    order = list(rng.choice(len(names), min(count, len(names)), replace=False, p=w / w.sum()))
    while len(order) < count:
        order.append(int(rng.choice(len(names), p=w / w.sum())))
    for k in order:
        n = names[k]
        g = P[n]["g"]
        rig, body = actor(n, far, coll)
        pre = rng.uniform(0, 14)
        if kind == "upsit" and clips(g, "standup") and clips(g, "sitdown"):       # gets up, cheers, sits down again
            pick = lambda *q: clips(g, *q)[rng.integers(len(clips(g, *q)))]
            t0 = rng.uniform(.5, max(1.0, .6 * secs))
            play(rig, [(pick("sit"), pre + t0), (pick("standup"), 0), (pick("cheer", "clap"), rng.uniform(3, 7)), (pick("sitdown"), 0), (pick("sit"), secs + 5)], fps, -pre)
        else:
            C = clips(g, "sit" if kind == "upsit" else kind) or clips(g, "idle")
            play(rig, [(C[rng.integers(len(C))], secs + pre + 2)], fps, -pre)
        out.append((rig, body, P[n]["tall"], n))
    return out


def dye(n):
    big = rng.random(n) < .35
    h = np.where(big, rng.uniform(-.5, .5, n), rng.normal(0, .025, n))
    return np.stack([h, rng.uniform(-.55, .10, n), rng.uniform(-.45, .22, n)], 1)


def crowd(A, far, road, car_at, fps, frames, looks):
    """A: per person x y z height yaw sits. far: metres as the lens sees it. looks(parent collection, target) -> the node modifier."""
    L = library()
    n = len(A)
    secs = frames / fps
    sit = A[:, 5] > .5
    H = A[:, 3]
    stand_h = np.where(sit, H / .765, H)
    near = far < 26
    kinds = np.empty(n, object)
    s_n, s_p = ["idle", "talk", "film", "clap", "cheer", "drink", "wave"], [.44, .16, .16, .10, .07, .04, .03]
    kinds[~sit] = rng.choice(s_n, (~sit).sum(), p=s_p)
    kinds[sit] = rng.choice(["sit", "upsit"], sit.sum(), p=[.94, .06])
    col = bpy.data.collections.new("lmu_people")
    L["col"].children.link(col)
    hidden = bpy.data.collections.new("lmu_people_rigs")
    L["col"].children.link(hidden)
    col.hide_render = col.hide_viewport = hidden.hide_render = True          # (only their copies show)
    index = np.zeros(n, int)
    size = np.ones(n)
    total = 0
    bodies = []
    for nr in (True, False):
        for k in s_n + ["sit", "upsit"]:
            g = np.flatnonzero((near == nr) & (kinds == k))
            if not len(g):
                continue
            c = int(min(len(g), {"sit": 26, "idle": 16, "upsit": 5}.get(k, 8) * (1.6 if nr else 1)))
            C = cast(k, c, secs, fps, not nr, hidden)
            w = np.array([RARE_SHARE[0] if C[j][3] in RARE else 1.0 for j in range(c)])
            q = np.floor(w / w.sum() * len(g)).astype(int)           # everyone about as often, the rare ones less
            who = np.repeat(np.arange(c), q)
            who = rng.permutation(np.r_[who, rng.choice(c, len(g) - len(who), p=w / w.sum())])
            for j, (rig, body, tall, _n) in enumerate(C):
                body.name = f"lmu_p{total + j:04d}"
                hidden.objects.unlink(body)
                col.objects.link(body)
            index[g] = total + who
            size[g] = np.clip(stand_h[g] / np.array([C[j][2] for j in who]), .86, 1.08)
            total += c
            bodies += [x[1] for x in C]
    data = dict(first=index.astype(float), yaw=A[:, 4] + rng.normal(0, .10, n), turn=np.where(sit, rng.uniform(.05, .35, n), rng.uniform(.15, .7, n)), size=size)
    return col, hidden, data, dye(n), total


def walkers(P, H, road, ground, fps, frames, coll, most=70):
    """People on their way along the back of the crowd: P where someone stood (and is taken out), walking beside the track.
    Returns which of P walk."""
    secs = frames / fps
    pick = rng.permutation(len(P))
    used = []
    for i in pick:
        if len(used) >= most:
            break
        d = np.linalg.norm(road - P[i, :2], axis=1)
        j = int(d.argmin())
        near_ = road[np.linalg.norm(road - road[j], axis=1) < 25]
        if len(near_) < 3:
            continue
        ax = np.linalg.svd(near_ - near_.mean(0), full_matrices=False)[2][0]
        ax = ax * rng.choice([-1, 1])
        if rng.random() < .3:                                    # some go away from the track
            ax = (P[i, :2] - road[j]) / max(1e-6, d[j])
        names = [n for n in library()["people"] if re.match(r"(Fem|M)ale_Adult", n) and n not in RARE]
        nm = names[rng.integers(len(names))]
        g = library()["people"][nm]["g"]
        C = [c for c in clips(g, "walk") if c["speed"] > .8]
        c = C[rng.integers(len(C))]
        v = c["speed"] * rng.uniform(.95, 1.1)
        # as far as there's nothing in the way: no road, no fence, no wall, no step. Then he turns round and walks back
        step, need = .6, v * secs + .6

        def free(way):
            out, q, z = [], P[i, :2], float(P[i, 2])
            while len(out) * step < need:
                q1 = q + way * step
                z1 = float(ground(np.array([[*q1, z + .5]]))[0])
                if not np.isfinite(z1) or abs(z1 - z) > .24 or abs(z1 - P[i, 2]) > 3.0 or np.linalg.norm(road - q1, axis=1).min() < 9:
                    break
                if getattr(ground, "crosses", None) and ground.crosses(np.array([[*q, z], [*q1, z1]])):
                    break
                out.append((*q1, z1))
                q, z = q1, z1
            return out
        z0 = float(ground(np.array([[*P[i, :2], P[i, 2] + .5]]))[0])
        if not np.isfinite(z0):
            continue
        S = np.array(free(-ax)[::-1] + [(*P[i, :2], z0)] + free(ax))
        if (len(S) - 1) * step < min(9.0, need * .9):
            continue
        rig, body = actor(nm, True, coll)
        play(rig, [(c, secs + 3)], fps, -rng.uniform(0, 1))
        rig.rotation_mode = "XYZ"
        s = float(np.clip(H[i] / library()["people"][nm]["tall"], .9, 1.06))
        rig.scale = (s, s, s)
        # (the walk plays in the skeleton's bones, the way it goes is on the skeleton itself)
        ho = bpy.data.objects.new("lmu_walk_path", None)
        coll.objects.link(ho)
        j, way, now, yaw = int(rng.integers(len(S))), 1, 0.0, math.atan2(ax[0], -ax[1])
        if j == len(S) - 1:
            way, yaw = -1, yaw + math.pi
        ho.rotation_euler = (0, 0, yaw)
        ho.keyframe_insert("rotation_euler", index=2, frame=1)
        while True:
            ho.location = S[j]
            ho.keyframe_insert("location", frame=1 + now * fps)
            if now > secs + .5:
                break
            if not 0 <= j + way < len(S):                        # round he goes
                ho.keyframe_insert("rotation_euler", index=2, frame=1 + max(0, now - .45) * fps)
                way, yaw = -way, yaw + math.pi * rng.choice([-1, 1])
                ho.rotation_euler = (0, 0, yaw)
                ho.keyframe_insert("rotation_euler", index=2, frame=1 + (now + .45) * fps)
            j += way
            now += step / v
        _linear(ho)
        rig.parent = ho
        used.append(i)
    return used


def _linear(o):
    import car_life
    for f in car_life.curves(o):
        f.keyframe_points.foreach_set("interpolation", np.full(len(f.keyframe_points), 1, np.int32))
        f.update()


# ------------------------------------------------------------------ marshals
def _suit(name, colour, key, shade=(3.2, .25)):
    """the overalls of `name` in another colour (its picture's light and dark kept)"""
    L = library()
    out = []
    for m in [s.material for s in L["ob"][name].material_slots]:
        if m is None or m.get("part") not in ("body",):
            out.append(m)
            continue
        k = bpy.data.materials.get(f"lmu_suit_{key}")
        if k is None:
            k = m.copy()
            k.name = f"lmu_suit_{key}"
            nt = k.node_tree
            t, bs = nt.nodes["tex"], next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            bw = nt.nodes.new("ShaderNodeRGBToBW")
            nt.links.new(t.outputs["Color"], bw.inputs[0])
            sc = nt.nodes.new("ShaderNodeMath")
            sc.operation = "MULTIPLY_ADD"
            sc.inputs[1].default_value, sc.inputs[2].default_value = shade
            nt.links.new(bw.outputs[0], sc.inputs[0])
            v = nt.nodes.new("ShaderNodeVectorMath")
            v.operation = "SCALE"
            v.inputs[0].default_value = colour
            nt.links.new(sc.outputs[0], v.inputs["Scale"])
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type = "RGBA"
            nt.links.new(t.outputs["Alpha"], mx.inputs["Factor"])
            nt.links.new(t.outputs["Color"], mx.inputs["A"])
            nt.links.new(v.outputs[0], mx.inputs["B"])
            nt.links.new(mx.outputs["Result"], bs.inputs["Base Color"])
        out.append(k)
    return out


def wear(body, mats):
    body.data = body.data.copy()
    for i, m in enumerate(mats):
        if m is not None and i < len(body.data.materials):
            body.data.materials[i] = m


def shoes(body, mats, boots, top=.095):
    """what's lower than that on the overalls is his boots"""
    me = body.data
    n = len(me.materials)
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    z = v[:, 2] if np.ptp(v[:, 2]) > np.ptp(v[:, 1]) else v[:, 1]
    z = (z - z.min()) / max(1e-6, np.ptp(z)) * 1.8
    lv, lt = np.empty(len(me.loops), np.int32), np.empty(len(me.polygons), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    me.polygons.foreach_get("loop_total", lt)
    c = np.bincount(np.repeat(np.arange(len(lt)), lt), z[lv], len(lt)) / lt
    mi = np.empty(len(lt), np.int32)
    me.polygons.foreach_get("material_index", mi)
    for i, (a, b) in enumerate(zip(mats, boots)):
        if a is not b and a is not None:
            me.materials.append(b)
            mi[(mi == i) & (c < top)] = len(me.materials) - 1
    me.polygons.foreach_set("material_index", mi)
    me.update()


def swing_flag(rig, t0, secs, fps):
    """The right arm waves a flag from t0 on, whatever the rest of the body does: big sideways swings in front of the head."""
    B = rig.data.bones
    need = ["Bip01 R Clavicle", "Bip01 R UpperArm", "Bip01 R Forearm", "Bip01 R Hand"]
    if any(b not in B for b in need):
        return
    R0 = {b: np.array(B[b].matrix_local)[:3, :3] for b in need}
    way = {b: R0[b][:, 1] for b in need}                        # (a bone points along its own y)

    def turn(a, b):
        a, b = Vector(a), Vector(b)
        return np.array(a.rotation_difference(b).to_matrix())
    ac = bpy.data.actions.new("lmu_flag_swing")
    slot = ac.slots.new(id_type="OBJECT", name="rig")
    bag = ac.layers.new("L").strips.new(type="KEYFRAME").channelbags.new(slot)
    T = np.arange(0, secs + .1, 1 / 15)
    w = 2 * math.pi * rng.uniform(.85, 1.1)
    Q = {b: [] for b in need[1:]}
    for t in T:
        s_ = math.sin(w * t)
        up = np.array([-.50 + .22 * s_, -.62, .30 + .16 * abs(math.cos(w * t))])
        fo = np.array([-.10 + .72 * math.sin(w * t - .35), -.38, .82])
        ha = np.array([-.05 + 1.0 * math.sin(w * t - .75), -.30, .80])
        W = {need[0]: R0[need[0]]}
        for b, d, par in ((need[1], up, need[0]), (need[2], fo, need[1]), (need[3], ha, need[2])):
            W[b] = turn(way[b], d / np.linalg.norm(d)) @ R0[b]
            L = (W[par] @ R0[par].T @ R0[b]).T @ W[b]
            q = np.array(tuple(Matrix(L.tolist()).to_quaternion()))
            if Q[b] and q @ Q[b][-1] < 0:
                q = -q
            Q[b].append(q)
    for b, q in Q.items():
        q = np.array(q)
        for c in range(4):
            fc = bag.fcurves.new(f'pose.bones["{b}"].rotation_quaternion', index=c)
            fc.keyframe_points.add(len(T))
            co = np.empty(2 * len(T), np.float32)
            co[0::2], co[1::2] = T * fps, q[:, c]
            fc.keyframe_points.foreach_set("co", co)
            fc.keyframe_points.foreach_set("interpolation", [1] * len(T))
            fc.update()
    tr = rig.animation_data.nla_tracks.new()
    st = tr.strips.new("flag", int(max(1, round(1 + t0 * fps))), ac)
    st.blend_in = min(.45 * fps, st.frame_end - st.frame_start)
    st.extrapolation = "HOLD_FORWARD"


def flag_mesh():
    me = bpy.data.meshes.get("lmu_yellow_flag")
    if me:
        return me
    nx, nz = 16, 11
    v = [(0.0, -.02 - .80 * i / (nx - 1), .95 - .62 * j / (nz - 1)) for j in range(nz) for i in range(nx)]
    f = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(nz - 1) for i in range(nx - 1)]
    k = len(v)
    an = np.arange(6) * math.pi / 3
    v += [(.012 * math.cos(a), .012 * math.sin(a), z) for z in (-.12, .97) for a in an]
    f += [(k + i, k + (i + 1) % 6, k + 6 + (i + 1) % 6, k + 6 + i) for i in range(6)]
    me = bpy.data.meshes.new("lmu_yellow_flag")
    me.from_pydata(v, [], f)
    for nm, c, r in (("lmu_flag_yellow", (.95, .62, .01, 1), .7), ("lmu_flag_stick", (.5, .45, .38, 1), .5)):
        m = bpy.data.materials.new(nm)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = c, r
        if "yellow" in nm:
            b.inputs["Subsurface Weight"].default_value = 0
        me.materials.append(m)
    mi = np.zeros(len(f), np.int32)
    mi[-6:] = 1
    me.polygons.foreach_set("material_index", mi)
    return me


def marshals(track_objs, car_at, view, fps, frames, hits, ground=None):
    """The game's stiff marshals become real people in orange overalls: they stand about, look after the cars, and wave yellow at
    a crash near them. hits: [(frame, place)]"""
    secs = frames / fps
    L = library()
    coll = bpy.data.collections.new("lmu_marshals")
    L["col"].children.link(coll)
    done = 0
    who = ("Construction_Male_03", "Construction_Male_01")
    mats = [_suit(who[0], (.80, .16, .02), "marshal0"), _suit(who[1], (.80, .16, .02), "marshal1", (.8, .62))]      # (his shirt is checked)
    boots = [_suit(w, (.035, .032, .03), f"marshal{i}_boots") for i, w in enumerate(who)]
    for o in list(track_objs):
        try:
            if o.type != "MESH" or not re.search(r"(corner|flag|safety|starter)worker|marshal_(?!booth|post|light)", o.name, re.I) or o.hide_render:
                continue
        except ReferenceError:
            continue
        b = np.array([tuple(o.matrix_world @ Vector(c)) for c in o.bound_box])
        s = b.max(0) - b.min(0)
        if not 1.2 < s[2] < 6 or max(s[:2]) > 2.6 or not len(o.data.vertices):
            continue
        b = np.empty(len(o.data.vertices) * 3, np.float32)       # (some have spare flags lying two metres under the ground)
        o.data.vertices.foreach_get("co", b)
        M = np.array(o.matrix_world)
        b = b.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        z = np.sort(b[:, 2])
        k = int(np.diff(z).argmax())
        if z[k + 1] - z[k] > .8 and k < len(z) / 2:
            b = b[b[:, 2] > z[k] + .01]
        if not 1.2 < np.ptp(b[:, 2]) < 3.2:
            continue
        mid = (b.min(0) + b.max(0)) / 2
        if view(mid[None])[0] > 260:
            continue
        o.hide_render = True
        flag = not re.search(r"safety|starter", o.name, re.I)     # two at a post: one has the flag, the other one looks out with him
        w = 0 if flag else 1
        rig, body = actor(who[w], view(mid[None])[0] > 40, coll)
        wear(body, mats[w])
        shoes(body, mats[w], boots[w], (.075, .095)[w])
        rig.rotation_mode = "XYZ"
        i0 = len(car_at) // 2
        yaw = math.atan2(car_at[i0][0] - mid[0], -(car_at[i0][1] - mid[1]))
        rig.location = (mid[0], mid[1], b[:, 2].min())
        rig.scale = (1.0,) * 3
        near = [f for f, p in hits if np.linalg.norm(np.array(p)[:2] - mid[:2]) < 260]
        I, W = clips("m", "idle"), clips("m", "wave")
        pre = rng.uniform(0, 12)
        c = I[rng.integers(len(I))]
        if near and flag:
            t = min(near) / fps + rng.uniform(.7, 1.6)
            play(rig, [(c, secs + pre + 2)], fps, -pre)
            swing_flag(rig, t, max(.5, secs - t + 1), fps)
            fl = bpy.data.objects.new("lmu_marshal_flag", flag_mesh())
            coll.objects.link(fl)
            fl.parent, fl.parent_type, fl.parent_bone = rig, "BONE", "Bip01 R Hand"
            bn = rig.data.bones["Bip01 R Hand"]
            # the stick lies across the palm; a bone's children count from its end
            fl.matrix_parent_inverse = Matrix()
            fl.location = (0, -bn.length * .35, 0)
            fl.rotation_euler = (-math.pi / 2, 0, 0)            # the stick goes on where the hand points
            wave_cloth(fl, fps, frames)
            for f, h in ((1, True), (int(1 + (t - .4) * fps), False)):
                fl.hide_render = h
                fl.keyframe_insert("hide_render", frame=max(1, f))
        else:
            T = clips("m", "talk")
            c = T[rng.integers(len(T))] if near and T else c      # (he's on the radio about it)
            play(rig, [(c, secs + pre + 2)], fps, -pre)
        step = max(1, len(car_at) // 60)
        a = np.unwrap([math.atan2(p[0] - mid[0], -(p[1] - mid[1])) for p in car_at])
        a = yaw + np.clip((a - a[i0]) * .6, -.8, .8)
        for i in range(0, len(a), step):
            rig.rotation_euler = (0, 0, float(a[i]))
            rig.keyframe_insert("rotation_euler", frame=i + 1)
        done += 1
    if done:
        print(f"marshals: {done} real ones", flush=True)
    return done


def wave_cloth(fl, fps, frames):
    """a flag flapping: two waves running out along it"""
    fl.data = fl.data.copy()
    n = len(fl.data.vertices)
    co = np.empty(n * 3, np.float32)
    fl.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    x = np.where(co[:, 2] > .3, -co[:, 1], 0)
    x[-12:] = 0
    fl.shape_key_add(name="Basis")
    fr = np.arange(1, frames + 1, max(1, int(fps / 30)))
    for k, (q, w, a) in enumerate(((9.0, 11.0, .10), (15.0, 17.0, .045))):
        for ph in (0, 1):
            sk = fl.shape_key_add(name=f"w{k}{ph}")
            d = co.copy()
            d[:, 0] += a * (x / .8) ** .8 * np.sin(q * x + ph * math.pi / 2 + co[:, 2] * 2)
            d[:, 2] -= .12 * x * (ph == 0) * (k == 0)
            sk.data.foreach_set("co", d.ravel())
            sk.slider_min = -1
            for f in fr:
                sk.value = float((math.cos if ph == 0 else math.sin)(-w * (f - 1) / fps)) if not (ph == 0 and False) else 0
                sk.keyframe_insert("value", frame=float(f))
