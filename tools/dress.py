"""dress.py: what the pit crews wear. LMU's own race suit, hung on the walking body, with gloves, boots, pads, belt and radio, and its helmet
(models/lmu/crew.blend, made from the game's files on this computer), in the colours the team's drivers wear."""
import os, re
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CREW = next((p for p in (os.path.join(os.path.dirname(HERE), "models", "lmu", "crew.blend"), os.path.join(HERE, "crew.blend")) if os.path.exists(p)), "")
PICS = {}                                                        # {car: (overalls, helmet)}


def there():
    """(overalls, helmet) as meshes, or None"""
    a, h = bpy.data.meshes.get("lmu_crew"), bpy.data.meshes.get("lmu_crew_helmet")
    if a is None and CREW and os.environ.get("LMU_CREW", "1") != "0":
        with bpy.data.libraries.load(CREW) as (src, dst):
            dst.meshes = [q for q in ("lmu_crew", "lmu_crew_helmet") if q in src.meshes]
        a, h = bpy.data.meshes.get("lmu_crew"), bpy.data.meshes.get("lmu_crew_helmet")
        if a is not None and h is not None:
            a.use_fake_user = h.use_fake_user = True
    return (a, h) if a is not None and h is not None else None


def look_up(key, objs):
    """the pictures the team's drivers wear: they are in the car already"""
    got = [None, None]
    for o in objs:
        if o.type != "MESH":
            continue
        for m in o.data.materials:
            i = 0 if m and re.search(r"WCDRIVER", m.name, re.I) else 1 if m and re.search(r"WCHELMET", m.name, re.I) else None
            if i is None or got[i] is not None or m.node_tree is None:
                continue
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image and not re.search(r"(_nm|_aos?|normal|orm|spec|rough)\b", n.image.name + " " + bpy.path.basename(n.image.filepath), re.I):
                    got[i] = n.image
                    break
    PICS[str(key)] = tuple(got)


def _new(name):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    return m


def _nodes(m):
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def N(kind, **k):
        n = nt.nodes.new(kind)
        for a, v in k.items():
            setattr(n, a, v)
        return n

    def op(o, *a):
        n = N("ShaderNodeMath", operation=o)
        for i, v in enumerate(a):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    def at(name, out="Fac"):
        return N("ShaderNodeAttribute", attribute_name=name).outputs[out]

    def noise(vec, scale, detail=2.0, rough=.5, stretch=None):
        if stretch:
            mp = N("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = stretch
            nt.links.new(vec, mp.inputs["Vector"])
            vec = mp.outputs[0]
        n = N("ShaderNodeTexNoise")
        nt.links.new(vec, n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[0]

    def bump(h, dist, strength=1.0, on=None):
        n = N("ShaderNodeBump")
        n.inputs["Distance"].default_value, n.inputs["Strength"].default_value = dist, strength
        nt.links.new(h, n.inputs["Height"])
        if on is not None:
            nt.links.new(on, n.inputs["Normal"])
        return n.outputs["Normal"]

    def mix(f, x, y):
        n = N("ShaderNodeMix", data_type="RGBA")
        for v, s in ((f, n.inputs[0]), (x, n.inputs[6]), (y, n.inputs[7])):
            if isinstance(v, (int, float, tuple)):
                s.default_value = v
            else:
                nt.links.new(v, s)
        return n.outputs[2]
    return nt, b, N, op, at, noise, bump, mix


LEGS = {}               # {key of somebody's overalls: the colour of the trousers, if that's another one}


def _cloth(name, colour, picture=None, legs=None):
    """the overalls: the team's picture, weave, folds where the cloth is squeezed (lmu_squeeze), some dirt"""
    m = _new(name)
    nt, b, N, op, at, noise, bump, mix = _nodes(m)
    P = at("lmu_cloth", "Vector")
    if picture is not None:
        col = N("ShaderNodeTexImage", image=picture).outputs["Color"]
    else:
        col = (*colour, 1)
        if legs is not None:                                     # (another colour below the belt, a light stripe over it)
            col = mix(op("GREATER_THAN", at("lmu_leg"), .5), col, (*legs, 1))
            col = mix(op("MULTIPLY", op("GREATER_THAN", at("lmu_leg"), .08), op("LESS_THAN", at("lmu_leg"), .5)), col, (.62, .62, .60, 1))
        else:
            col = mix(op("GREATER_THAN", at("lmu_side"), .5), col, (.014, .014, .016, 1))
    # a bright band round the upper arm for those who may work on the car (lmu_arm: how far down the arm; lmu_band: on whom)
    on = N("ShaderNodeAttribute", attribute_type="OBJECT", attribute_name="lmu_band").outputs["Fac"]
    down = at("lmu_arm")
    band = op("MULTIPLY", on, op("MULTIPLY", op("GREATER_THAN", down, BAND[0]), op("LESS_THAN", down, BAND[1])))
    col = mix(band, col, (.55, .74, .02, 1))
    dirt = op("MULTIPLY", op("MAXIMUM", op("SUBTRACT", noise(P, 9.0, 5.0, .62), .50), 0.0), 1.6)
    nt.links.new(mix(dirt, col, (.035, .032, .030, 1)), b.inputs["Base Color"])
    squeeze = op("MINIMUM", op("MAXIMUM", op("SUBTRACT", .985, at("lmu_squeeze")), 0.0), .34)
    ridge = op("ABSOLUTE", op("SUBTRACT", noise(P, 1.0, 2.5, .55, (9.0, 40.0, 9.0)), .5))      # folds go round the arm or leg
    folds = op("MULTIPLY", op("SUBTRACT", .30, ridge), op("MULTIPLY", squeeze, 3.0))
    loose = noise(P, 1.0, 3.0, .5, (13.0, 7.0, 13.0))
    n1 = bump(op("ADD", folds, op("MULTIPLY", loose, .16)), .030)
    nt.links.new(bump(noise(P, 900.0, 1.0), .0007, .5, n1), b.inputs["Normal"])
    b.inputs["Roughness"].default_value = .82
    for k, v in (("Sheen Weight", .25), ("Sheen Roughness", .45), ("Specular IOR Level", .28)):
        if k in b.inputs:
            b.inputs[k].default_value = v
    return m


def _stuff(name, colour, rough, scale=700.0, dist=.0006, soft=.0, sole=None):
    """gloves, pads, boots: a colour with a grain. sole: another colour below that height"""
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = _new(name)
    nt, b, N, op, at, noise, bump, mix = _nodes(m)
    P = at("lmu_cloth", "Vector")
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    if sole:
        sp = N("ShaderNodeSeparateXYZ")
        nt.links.new(P, sp.inputs[0])
        nt.links.new(mix(op("LESS_THAN", sp.outputs[2], sole[0]), (*colour, 1), (*sole[1], 1)), b.inputs["Base Color"])
    n = bump(noise(P, 60.0, 3.0), .004, soft) if soft else None
    nt.links.new(bump(noise(P, scale, 2.0), dist, .6, n), b.inputs["Normal"])
    return m


def overalls(key, name, c1, steel):
    """a mesh for that team"""
    me = there()[0].copy()
    me.name = name
    pic = PICS.get(str(key), (None, None))[0]
    if pic is not None and max(c1) - min(c1) > .03 and dark(pic):          # the drivers are in black: the crew wears the car's colour, with black sides
        pic = None
    use = {"suit": _cloth(name + "_cloth", c1, pic, LEGS.get(str(key))), "black": _stuff("lmu_crew_pads", (.012, .012, .013), .66), "metal": steel,
           "glove": _stuff("lmu_crew_gloves", (.016, .016, .018), .72, 420.0, .0009, .6), "boot": _stuff("lmu_crew_boots", (.016, .016, .018), .48, 500.0, .0005, .5, (.019, (.50, .50, .48)))}
    for i, m in enumerate(list(me.materials)):
        me.materials[i] = next((v for q, v in use.items() if m and m.name.split(".")[0].endswith("_" + q)), use["black"])
    return me


BAND = (.60, .80)


def arms(body, rig):
    """for the overalls' colours: how far down its upper arm every place of the sleeves is (lmu_arm: 0 shoulder, 1 elbow; -1 elsewhere), and
    how much it's on the side of the body or the underside of an arm (lmu_side: 0..1), where the cloth is black"""
    me = body.data
    if me.attributes.get("lmu_arm") or not len(me.vertices):
        return
    names = {g.index: bool(re.search("UpperArm|Forearm|Hand|Finger", g.name)) for g in body.vertex_groups}
    mine = np.array([sum(g.weight * names.get(g.group, False) for g in x.groups) > .5 * max(1e-6, sum(g.weight for g in x.groups)) for x in me.vertices])         # (what moves with an arm; the ribs beside it don't)
    if not mine.any():
        mine[:] = True
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    down, side = np.full(len(v), -1.0, np.float32), np.zeros(len(v), np.float32)
    B = rig.data.bones
    on = np.zeros(len(v), bool)
    for s in "LR":
        P = [B.get(f"Bip01 {s} {q}") for q in ("UpperArm", "Forearm", "Hand")]
        if None in P:
            continue
        P = [np.array(q.head_local) for q in P]                  # (where the bones end isn't where the next one starts)
        for i in (0, 1):
            d = P[i + 1] - P[i]
            k = (v - P[i]) @ d / (d @ d)
            r = v - P[i] - k[:, None] * d
            far = np.linalg.norm(r, axis=1)
            q = mine & (far < .14) & (k > (-.05 if i == 0 else -.02)) & (k < 1.05)
            if i == 0:
                down = np.where(q, k, down)
            e = d / np.linalg.norm(d)
            u = np.array([0, 0, 1.0]) - e * e[2]
            side = np.where(q, .5 - (r @ (u / np.linalg.norm(u)) + .020) / .06, side)
            on |= q
    # (all of it runs evenly across its edge at .5: the edge is a clean line whatever the mesh is like)
    x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]
    zz = np.arange(.90, 1.46, .04)
    body = ~on & (z > .86) & (z < 1.50)
    if body.sum() > 50:
        cut = lambda h: v[body & (np.abs(z - h) < .04)]
        half = np.array([np.percentile(np.abs(q[:, 0]), 97) if len(q := cut(h)) > 8 else .17 for h in zz])
        half = np.convolve(np.pad(half, 3, "edge"), np.ones(7) / 7, "valid")
        mid = np.array([np.median(q[:, 1]) if len(q := cut(h)) > 8 else 0.0 for h in zz])
        mid = np.convolve(np.pad(mid, 3, "edge"), np.ones(7) / 7, "valid")
        panel = np.minimum(.5 + (x - .80 * np.interp(z, zz, half)) / .08, .5 + (z - 1.00) / .08)          # down the sides
        low = np.minimum(.5 + (1.20 - 1.6 * x * x - z) / .10, .5 + (y - np.interp(z, zz, mid) - .02) / .08)     # the lower back
        panel = np.minimum(panel, .5 + (1.27 - 1.2 * np.maximum(0, y - np.interp(z, zz, mid)) - z) / .08)        # (not up to the shoulders)
        side = np.where(body, np.maximum(panel, np.minimum(low, .5 + (z - 1.00) / .08)), side)
    side = np.clip(side, 0, 1)
    leg = np.where(on, 0, np.clip(.5 + (1.00 - z) / .12, 0, 1))
    for n, w in (("lmu_arm", down), ("lmu_side", side), ("lmu_leg", leg)):
        me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", w.astype(np.float32))


_DARK = {}


def dark(im):
    """a picture that's nearly black all over"""
    if im.name not in _DARK:
        c = im.copy()
        c.scale(48, 48)
        px = np.empty(48 * 48 * 4, np.float32)
        c.pixels.foreach_get(px)
        bpy.data.images.remove(c)
        px = px.reshape(-1, 4)
        _DARK[im.name] = float(np.percentile(px[:, :3].max(1), 60)) < .20
    return _DARK[im.name]


def helmet(key, name, c1, visor, plain=False, matt=False):
    me = there()[1].copy()
    me.name = name
    pic = None if plain else PICS.get(str(key), (None, None))[1]
    a = _new(name + "_a")
    nt, b, N, op, at, noise, bump, mix = _nodes(a)
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value, b.inputs["Coat Weight"].default_value = (*c1, 1), .44 if matt else .28, .25 if matt else .7
    if pic is not None:
        nt.links.new(N("ShaderNodeTexImage", image=pic).outputs["Color"], b.inputs["Base Color"])
    for i, m in enumerate(list(me.materials)):
        me.materials[i] = visor if m and "visor" in m.name else a
    return me


def squeezed(o):
    """how much shorter than when it was cut the cloth is, now that he bends: lmu_squeeze (1: as cut), for the folds"""
    g = bpy.data.node_groups.get("lmu_squeeze")
    if g is None:
        g = bpy.data.node_groups.new("lmu_squeeze", "GeometryNodeTree")
        g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        N, L = g.nodes.new, g.links.new
        on = lambda S, nm: next(q for q in S if q.name == nm and q.enabled)
        gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
        ev, di, na, q = N("GeometryNodeInputMeshEdgeVertices"), N("ShaderNodeVectorMath"), N("GeometryNodeInputNamedAttribute"), N("ShaderNodeMath")
        di.operation, q.operation, na.data_type = "DISTANCE", "DIVIDE", "FLOAT"
        L(ev.outputs["Position 1"], di.inputs[0])
        L(ev.outputs["Position 2"], di.inputs[1])
        na.inputs["Name"].default_value = "lmu_rest"
        L(di.outputs["Value"], q.inputs[0])
        L(on(na.outputs, "Attribute"), q.inputs[1])
        fd, bl, st = N("GeometryNodeFieldOnDomain"), N("GeometryNodeBlurAttribute"), N("GeometryNodeStoreNamedAttribute")
        fd.domain, bl.data_type, st.domain, st.data_type = "EDGE", "FLOAT", "POINT", "FLOAT"
        L(q.outputs[0], fd.inputs[0])
        on(bl.inputs, "Iterations").default_value = 3
        L(fd.outputs[0], on(bl.inputs, "Value"))
        st.inputs["Name"].default_value = "lmu_squeeze"
        L(gi.outputs[0], st.inputs["Geometry"])
        L(on(bl.outputs, "Value"), on(st.inputs, "Value"))
        L(st.outputs["Geometry"], go.inputs[0])
    m = o.modifiers.new("lmu_squeeze", "NODES")
    m.node_group = g


def put(body):
    """after its mesh was changed: folds, and joints that keep their thickness"""
    for m in body.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True
    squeezed(body)
