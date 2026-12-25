"""What a stint leaves on a car: a film of road dirt low down and behind the wheels, brake dust, black streaks of picked-up rubber,
stone chips and flies on what faces forward, a scraped splitter and floor edge; tyres with a worn, grained, picked-up tread.
All worked out in the car's own space (x to its right-hand side, -y forward, z up), so it sits still on the car and needs no pictures.
LMU_WEAR scales it (0 = showroom clean)."""
import math, os, re
import bpy
import numpy as np
from mathutils import Vector

SKIP = re.compile(r"glass|window|windshield|windscreen|_int_|interior|swheel|hud|dash|display|led|light|glo\b|blglo|hlglo|mirror\.|tire|tyre|driver|helmet|harness|"
                  r"belt|boots|panel|haze|discglow|brake|blur|lmu_|alc\b|seat|net\b|cage|wcextra|numberplate|flag|screen|camera_set", re.I)


def _group():
    g = bpy.data.node_groups.get("lmu_wear")
    if g:
        return g
    g = bpy.data.node_groups.new("lmu_wear", "ShaderNodeTree")
    I = g.interface.new_socket
    for n, t, d in (("Color", "NodeSocketColor", (.5, .5, .5, 1)), ("Roughness", "NodeSocketFloat", .3), ("Metallic", "NodeSocketFloat", 0.0), ("Place", "NodeSocketVector", (0, 0, 0)),
                    ("Facing", "NodeSocketVector", (0, 0, 1)), ("Amount", "NodeSocketFloat", .5), ("Seed", "NodeSocketFloat", 0.0), ("Ground", "NodeSocketFloat", -.41),
                    ("Front", "NodeSocketFloat", -2.4), ("Front wheel", "NodeSocketFloat", -1.35), ("Rear wheel", "NodeSocketFloat", 1.35)):
        s = I(n, in_out="INPUT", socket_type=t)
        s.default_value = d
    for n, t in (("Color", "NodeSocketColor"), ("Roughness", "NodeSocketFloat"), ("Metallic", "NodeSocketFloat")):
        I(n, in_out="OUTPUT", socket_type=t)
    N, L = g.nodes.new, g.links.new
    i, o = N("NodeGroupInput"), N("NodeGroupOutput")

    def m(op, a, b=None, c=None, clamp=False):
        n = N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for k, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L(v, n.inputs[k])
        return n.outputs[0]

    def ramp(v, a, b, lo=0.0, hi=1.0):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        L(v, n.inputs["Value"]) if not isinstance(v, (int, float)) else None
        for k, x in (("From Min", a), ("From Max", b), ("To Min", lo), ("To Max", hi)):
            if isinstance(x, (int, float)):
                n.inputs[k].default_value = x
            else:
                L(x, n.inputs[k])
        return n.outputs[0]

    def scaled(v, s):
        n = N("ShaderNodeVectorMath")
        n.operation = "MULTIPLY"
        L(v, n.inputs[0])
        n.inputs[1].default_value = s
        return n.outputs[0]

    def noise(v, scale, detail=3.0, rough=.6):
        n = N("ShaderNodeTexNoise")
        L(v, n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[0]

    def dots(v, scale, rand=1.0):
        n = N("ShaderNodeTexVoronoi")
        L(v, n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Randomness"].default_value = scale, rand
        return n

    def blend(col, to, f):
        n = N("ShaderNodeMix")
        n.data_type = "RGBA"
        L(f, n.inputs["Factor"])
        L(col, n.inputs[6])
        if isinstance(to, tuple):
            n.inputs[7].default_value = (*to, 1)
        else:
            L(to, n.inputs[7])
        return n.outputs[2]

    def mixf(a, b, f):
        n = N("ShaderNodeMix")
        L(f, n.inputs["Factor"])
        L(a, n.inputs[2])
        n.inputs[3].default_value = b
        return n.outputs[0]
    # every car dirty in its own way
    sh = N("ShaderNodeCombineXYZ")
    for k, f in enumerate((13.7, 31.1, 7.3)):
        L(m("MULTIPLY", i.outputs["Seed"], f), sh.inputs[k])
    p = N("ShaderNodeVectorMath")
    L(i.outputs["Place"], p.inputs[0])
    L(sh.outputs[0], p.inputs[1])
    P = p.outputs[0]
    s = N("ShaderNodeSeparateXYZ")
    L(i.outputs["Place"], s.inputs[0])
    x, y, z = s.outputs
    f = N("ShaderNodeSeparateXYZ")
    L(i.outputs["Facing"], f.inputs[0])
    amt = i.outputs["Amount"]
    up = m("SUBTRACT", z, i.outputs["Ground"])                                  # height over the road
    fwd = m("MULTIPLY", f.outputs["Y"], -1.0)                                    # 1 = facing the wind
    clouds = noise(P, 3.2, 4.0)
    streak = noise(scaled(P, (9.0, .9, 9.0)), 2.4, 4.0, .65)                    # drawn out along the airflow
    fine = noise(P, 60.0, 2.0)
    # 1. film of road dirt: thick at the sills, thin on the roof; more behind each wheel and on the tail
    low = m("POWER", ramp(up, .85, .05), 1.5)
    behind = lambda w, l: m("MULTIPLY", ramp(m("SUBTRACT", y, w), .15, .42), ramp(m("SUBTRACT", y, w), l, .45))
    side = ramp(m("ABSOLUTE", x), .55, .85)
    wake = m("MULTIPLY", m("MAXIMUM", behind(i.outputs["Front wheel"], 1.7), behind(i.outputs["Rear wheel"], 1.4)), m("MULTIPLY", side, ramp(up, .80, .12)))
    tail = m("MULTIPLY", ramp(f.outputs["Y"], .35, .9), ramp(up, 1.15, .2))
    film = m("ADD", m("ADD", m("MULTIPLY", low, .62), m("MULTIPLY", wake, .80)), m("ADD", m("MULTIPLY", tail, .60), .11))
    film = m("MULTIPLY", film, ramp(m("ADD", m("MULTIPLY", clouds, .45), m("MULTIPLY", streak, .65)), .32, .78, .25, 1.35))
    film = m("MULTIPLY", film, amt, clamp=True)
    film = m("MINIMUM", film, .72)
    # 2. black streaks and dabs of rubber behind the front wheels, on the nose and round the arches
    rub = dots(scaled(P, (26.0, 7.0, 26.0)), 1.0)
    where = m("ADD", m("MULTIPLY", wake, .50), m("ADD", m("MULTIPLY", m("MULTIPLY", ramp(fwd, .3, .8), ramp(up, .75, .15)), .24), .018))
    dab = m("MULTIPLY", ramp(m("ADD", rub.outputs["Distance"], m("MULTIPLY", m("SUBTRACT", fine, .5), .22)), .34, .18),
            ramp(m("ADD", rub.outputs["Color"], m("MULTIPLY", m("MULTIPLY", where, amt), 1.15)), .97, 1.03))
    rubber = m("MULTIPLY", dab, .82, clamp=True)
    # 3. stone chips on what faces forward, most on the nose; 4. flies
    nose = m("MULTIPLY", ramp(fwd, .12, .55), ramp(y, m("ADD", i.outputs["Front"], 1.9), i.outputs["Front"], .25, 1.0))
    c1 = dots(P, 78.0)
    chip = m("MULTIPLY", ramp(c1.outputs["Distance"], .20, .13), ramp(c1.outputs["Color"], m("SUBTRACT", 1.0, m("MULTIPLY", m("MULTIPLY", nose, amt), .42)), 1.0, 0.0, 1.0))
    chip = ramp(chip, .02, .10)
    c2 = dots(scaled(P, (1.0, .8, 1.0)), 21.0)
    ragged = m("ADD", c2.outputs["Distance"], m("MULTIPLY", m("SUBTRACT", fine, .5), .16))
    fly = m("MULTIPLY", ramp(ragged, .15, .06), ramp(c2.outputs["Color"], m("SUBTRACT", 1.0, m("MULTIPLY", m("MULTIPLY", nose, amt), .13)), 1.0, 0.0, 1.0))
    fly = ramp(fly, .02, .10)
    # 5. lip, floor edge and skirts scraped along the road
    lip = m("MULTIPLY", ramp(up, .115, .055), m("ADD", ramp(y, m("ADD", i.outputs["Front"], .7), m("ADD", i.outputs["Front"], .1)), .45))
    scr = noise(scaled(P, (40.0, 1.6, 40.0)), 3.0, 3.0, .7)
    scrape = m("MULTIPLY", m("MULTIPLY", lip, ramp(scr, .50, .60)), m("ADD", m("MULTIPLY", amt, .8), .2), clamp=True)
    # put on, one over the other
    dirt = N("ShaderNodeMix")
    dirt.data_type = "RGBA"
    L(streak, dirt.inputs["Factor"])
    dirt.inputs[6].default_value, dirt.inputs[7].default_value = (.060, .052, .044, 1), (.150, .130, .108, 1)
    col = blend(i.outputs["Color"], dirt.outputs[2], film)
    col = blend(col, (.012, .012, .013), rubber)
    prim = N("ShaderNodeMix")
    prim.data_type = "RGBA"
    L(ramp(c1.outputs["Color"], .5, .52), prim.inputs["Factor"])
    prim.inputs[6].default_value, prim.inputs[7].default_value = (.030, .030, .032, 1), (.42, .42, .40, 1)
    col = blend(col, prim.outputs[2], chip)
    col = blend(col, (.095, .070, .030), m("MULTIPLY", fly, .85))
    col = blend(col, (.23, .22, .21), scrape)
    r = mixf(i.outputs["Roughness"], .78, m("MULTIPLY", film, 1.25, clamp=True))
    r = mixf(r, .80, m("MAXIMUM", rubber, m("MAXIMUM", chip, fly)))
    r = mixf(r, .55, scrape)
    me = mixf(i.outputs["Metallic"], 0.0, m("MAXIMUM", film, m("MAXIMUM", rubber, chip)))
    L(col, o.inputs[0])
    L(r, o.inputs[1])
    L(me, o.inputs[2])
    return g


def _through(nt, bs, name, gr, gin, gout):
    s = bs.inputs[name]
    if s.is_linked:
        nt.links.new(s.links[0].from_socket, gr.inputs[gin])
    else:
        gr.inputs[gin].default_value = s.default_value
    nt.links.new(gr.outputs[gout], s)


def dirty_car(root, objs, amount, seed):
    """objs: the car's meshes, posed; root: what moves with the body."""
    if amount <= 0.01:
        return 0
    inv = root.matrix_world.inverted()
    body, wheels = [], []
    for o in objs:
        if o.type != "MESH" or not len(o.data.polygons):
            continue
        b = np.array([tuple(inv @ (o.matrix_world @ Vector(c))) for c in o.bound_box])
        (wheels if re.search(r"tire|tyre", o.name, re.I) else body).append((o, b.min(0), b.max(0)))
    if not wheels or not body:
        return 0
    mids = np.array([(a + b) / 2 for _, a, b in wheels])
    front, rear = float(mids[mids[:, 1] < 0, 1].mean()), float(mids[mids[:, 1] >= 0, 1].mean())
    half = float(np.median([(b - a)[2] / 2 for _, a, b in wheels]))
    ground = float(np.median(mids[:, 2])) - min(half, .36)
    nose = min(float(a[1]) for o, a, b in body if (b - a)[1] > 1.5) if any((b - a)[1] > 1.5 for _, a, b in body) else -2.4
    seen, n = {}, 0
    for o, lo, hi in body:
        for s in o.material_slots:
            m = s.material
            if not m or not m.node_tree or SKIP.search(m.name):
                continue
            if m.name in seen:
                continue
            seen[m.name] = 1
            nt = m.node_tree
            bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
            if bs is None or any(x.type == "GROUP" and x.node_tree and x.node_tree.name == "lmu_wear" for x in nt.nodes):
                continue
            gr = nt.nodes.new("ShaderNodeGroup")
            gr.node_tree = _group()
            tc = nt.nodes.new("ShaderNodeTexCoord")
            tc.object = root
            nt.links.new(tc.outputs["Object"], gr.inputs["Place"])
            ge = nt.nodes.new("ShaderNodeNewGeometry")
            vt = nt.nodes.new("ShaderNodeVectorTransform")
            vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "OBJECT"
            nt.links.new(ge.outputs["Normal"], vt.inputs[0])
            nt.links.new(vt.outputs[0], gr.inputs["Facing"])
            _through(nt, bs, "Base Color", gr, "Color", "Color")
            _through(nt, bs, "Roughness", gr, "Roughness", "Roughness")
            _through(nt, bs, "Metallic", gr, "Metallic", "Metallic")
            for k, v in (("Amount", amount), ("Seed", seed), ("Ground", ground), ("Front", nose), ("Front wheel", front), ("Rear wheel", rear)):
                gr.inputs[k].default_value = v
            co = next((x for x in bs.inputs if x.name == "Coat Weight"), None)
            if co is not None and not co.is_linked and co.default_value > 0:      # dirt lies on the lacquer too
                sub = nt.nodes.new("ShaderNodeMapRange")
                nt.links.new(gr.outputs["Roughness"], sub.inputs["Value"])
                sub.inputs["From Min"].default_value, sub.inputs["From Max"].default_value = .35, .75
                sub.inputs["To Min"].default_value, sub.inputs["To Max"].default_value = co.default_value, 0.0
                nt.links.new(sub.outputs[0], co)
            n += 1
    return n


def _tyre_group():
    g = bpy.data.node_groups.get("lmu_tyre_wear")
    if g:
        return g
    g = bpy.data.node_groups.new("lmu_tyre_wear", "ShaderNodeTree")
    I = g.interface.new_socket
    for n, t, d in (("Color", "NodeSocketColor", (.03, .03, .03, 1)), ("Roughness", "NodeSocketFloat", .8), ("Place", "NodeSocketVector", (0, 0, 0)), ("Radius", "NodeSocketFloat", .35),
                    ("Half width", "NodeSocketFloat", .15), ("Amount", "NodeSocketFloat", .6), ("Seed", "NodeSocketFloat", 0.0), ("Normal", "NodeSocketVector", (0, 0, 0)), ("New", "NodeSocketFloat", 0.0),
                    ("Cells", "NodeSocketFloat", 0.0), ("Grooves", "NodeSocketFloat", 0.0)):
        s = I(n, in_out="INPUT", socket_type=t)
        s.default_value = d
    for n, t in (("Color", "NodeSocketColor"), ("Roughness", "NodeSocketFloat"), ("Normal", "NodeSocketVector")):
        I(n, in_out="OUTPUT", socket_type=t)
    N, L = g.nodes.new, g.links.new
    i, o = N("NodeGroupInput"), N("NodeGroupOutput")

    def m(op, a, b=None, clamp=False):
        n = N("ShaderNodeMath")
        n.operation, n.use_clamp = op, clamp
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L(v, n.inputs[k])
        return n.outputs[0]

    def ramp(v, a, b, lo=0.0, hi=1.0):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        L(v, n.inputs["Value"])
        for k, x in zip(("From Min", "From Max", "To Min", "To Max"), (a, b, lo, hi)):
            n.inputs[k].default_value = x
        return n.outputs[0]
    # wheel space: x along the axle; round the wheel = angle
    s = N("ShaderNodeSeparateXYZ")
    L(i.outputs["Place"], s.inputs[0])
    x, y, z = s.outputs
    r = m("SQRT", m("ADD", m("MULTIPLY", y, y), m("MULTIPLY", z, z)))
    rel = m("DIVIDE", r, i.outputs["Radius"])
    tread = ramp(rel, .955, .985)
    across = m("DIVIDE", x, i.outputs["Half width"])
    ang = m("ARCTAN2", y, z)
    sd = m("MULTIPLY", i.outputs["Seed"], 17.0)

    def tex(kind, ax, ar, scale, **kw):
        c = N("ShaderNodeCombineXYZ")
        L(m("ADD", m("MULTIPLY", across, ax), sd), c.inputs[0])
        L(m("MULTIPLY", m("COSINE", ang), ar), c.inputs[1])
        L(m("MULTIPLY", m("SINE", ang), ar), c.inputs[2])
        n = N("ShaderNodeTexNoise" if kind == "n" else "ShaderNodeTexVoronoi")
        L(c.outputs[0], n.inputs["Vector"])
        n.inputs["Scale"].default_value = scale
        for k, v in kw.items():
            n.inputs[k].default_value = v
        return n
    grain = tex("n", 13.0, 26.0, 1.6, Detail=4.0, Roughness=.75).outputs[0]          # torn a little, no lines: a slick has none
    band = tex("n", 5.0, .3, 1.3, Detail=2.0).outputs[0]                              # worn in rings
    blob = tex("v", 7.0, 17.0, 1.0)
    pick = m("MULTIPLY", ramp(blob.outputs["Distance"], .36, .20), ramp(blob.outputs["Color"], .62, .74))
    edge = ramp(m("ABSOLUTE", across), .45, .9)
    a = i.outputs["Amount"]
    shine = m("MULTIPLY", m("MULTIPLY", tread, ramp(band, .42, .60, 0.0, .55)), a)
    graind = m("MULTIPLY", m("MULTIPLY", tread, ramp(grain, .46, .62)), m("MULTIPLY", a, m("ADD", m("MULTIPLY", edge, .7), .3)))
    picked = m("MULTIPLY", m("MULTIPLY", tread, pick), m("MULTIPLY", a, .9))

    def blend(col, to, f):
        n = N("ShaderNodeMix")
        n.data_type = "RGBA"
        L(f, n.inputs["Factor"])
        L(col, n.inputs[6])
        n.inputs[7].default_value = (*to, 1)
        return n.outputs[2]
    col = blend(i.outputs["Color"], (.060, .058, .055), m("MULTIPLY", tread, .55))        # a used slick is grey, not black
    col = blend(col, (.030, .030, .032), m("MULTIPLY", shine, .8))
    col = blend(col, (.105, .100, .094), m("MULTIPLY", graind, .75))
    col = blend(col, (.020, .020, .021), picked)
    dust = m("MULTIPLY", m("SUBTRACT", 1.0, tread), m("MULTIPLY", a, ramp(grain, .3, .8, .10, .34)))
    col = blend(col, (.085, .075, .064), dust)                                              # brake dust on the wall
    mixr = lambda q, v, f: (lambda n: (L(f, n.inputs["Factor"]), L(q, n.inputs[2]), setattr(n.inputs[3], "default_value", v), n.outputs[0])[-1])(N("ShaderNodeMix"))
    ro = mixr(i.outputs["Roughness"], .86, tread)
    ro = mixr(ro, .46, m("MULTIPLY", shine, .8))
    ro = mixr(ro, .95, m("MAXIMUM", graind, picked))
    h = m("ADD", m("MULTIPLY", graind, .22), picked)
    # straight out of the mould: smooth dark rubber with a satin shine, thin seams, and on some a net of dull lines between the
    # shiny cells. All of it is gone after a few hundred metres.
    new = i.outputs["New"]
    co = N("ShaderNodeCombineXYZ")
    L(x, co.inputs[0])
    L(m("MULTIPLY", m("COSINE", ang), m("MULTIPLY", i.outputs["Radius"], .74)), co.inputs[1])
    L(m("MULTIPLY", m("SINE", ang), m("MULTIPLY", i.outputs["Radius"], .74)), co.inputs[2])
    wa = N("ShaderNodeTexNoise")
    L(co.outputs[0], wa.inputs["Vector"])
    wa.inputs["Scale"].default_value, wa.inputs["Detail"].default_value = 7.0, 1.0
    wv = N("ShaderNodeVectorMath")
    wv.operation = "MULTIPLY_ADD"
    L(wa.outputs["Color"], wv.inputs[0])
    wv.inputs[1].default_value = (.055, .055, .055)
    L(co.outputs[0], wv.inputs[2])

    def cells(feature):
        v = N("ShaderNodeTexVoronoi")
        v.feature = feature
        v.inputs["Scale"].default_value, v.inputs["Randomness"].default_value = 21.0, .92
        L(wv.outputs[0], v.inputs["Vector"])
        return v
    net = ramp(cells("DISTANCE_TO_EDGE").outputs["Distance"], .050, .068, 1.0, 0.0)
    wide = ramp(rel, .925, .945)                                                      # it runs over the shoulder
    net = m("MULTIPLY", m("MULTIPLY", net, wide), i.outputs["Cells"])
    seam = m("MULTIPLY", ramp(m("ABSOLUTE", m("SINE", m("MULTIPLY", ang, 4.5))), .0, .012, 1.0, 0.0), tread)
    fresh = blend(i.outputs["Color"], (.017, .017, .018), m("MULTIPLY", tread, .8))
    fresh = blend(fresh, (.0045, .0045, .005), net)
    n_ = N("ShaderNodeMix")
    n_.data_type = "RGBA"
    L(m("MULTIPLY", new, wide), n_.inputs["Factor"])
    L(col, n_.inputs[6])
    L(fresh, n_.inputs[7])
    col = n_.outputs[2]
    rf = mixr(i.outputs["Roughness"], .40, tread)
    rf = mixr(rf, .92, net)
    n_ = N("ShaderNodeMix")
    L(m("MULTIPLY", new, wide), n_.inputs["Factor"])
    L(ro, n_.inputs[2])
    L(rf, n_.inputs[3])
    ro = n_.outputs[0]
    n_ = N("ShaderNodeMix")
    L(new, n_.inputs["Factor"])
    L(h, n_.inputs[2])
    L(m("ADD", m("MULTIPLY", net, -.12), m("MULTIPLY", seam, .10)), n_.inputs[3])
    h = n_.outputs[0]
    # the wets' grooves come with their own picture: down there it's black
    b = N("ShaderNodeBump")
    b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = .8, .004
    L(h, b.inputs["Height"])
    L(i.outputs["Normal"], b.inputs["Normal"])
    L(col, o.inputs[0])
    L(ro, o.inputs[1])
    L(b.outputs[0], o.inputs[2])
    return g


def worn_tyres(objs, amount, seed):
    """amount: 0 = scrubbed in, 1 = at the end of its stint"""
    n = 0
    for k, o in enumerate(o for o in objs if o.type == "MESH" and re.search(r"tire|tyre", o.name, re.I) and len(o.data.polygons)):
        co = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        lo, hi = co.min(0), co.max(0)
        d = hi - lo
        ax = int(np.argmin(d))
        if ax != 0 or abs(d[1] - d[2]) > .1 or not .25 < d[1] / 2 < .45:
            continue                                               # not a wheel round its own axle: leave it
        mid = (lo + hi) / 2
        for i, s in enumerate(o.material_slots):
            m = s.material
            if not m or not m.node_tree or not re.search(r"tire|tyre", m.name, re.I) or re.search(r"glow|lmu_", m.name):
                continue
            c = m.copy()                                           # each wheel worn its own way
            s.link = "OBJECT"
            s.material = c
            nt = c.node_tree
            bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
            if bs is None:
                continue
            gr = nt.nodes.new("ShaderNodeGroup")
            gr.node_tree = _tyre_group()
            tc = nt.nodes.new("ShaderNodeTexCoord")
            sub = nt.nodes.new("ShaderNodeVectorMath")
            sub.operation = "SUBTRACT"
            sub.inputs[1].default_value = tuple(float(v) for v in mid)
            nt.links.new(tc.outputs["Object"], sub.inputs[0])
            nt.links.new(sub.outputs[0], gr.inputs["Place"])
            _through(nt, bs, "Base Color", gr, "Color", "Color")
            _through(nt, bs, "Roughness", gr, "Roughness", "Roughness")
            if bs.inputs["Normal"].is_linked:
                nt.links.new(bs.inputs["Normal"].links[0].from_socket, gr.inputs["Normal"])
            else:
                nt.links.new(nt.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], gr.inputs["Normal"])
            nt.links.new(gr.outputs["Normal"], bs.inputs["Normal"])
            for q, v in (("Cells", float(m.get("lmu_cells") or 0)), ("Grooves", float(m.get("lmu_tyre") == "W")), ("Radius", float(max(d[1], d[2]) / 2)), ("Half width", float(d[0] / 2)), ("Amount", amount * (.35 if m.get("lmu_tyre") == "W" else 1.0)), ("Seed", seed + k * .37)):
                gr.inputs[q].default_value = v
            n += 1
    return n


def amount_of(car, seed, start_s):
    """How long it has been out: from the replay's clock, a clean car takes about half an hour to look used."""
    k = float(os.environ.get("LMU_WEAR", "1"))
    r = np.random.default_rng(int(seed) + 5)
    return k * float(np.clip(.42 + .45 * min(1.0, max(0.0, start_s) / 1800.0) + r.uniform(-.10, .13), 0, 1))


def cloth_folds(objs):
    """The driver's overalls, gloves and belts: folds, where the game has smooth tubes."""
    seen = 0
    for o in objs:
        for s in getattr(o, "material_slots", ()):
            m = s.material
            if not m or not m.node_tree or m.get("lmu_folds") or not re.match(r"(WCDRIVER|LMU_HARNESS|WCEXTRA1|LMU_GLOVES)", m.name, re.I):
                continue
            nt = m.node_tree
            bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
            if bs is None:
                continue
            N, L = nt.nodes.new, nt.links.new
            tc = N("ShaderNodeTexCoord")
            w = N("ShaderNodeTexNoise")
            w.inputs["Scale"].default_value, w.inputs["Detail"].default_value, w.inputs["Distortion"].default_value = 7.0, 3.0, 1.4
            L(tc.outputs["Object"], w.inputs["Vector"])
            b = N("ShaderNodeBump")
            b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = .55, .03
            L(w.outputs[0], b.inputs["Height"])
            if bs.inputs["Normal"].is_linked:
                L(bs.inputs["Normal"].links[0].from_socket, b.inputs["Normal"])
            L(b.outputs[0], bs.inputs["Normal"])
            if not bs.inputs["Sheen Weight"].is_linked:
                bs.inputs["Sheen Weight"].default_value = max(.2, bs.inputs["Sheen Weight"].default_value)
            m["lmu_folds"] = 1
            seen += 1
    return seen
