"""The road up close: stones in the binder, open cracks, sealed cracks, patched squares, oil and fuel stains, tyre crumbs off the
line and slow changes of tone, laid over whatever colour the road already has (base strip, rubber map, wet look), in world metres.
Fine things fade out where a pixel covers more than they are wide, so they never flicker.
LMU_ROAD_DETAIL scales it (0 = off)."""
import math, os, re
import bpy

ROAD = re.compile(r"track_(road|asphalt|rd|main)|run_?off|asphalt|tarmac|pitlane", re.I)
NOT = re.compile(r"line|decal|curb|kerb|rmbl|grass|grvl|gravel|paint|logo|ads?\b|sign|wall|barrier|bld_|grid|astro|carpark|lmu_", re.I)


def _group():
    g = bpy.data.node_groups.get("lmu_road_wear")
    if g:
        return g
    g = bpy.data.node_groups.new("lmu_road_wear", "ShaderNodeTree")
    I = g.interface.new_socket
    for n, t, d in (("Color", "NodeSocketColor", (.1, .1, .1, 1)), ("Roughness", "NodeSocketFloat", .85), ("Normal", "NodeSocketVector", (0, 0, 0)), ("Amount", "NodeSocketFloat", 1.0),
                    ("Pixel", "NodeSocketFloat", .0004)):
        s = I(n, in_out="INPUT", socket_type=t)
        s.default_value = d
    for n, t in (("Color", "NodeSocketColor"), ("Roughness", "NodeSocketFloat"), ("Normal", "NodeSocketVector")):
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

    def ramp(v, a, b, lo=0.0, hi=1.0, smooth=True):
        n = N("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        L(v, n.inputs["Value"])
        for k, x in zip(("From Min", "From Max", "To Min", "To Max"), (a, b, lo, hi)):
            n.inputs[k].default_value = x
        return n.outputs[0]
    P = N("ShaderNodeNewGeometry").outputs["Position"]

    def noise(scale, detail=2.0, rough=.55, v=None):
        n = N("ShaderNodeTexNoise")
        L(v or P, n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n

    def cells(scale, feature="F1", v=None, metric="EUCLIDEAN", rand=1.0):
        n = N("ShaderNodeTexVoronoi")
        n.feature, n.voronoi_dimensions = feature, "2D"
        if feature != "DISTANCE_TO_EDGE":
            n.distance = metric
        L(v or P, n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Randomness"].default_value = scale, rand
        return n

    def warp(amount, scale):
        n = noise(scale, 3.0, .6)
        a = N("ShaderNodeVectorMath")
        a.operation = "SUBTRACT"
        L(n.outputs["Color"], a.inputs[0])
        a.inputs[1].default_value = (.5, .5, .5)
        b = N("ShaderNodeVectorMath")
        b.operation = "SCALE"
        L(a.outputs[0], b.inputs[0])
        b.inputs["Scale"].default_value = amount
        c = N("ShaderNodeVectorMath")
        L(P, c.inputs[0])
        L(b.outputs[0], c.inputs[1])
        return c.outputs[0]

    def times(col, f):
        n = N("ShaderNodeVectorMath")
        n.operation = "SCALE"
        L(col, n.inputs[0])
        L(f, n.inputs["Scale"])
        return n.outputs[0]

    def blend(col, to, f):
        n = N("ShaderNodeMix")
        n.data_type = "RGBA"
        L(f, n.inputs["Factor"])
        L(col, n.inputs[6])
        n.inputs[7].default_value = (*to, 1)
        return n.outputs[2]

    def rmix(a, v, f):
        n = N("ShaderNodeMix")
        L(f, n.inputs["Factor"])
        L(a, n.inputs[2])
        n.inputs[3].default_value = v
        return n.outputs[0]
    amt = i.outputs["Amount"]
    # how many metres one pixel covers here (and more along the road, seen flat: the square root of that)
    cd = N("ShaderNodeCameraData").outputs["View Distance"]
    px = m("MULTIPLY", cd, i.outputs["Pixel"])
    see = lambda size: ramp(m("DIVIDE", px, size), 1.1, .35)
    # stones, 5 to 14 mm, some pale, most dark, set in black binder
    st = cells(105.0)
    big = cells(52.0)
    tone = m("ADD", m("MULTIPLY", N_sep(N, L, st.outputs["Color"], 0), .62), m("MULTIPLY", N_sep(N, L, big.outputs["Color"], 0), .38))
    gap = ramp(st.outputs["Distance"], .62, .36)
    stone = m("MULTIPLY", ramp(tone, .10, .95, .50, 1.62), ramp(gap, 0, 1, .42, 1.0, False))
    f_st = m("MULTIPLY", see(.011), m("MULTIPLY", amt, .85))
    stone = m("ADD", m("MULTIPLY", m("SUBTRACT", stone, .93), f_st), 1.0)
    # tone drifts over metres; lanes of the paver
    wide = noise(.16, 3.0, .6).outputs[0]
    mid = noise(1.7, 4.0, .65).outputs[0]
    drift = m("MULTIPLY", ramp(wide, .28, .72, .82, 1.16), ramp(mid, .25, .75, .90, 1.09))
    drift = m("ADD", m("MULTIPLY", m("SUBTRACT", drift, 1.0), amt), 1.0)
    # patches: squares cut out and filled, a few in a hundred metres
    pc = cells(.115, "F1", None, "CHEBYCHEV", .85)
    sel = N_sep(N, L, pc.outputs["Color"], 0)
    size = m("ADD", m("MULTIPLY", N_sep(N, L, pc.outputs["Color"], 1), .16), .07)
    inside = m("SUBTRACT", size, m("ADD", pc.outputs["Distance"], m("MULTIPLY", m("SUBTRACT", mid, .5), .004)))
    chosen = m("GREATER_THAN", sel, .86)
    patch = m("MULTIPLY", m("MULTIPLY", ramp(inside, 0, .003), chosen), amt)
    dark_or_pale = ramp(N_sep(N, L, pc.outputs["Color"], 2), .0, 1.0, .66, 1.20, False)
    seam = m("MULTIPLY", m("MULTIPLY", ramp(m("ABSOLUTE", inside), .0065, .0030), chosen), m("MULTIPLY", amt, .75))
    # cracks: thin and crooked, only in tired stretches; some of them sealed with bitumen
    e = cells(.24, "DISTANCE_TO_EDGE", warp(.9, .9))
    tired = ramp(wide, .50, .60)
    jag = m("ADD", e.outputs["Distance"], m("MULTIPLY", m("SUBTRACT", noise(9.0, 3.0, .7).outputs[0], .5), .006))
    crack = m("MULTIPLY", m("MULTIPLY", ramp(m("ABSOLUTE", jag), .0021, .0007), tired), m("MULTIPLY", amt, see(.02)))
    e2 = cells(.075, "DISTANCE_TO_EDGE", warp(1.5, .35))
    seal = m("MULTIPLY", m("MULTIPLY", ramp(e2.outputs["Distance"], .0042, .0026), ramp(noise(.09, 1.0).outputs[0], .52, .58)), m("MULTIPLY", amt, .85))
    # drips and stains
    oc = cells(.42, "F1", warp(.25, 2.0))
    stain = m("MULTIPLY", ramp(oc.outputs["Distance"], .13, .02), m("GREATER_THAN", N_sep(N, L, oc.outputs["Color"], 0), .80))
    dr = cells(3.1, "F1")
    drip = m("MULTIPLY", ramp(dr.outputs["Distance"], .075, .045), m("GREATER_THAN", N_sep(N, L, dr.outputs["Color"], 1), .93))
    oil = m("MULTIPLY", m("MAXIMUM", m("MULTIPLY", stain, .42), m("MULTIPLY", drip, .6)), amt)
    # crumbs of rubber lying about
    cr = cells(19.0, "F1")
    crumb = m("MULTIPLY", m("MULTIPLY", ramp(cr.outputs["Distance"], .15, .09), m("GREATER_THAN", N_sep(N, L, cr.outputs["Color"], 0), .955)), m("MULTIPLY", see(.012), amt))
    col = times(i.outputs["Color"], m("MULTIPLY", stone, drift))
    pm = N("ShaderNodeMix")
    L(patch, pm.inputs["Factor"])
    pm.inputs[2].default_value = 1.0
    L(dark_or_pale, pm.inputs[3])
    col = times(col, pm.outputs[0])
    col = blend(col, (.018, .018, .019), m("MAXIMUM", seam, seal))
    col = blend(col, (.012, .011, .010), m("MULTIPLY", crack, .88))
    col = blend(col, (.020, .018, .015), oil)
    col = blend(col, (.012, .012, .012), crumb)
    r = rmix(i.outputs["Roughness"], .42, m("MULTIPLY", m("MAXIMUM", oil, m("MULTIPLY", m("MAXIMUM", seam, seal), .8)), .8))
    h = m("ADD", m("MULTIPLY", m("MULTIPLY", gap, f_st), .0016), m("SUBTRACT", m("MULTIPLY", crumb, .004), m("MULTIPLY", crack, .004)))
    b = N("ShaderNodeBump")
    b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = .6, 1.0
    L(h, b.inputs["Height"])
    L(i.outputs["Normal"], b.inputs["Normal"])
    L(col, o.inputs[0])
    L(r, o.inputs[1])
    L(b.outputs[0], o.inputs[2])
    return g


def N_sep(N, L, col, k):
    n = N("ShaderNodeSeparateColor")
    L(col, n.inputs[0])
    return n.outputs[k]


def roads(objs, shot):
    k = float(os.environ.get("LMU_ROAD_DETAIL", "1"))
    if k <= 0:
        return 0
    fov = min((c[7] for c in shot.get("camera") or [[0] * 7 + [50]]), default=50)
    pixel = 2 * math.tan(math.radians(fov) / 2) / max(360, shot.get("height") or 1080)
    seen, n = set(), 0
    for o in objs:
        for s in getattr(o, "material_slots", ()):
            m = s.material
            if not m or m.name in seen or not m.node_tree:
                continue
            seen.add(m.name)
            nt = m.node_tree
            if NOT.search(m.name) or not any(x.type == "TEX_IMAGE" and x.image and ROAD.search(x.image.name) for x in nt.nodes):
                continue
            bs = next((x for x in nt.nodes if x.type == "BSDF_PRINCIPLED"), None)
            if bs is None or not bs.inputs["Base Color"].is_linked:
                continue
            gr = nt.nodes.new("ShaderNodeGroup")
            gr.node_tree = _group()
            for name in ("Base Color", "Roughness", "Normal"):
                a = bs.inputs[name]
                q = "Color" if name == "Base Color" else name
                if a.is_linked:
                    nt.links.new(a.links[0].from_socket, gr.inputs[q])
                elif name == "Normal":
                    nt.links.new(nt.nodes.new("ShaderNodeNewGeometry").outputs["Normal"], gr.inputs[q])
                else:
                    gr.inputs[q].default_value = a.default_value
                nt.links.new(gr.outputs[q], a)
            gr.inputs["Amount"].default_value, gr.inputs["Pixel"].default_value = k, pixel
            n += 1
    print(f"road up close: {n} materials", flush=True)
    return n
