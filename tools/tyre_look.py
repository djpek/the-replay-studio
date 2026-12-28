"""The tyres LMU really has: Goodyear or Michelin lettering on the wall, one picture per compound, grooves on the wets
(models/lmu/tyres, made once out of the game's own files by tools/tyre_look.py itself).  Slicks come new, with the 2026 Michelin's
cells on the tread, and lose that as soon as they've been driven on.   LMU_TYRE_SET=S|M|H|W: the same on every car."""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import places  # noqa: E402
DIR = os.path.join(HERE, "..", "models", "lmu", "tyres")
SRC = os.path.expanduser(os.environ.get("LMU_CORE_CMAPS") or os.path.join(
    places.assets(), "analysis/sky_audit_2026-11-26/core_all_runtime_capture_2026-11-26/all_core_remaining/Vehicles/Cmaps"))
NAME = re.compile(r"^(LM10[01])_TIRE", re.I)


def convert(src=SRC, out=DIR):
    """the game's pictures -> colour, roughness (out of its alpha), normal. 00, 03, 06, 09 are soft, medium, hard, wet standing still"""
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    F = {f.lower(): os.path.join(src, f) for f in os.listdir(src)}
    for s in ("LM100", "LM101"):
        for i, c in ((0, "S"), (3, "M"), (6, "H"), (9, "W")):
            p = os.path.join(out, f"{s}_{c}")
            if os.path.exists(p + "_nm.jpg"):
                continue
            im = Image.open(F[f"{s}_tire_full_albr{i:02d}.dds".lower()]).convert("RGBA")
            im.convert("RGB").save(p + "_alb.jpg", quality=93, subsampling=0)
            im.getchannel("A").resize((2048, 2048), Image.LANCZOS).save(p + "_ro.jpg", quality=90)
            b = np.asarray(Image.open(F[f"{s}_tire_full_nm{i:02d}.dds".lower()]).convert("RGBA")).astype(np.float32)
            x, y = b[..., 0], b[..., 1]
            z = np.sqrt(np.clip(1 - (x / 127.5 - 1) ** 2 - (y / 127.5 - 1) ** 2, 0, 1)) * 127.5 + 127.5
            Image.fromarray(np.stack([x, y, z], -1).clip(0, 255).astype(np.uint8)).save(p + "_nm.jpg", quality=93, subsampling=0)


def compound(which, car, wet):
    c = os.environ.get("LMU_TYRE_SET")
    if c:
        return c.upper()[:1]
    if wet > .30:
        return "W"
    if which == "LM100":                                         # GT3 and LMP2 have one slick
        return "M"
    return "H"                                                   # (and the hypercars, says the garage screen in his telemetry: hard or wet)


def dress(objs, car, wet=0.0):
    """gives the plain black tyres of a car the game's pictures. Returns how many meshes got them"""
    import bpy
    if os.environ.get("LMU_TYRE_LOOK", "1") == "0":
        return 0
    if not os.path.exists(os.path.join(DIR, "LM101_W_nm.jpg")):
        try:
            convert()
        except Exception as e:  # noqa: BLE001
            print(f"tyre pictures: {type(e).__name__} {e}", flush=True)
            return 0
    n = 0
    for o in objs:
        if o.type != "MESH" or not o.data.uv_layers:
            continue
        for s in o.material_slots:
            k = s.material and NAME.match(s.material.name)
            if not k or s.material.get("lmu_tyre"):
                continue
            which = k[1].upper()
            c = compound(which, car, wet)
            nm = f"{which}_TIRE_{c}"
            m = bpy.data.materials.get(nm)
            if m is None:
                m = material(nm, os.path.join(DIR, f"{which}_{c}"), c == "W")
                m["lmu_tyre"], m["lmu_cells"] = c, int(which == "LM101" and c != "W")
            s.material = m
            n += 1
    return n


def material(name, base, wet):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    bs = nt.nodes["Principled BSDF"]
    bs.inputs["Specular IOR Level"].default_value = .42

    def tex(kind, colour):
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(base + kind + ".jpg", check_existing=True)
        t.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        t.interpolation = "Cubic"
        return t.outputs["Color"]
    L(tex("_alb", True), bs.inputs["Base Color"])
    r = N("ShaderNodeMapRange")                                  # its alpha goes from the smooth lettering to the dull rubber
    L(tex("_ro", False), r.inputs["Value"])
    r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = .40, .80
    L(r.outputs[0], bs.inputs["Roughness"])
    n = N("ShaderNodeNormalMap")
    n.inputs["Strength"].default_value = 1.7 if wet else 1.0
    L(tex("_nm", False), n.inputs["Color"])
    L(n.outputs[0], bs.inputs["Normal"])
    return m


def groups(m):
    return [x for x in m.node_tree.nodes if x.type == "GROUP" and x.node_tree and "New" in x.inputs] if m and m.node_tree else []


def frozen(o, new, amount):
    """a copy of the tyre o (its material is its own) that stays as new or as worn as this"""
    for s in o.material_slots:
        if not groups(s.material):
            continue
        c = s.material.copy()
        c.animation_data_clear()
        c.node_tree.animation_data_clear()
        s.link = "OBJECT"
        s.material = c
        for g in groups(c):
            g.inputs["New"].default_value, g.inputs["Amount"].default_value = new, amount


def changed(objs, at, off, over):
    """tyres of these meshes are swapped for new ones on frame `at`; from frame `off` on they're driven on, and `over` frames later nothing
    is left of the shine"""
    done = set()
    for o in objs:
        for s in getattr(o, "material_slots", ()):
            for g in groups(s.material):
                if g.as_pointer() in done:
                    continue
                done.add(g.as_pointer())
                a = g.inputs["Amount"].default_value
                for k, q in (("New", ((at - 1, 0.0), (at, 1.0), (off, 1.0), (off + over, 0.0))), ("Amount", ((at - 1, a), (at, 0.0), (off, 0.0), (off + over, .22)))):
                    for f, v in q:
                        g.inputs[k].default_value = v
                        g.inputs[k].keyframe_insert("default_value", frame=int(round(f)))
    return len(done)


if __name__ == "__main__":
    convert(*sys.argv[1:3])
