"""Low-poly LODs of the Poly Haven trees in models/pbr/models.

For every tree variant (each file holds a, b, c):
  lod0  renders       ~LOD0_FACES faces, 2k textures
  lod1  viewport near ~LOD1_FACES faces, 1k textures
  lod2  viewport far  two crossed cutout cards (4 faces), baked 512x1024 picture

Leaves are cards with an alpha cutout; collapsing them shreds them, so leaf
clusters (mesh islands) are dropped at random and the kept ones scaled up to
keep the canopy's coverage (geometry nodes), then lightly decimated. Bark and
trunks use plain collapse decimation.

Writes models/pbr/trees/<variant>_lod{0,1,2}.glb and trees.json
(variant -> height, width, kind, files).

blender -b --factory-startup --python tools/build_tree_lods.py [-- only_this_file_stem]
"""
import bpy, os, sys, glob, json, math
from mathutils import Vector

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pbr")
SRC = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "trees")
LOD_FACES = {0: int(os.environ.get("LOD0_FACES", "150000")), 1: int(os.environ.get("LOD1_FACES", "12000"))}
TEX_RES = {0: 2048, 1: 512}
SKIP = ("pine_roots", "dead_tree_trunk")          # ground clutter, not trees
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def is_leaf(mat):
    if not mat or not mat.use_nodes:
        return False
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED" and n.inputs["Alpha"].is_linked:
            return True
    return False


def thin_group():
    ng = bpy.data.node_groups.get("lod_thin")
    if ng:
        return ng
    ng = bpy.data.node_groups.new("lod_thin", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s = ng.interface.new_socket("Drop", in_out="INPUT", socket_type="NodeSocketFloat")
    s = ng.interface.new_socket("Scale", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    isl = N("GeometryNodeInputMeshIsland")
    rv = N("FunctionNodeRandomValue")
    rv.data_type = "BOOLEAN"
    L(isl.outputs["Island Index"], rv.inputs["ID"])
    prob = [i for i in rv.inputs if i.name == "Probability" and i.enabled][0]
    L(gi.outputs["Drop"], prob)
    dg = N("GeometryNodeDeleteGeometry")
    dg.domain = "FACE"
    L(gi.outputs["Geometry"], dg.inputs["Geometry"])
    L([o for o in rv.outputs if o.type == "BOOLEAN"][0], dg.inputs["Selection"])
    se = N("GeometryNodeScaleElements")
    se.domain = "FACE"
    L(dg.outputs["Geometry"], se.inputs["Geometry"])
    L(gi.outputs["Scale"], se.inputs["Scale"])
    L(se.outputs["Geometry"], go.inputs["Geometry"])
    return ng


def apply_mods(o):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    for m in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def split_by_material(o):
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")
    return list(bpy.context.selected_objects)


def faces(objs):
    return sum(len(o.data.polygons) for o in objs)


def make_lod(src, target):
    """Copy of the variant reduced to about 'target' faces (one joined object)."""
    parts = []
    for p in src:
        c = p.copy()
        c.data = p.data.copy()
        bpy.context.scene.collection.objects.link(c)
        parts.append(c)
    leaves = [p for p in parts if is_leaf(p.active_material)]
    wood = [p for p in parts if p not in leaves]
    lf, wf = faces(leaves), faces(wood)
    total = lf + wf
    if total > target:
        # leaves get 75% of the budget, wood the rest
        lt, wt = target * 0.75, target * 0.25
        if lf < lt:
            wt += lt - lf
        if wf < wt:
            lt += wt - wf
        if lf > lt:
            keep = max(0.02, lt / lf)
            # drop clusters first (up to 85%); collapse the rest a bit if still over
            k_isl = max(keep, 0.15)
            ng = thin_group()
            for i in ng.interface.items_tree:
                if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == "Drop":
                    i.default_value = 1.0 - k_isl
                if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == "Scale":
                    i.default_value = min(2.2, (1.0 / k_isl) ** 0.5)
            for p in leaves:
                mod = p.modifiers.new("thin", "NODES")
                mod.node_group = ng
                apply_mods(p)
            lf2 = faces(leaves)
            if lf2 > lt * 1.1:
                r = max(0.08, lt / lf2)
                for p in leaves:
                    d = p.modifiers.new("dec", "DECIMATE")
                    d.ratio = r
                    d.use_collapse_triangulate = True
                    apply_mods(p)
        if wf > wt:
            r = max(0.004, wt / wf)
            for p in wood:
                d = p.modifiers.new("dec", "DECIMATE")
                d.ratio = r
                apply_mods(p)
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def export(o, path, res):
    # textures down to 'res' for this LOD (copies, originals untouched)
    swaps = []
    for m in o.data.materials:
        if not m or not m.use_nodes:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and max(n.image.size) > res:
                key = f"{n.image.name}@{res}"
                im = bpy.data.images.get(key)
                if im is None:
                    im = n.image.copy()
                    im.name = key
                    w, h = n.image.size
                    s = res / max(w, h)
                    im.scale(max(1, int(w * s)), max(1, int(h * s)))
                swaps.append((n, n.image))
                n.image = im
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True,
                              export_image_format="AUTO", export_apply=True)
    for n, im in swaps:
        n.image = im


def bake_card(src, name, h, w):
    """Picture of the full tree from the side (alpha), on two crossed cards."""
    sc = bpy.context.scene
    keep_cam = sc.camera
    cd = bpy.data.cameras.new("bake")
    cd.type = "ORTHO"
    cd.ortho_scale = max(h, w * 2) * 1.02
    cam = bpy.data.objects.new("bake", cd)
    sc.collection.objects.link(cam)
    cam.location = (0, -100, h / 2)
    cam.rotation_euler = (math.radians(90), 0, 0)
    sc.camera = cam
    sun = bpy.data.lights.new("bs", "SUN")
    sun.energy = 2.5
    so = bpy.data.objects.new("bs", sun)
    sc.collection.objects.link(so)
    so.rotation_euler = (math.radians(60), 0, math.radians(20))
    sc.world = sc.world or bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.65, 0.7, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 24
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = 512, 1024
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 4
    png = os.path.join(OUT, f"{name}_card.png")
    sc.render.filepath = png
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    hidden = [o for o in sc.objects if o.type == "MESH" and o not in src]
    for o in hidden:
        o.hide_render = True
    bpy.ops.render.render(write_still=True)
    for o in hidden:
        o.hide_render = False
    bpy.data.objects.remove(cam)
    bpy.data.objects.remove(so)
    sc.camera = keep_cam
    # crossed cards, same size as the camera frame
    s = cd.ortho_scale
    cw, ch = s / 2, s
    v, f, uv = [], [], []
    for a in (0.0, math.pi / 2):
        ca, sa = math.cos(a), math.sin(a)
        b = len(v)
        for x, z, u, t in ((-cw / 2, 0, 0, 0), (cw / 2, 0, 1, 0), (cw / 2, ch, 1, 1), (-cw / 2, ch, 0, 1)):
            v.append((x * ca, x * sa, z + h / 2 - ch / 2))
            uv.append((u, t))
        f.append((b, b + 1, b + 2, b + 3))
    me = bpy.data.meshes.new(name + "_card")
    me.from_pydata(v, [], f)
    lay = me.uv_layers.new()
    for li, lp in enumerate(me.loops):
        lay.data[li].uv = uv[lp.vertex_index]
    m = bpy.data.materials.new(name + "_card")
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    tx = m.node_tree.nodes.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(png)
    m.node_tree.links.new(tx.outputs["Color"], bs.inputs["Base Color"])
    m.node_tree.links.new(tx.outputs["Alpha"], bs.inputs["Alpha"])
    bs.inputs["Roughness"].default_value = 0.9
    me.materials.append(m)
    o = bpy.data.objects.new(name + "_card", me)
    bpy.context.scene.collection.objects.link(o)
    return o


def main():
    os.makedirs(OUT, exist_ok=True)
    idx_path = os.path.join(OUT, "trees.json")
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    for f in sorted(glob.glob(os.path.join(SRC, "*", "*.gltf"))):
        stem = os.path.basename(os.path.dirname(f))
        if stem.startswith(SKIP) or (argv and stem not in argv):
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=f)
        groups = {}
        for o in bpy.context.scene.objects:
            if o.type == "MESH":
                key = o.name.replace("_LOD0", "")
                groups.setdefault(key, []).append(o)
        for key, objs in groups.items():
            # each variant at the origin, standing on z=0
            for o in objs:
                o.select_set(False)
            pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
            lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
            hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            ctr = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
            for o in objs:
                o.location -= ctr
                bpy.context.view_layer.update()
            # isolate the variant from the others in the same file
            others = [o for k2, ob in groups.items() if k2 != key for o in ob]
            for o in others:
                o.hide_render = True
                o.hide_viewport = True
            src_parts = []
            for o in objs:
                src_parts += split_by_material(o)
            h = hi.z - lo.z
            w = max(hi.x - lo.x, hi.y - lo.y)
            kind = "leafy" if "small" in stem or "leaves" in "".join(m.name for o in src_parts for m in o.data.materials if m) else "conifer"
            out = {"height": round(h, 2), "width": round(w, 2), "kind": kind, "src_faces": faces(src_parts)}
            for lod, target in LOD_FACES.items():
                o = make_lod(src_parts, target)
                o.name = f"{key}_lod{lod}"
                path = os.path.join(OUT, f"{key}_lod{lod}.glb")
                export(o, path, TEX_RES[lod])
                out[f"lod{lod}"] = os.path.basename(path)
                out[f"lod{lod}_faces"] = len(o.data.polygons)
                bpy.data.objects.remove(o)
            card = bake_card(src_parts, key, h, w)
            export(card, os.path.join(OUT, f"{key}_lod2.glb"), 512)
            out["lod2"] = f"{key}_lod2.glb"
            bpy.data.objects.remove(card)
            for o in src_parts:
                o.hide_render = True
                o.hide_viewport = True
            for o in others:
                o.hide_render = False
                o.hide_viewport = False
            idx[key] = out
            print("LOD", key, json.dumps(out), flush=True)
            json.dump(idx, open(idx_path, "w"), indent=1)


main()
