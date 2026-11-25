"""Convert an FBX car/track model to .glb with Blender.

    blender -b --factory-startup --python tools/fbx_to_glb.py -- in.fbx out.glb

Textures next to the FBX (or in ../textures) are picked up by the FBX
importer and embedded in the glb.
"""
import os
import sys

import bpy

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.import_scene.fbx(filepath=src, use_image_search=True)
# Find missing textures in a sibling textures/ folder.
tex_dirs = [os.path.dirname(src), os.path.join(os.path.dirname(src), "..", "textures"), os.path.join(os.path.dirname(src), "textures")]
for img in bpy.data.images:
    if img.source == "FILE" and not os.path.exists(bpy.path.abspath(img.filepath)):
        name = os.path.basename(bpy.path.abspath(img.filepath).replace("\\", "/"))
        for d in tex_dirs:
            p = os.path.join(d, name)
            if os.path.exists(p):
                img.filepath = p
                break
# Sketchfab re-exports often name textures differently from materials
# ("EXT_CARPAINT" -> "ext_skin.png", "EXT_TIRES" -> "tyre_d.png"): match on
# the meaningful words, with a few synonyms, for materials missing a colour map.
import re

GENERIC = {"ext", "int", "color", "colour", "d", "diffuse", "albedo", "basecolor", "map", "tex", "texture", "mat", "material"}
SYN = {"carpaint": "skin", "paint": "skin", "body": "skin", "livery": "skin", "tires": "tyre", "tire": "tyre",
       "tyres": "tyre", "stter": "steer", "mechanicals": "mecanicals", "mecanicalsparts": "mecanicals"}


def words(name):
    name = re.sub(r"_\(\d+\)|\.\d{3}$", "", os.path.splitext(name.lower())[0])
    out = set()
    for w in re.split(r"[^a-z0-9]+", name):
        w = re.sub(r"\d+$", "", w)
        if w and w not in GENERIC:
            out.add(SYN.get(w, w))
    return out


files = {}
for d in tex_dirs:
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                files.setdefault(f, os.path.join(d, f))
fixed = 0
for mat in bpy.data.materials:
    if not mat.use_nodes:
        continue
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        continue
    lname = mat.name.lower()
    # converted models default everything to fully metallic -> grey mirrors
    if not bsdf.inputs["Metallic"].is_linked and not any(k in lname for k in ("chrome", "metal", "rim", "disc", "exhaust", "echap", "alu")):
        bsdf.inputs["Metallic"].default_value = 0.0
    link = next((l for l in mat.node_tree.links if l.to_socket == bsdf.inputs["Base Color"]), None)
    ok = link and link.from_node.type == "TEX_IMAGE" and link.from_node.image and os.path.exists(bpy.path.abspath(link.from_node.image.filepath))
    if ok:
        continue
    if "glass" in lname:
        continue
    mw = words(mat.name)
    full = re.sub(r"[^a-z0-9]", "", re.sub(r"\.\d{3}$", "", lname))
    best, score = None, 0
    for f, path in files.items():
        fw = words(f)
        common = mw & fw
        if not common:
            continue
        sc = len(common) / len(mw | fw)
        if "skin" in common or "tyre" in common or "carbon" in common:
            sc += 0.5
        if re.sub(r"[^a-z0-9]", "", re.sub(r"_\(\d+\)", "", os.path.splitext(f.lower())[0])) == full:
            sc += 0.3
        if sc > score:
            best, score = path, sc
    if not best or score < 0.3:
        continue
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(best, check_existing=True)
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    print(f"  {mat.name} <- {os.path.basename(best)}  ({score:.2f})")
    fixed += 1
print(f"textures matched by material name: {fixed}")
# Drop references to files that don't exist so the exporter doesn't choke.
for mat in bpy.data.materials:
    if mat.use_nodes:
        for n in list(mat.node_tree.nodes):
            if n.type == "TEX_IMAGE" and n.image and n.image.source == "FILE" and not os.path.exists(bpy.path.abspath(n.image.filepath)):
                mat.node_tree.nodes.remove(n)
missing = [i.name for i in bpy.data.images if i.source == "FILE" and not os.path.exists(bpy.path.abspath(i.filepath))]
print(f"objects: {len(bpy.data.objects)}, images: {len(bpy.data.images)}, missing textures: {len(missing)}")
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_yup=True, export_apply=True)
print("wrote", dst)
