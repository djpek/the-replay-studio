"""Top-down check of a track model's alignment with LMU replay data.

    blender -b --factory-startup --python tools/track_overlay.py -- \\
        track.glb "yaw=.. mirror_x=.. offset=x,y,z [scale=..]" out.png path1.csv [path2.csv ...]

Renders the track model from above (orthographic) with every car's driving
line drawn on top in bright colours, as one overview plus 6 close-ups at
the tightest corners, tiled into out.png.
"""
import math
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

a = sys.argv[sys.argv.index("--") + 1:]
glb, params, out, csvs = a[0], a[1], a[2], a[3:]
kv = dict(re.findall(r"(\w+)=([^\s]+)", params))
yaw = math.radians(float(kv.get("yaw", 0)))
mirror = kv.get("mirror_x", "0") == "1"
off = [float(v) for v in kv.get("offset", "0,0,0").split(",")]
scale = float(kv.get("scale", 1))

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=glb)
root = bpy.data.objects.new("track", None)
bpy.context.scene.collection.objects.link(root)
for o in bpy.data.objects:
    if o not in before and o.parent is None and o != root:
        o.parent = root
# Bevy transform -> Blender: Bevy (x,y,z) = Blender (x,-z... ) we use cv()
root.location = Vector((off[0], -off[2], off[1]))
root.rotation_mode = "QUATERNION"
root.rotation_quaternion = Quaternion((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)))
root.scale = (-scale if mirror else scale, scale, scale)
# Hide tall stuff (trees/buildings) so the road is visible from above.
for o in bpy.data.objects:
    if o.type == "MESH":
        for s in o.material_slots:
            n = (s.material.name if s.material else "").lower()
            if any(k in n for k in ("tree", "bush", "leaf", "branch", "bark", "foliage", "3dgrass", "gblades", "crowd")):
                o.hide_render = True

colors = [(1, 0.1, 0.8, 1), (0, 1, 1, 1), (1, 1, 0, 1), (0.3, 1, 0.2, 1)]
paths = []
for i, c in enumerate(csvs):
    d = np.loadtxt(c, delimiter=",", skiprows=1, ndmin=2)
    if len(d) < 10:
        continue
    pts = np.c_[d[:, 1], d[:, 3], d[:, 2] + 0.6]  # LMU (x,y,z) -> Blender (x, z_lmu, y+lift)
    # LMU z -> Bevy -z -> Blender y = -(-z) = z
    pts = pts[::5]
    jump = np.r_[True, np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1) > 30]
    curve = bpy.data.curves.new(f"path{i}", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.35
    seg = []
    for k, p in enumerate(pts):
        if jump[k] and len(seg) > 2:
            sp = curve.splines.new("POLY")
            sp.points.add(len(seg) - 1)
            for j, q in enumerate(seg):
                sp.points[j].co = (q[0], q[1], q[2], 1)
            seg = []
        seg.append(p)
    if len(seg) > 2:
        sp = curve.splines.new("POLY")
        sp.points.add(len(seg) - 1)
        for j, q in enumerate(seg):
            sp.points[j].co = (q[0], q[1], q[2], 1)
    ob = bpy.data.objects.new(f"path{i}", curve)
    m = bpy.data.materials.new(f"pm{i}")
    m.use_nodes = True
    em = m.node_tree.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = colors[i % len(colors)]
    em.inputs["Strength"].default_value = 3
    m.node_tree.links.new(em.outputs[0], m.node_tree.nodes["Material Output"].inputs[0])
    curve.materials.append(m)
    bpy.context.scene.collection.objects.link(ob)
    paths.append(pts)

sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE"
sc.eevee.taa_render_samples = 4
sc.render.resolution_x = sc.render.resolution_y = 640
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.5
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3
sc.collection.objects.link(sun)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.clip_end = 5000
sc.collection.objects.link(cam)
sc.camera = cam

allp = np.concatenate(paths)
views = [(allp[:, :2].mean(0), float(np.ptp(allp[:, :2], axis=0).max()) * 1.1, np.median(allp[:, 2]))]
# tightest corners of the first path
p = paths[0][:, :2]
h = np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0]))
turn = np.abs(np.angle(np.exp(1j * (h[8:] - h[:-8]))))
picked = []
for idx in np.argsort(-turn):
    c = p[idx + 4]
    if all(np.linalg.norm(c - q) > 150 for q in picked):
        picked.append(c)
        views.append((c, 90.0, paths[0][idx + 4, 2]))
    if len(views) >= 7:
        break
tiles = []
for k, (c, size, z) in enumerate(views):
    cam.data.ortho_scale = size
    cam.location = (c[0], c[1], z + 500)
    sc.render.filepath = f"/tmp/overlay_{k}.png"
    bpy.ops.render.render(write_still=True)
    tiles.append(sc.render.filepath)
print("TILES", " ".join(tiles))
