"""Side-view check of car models against the studio's conventions.

    blender -b --factory-startup --python tools/car_sheet.py -- out_dir file.glb[:scale] ...

Each car is drawn with a floor at y=0 (glTF) and a red marker 3 m ahead on
glTF +Z (where the nose must point). Writes one PNG per car.
"""
import math
import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
out_dir, items = args[0], args[1:]
os.makedirs(out_dir, exist_ok=True)


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


for i, item in enumerate(items):
    path, _, sc = item.partition(":")
    scale = float(sc) if sc else 1.0
    clear()
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new("root", None)
    bpy.context.scene.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    root.scale = (scale, scale, scale)
    bpy.context.view_layer.update()
    # floor + nose marker (glTF +Z = Blender -Y)
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, 0))
    floor = bpy.context.active_object
    fm = bpy.data.materials.new("floor")
    fm.diffuse_color = (0.25, 0.25, 0.28, 1)
    floor.data.materials.append(fm)
    bpy.ops.mesh.primitive_cone_add(radius1=0.25, depth=0.6, location=(0, -3.2, 0.3), rotation=(math.radians(90), 0, 0))
    cone = bpy.context.active_object
    cm = bpy.data.materials.new("cone")
    cm.diffuse_color = (1, 0, 0, 1)
    cone.data.materials.append(cm)
    sc_ = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc_.collection.objects.link(cam)
    sc_.camera = cam
    # top-down, orthographic; glTF +Z (nose) points to the top of the image
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 7.5
    cam.location = (0, -0.4, 12)
    cam.rotation_euler = (0, 0, 0)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(45), 0, math.radians(60))
    sc_.collection.objects.link(sun)
    if sc_.world is None:
        sc_.world = bpy.data.worlds.new("w")
    sc_.world.use_nodes = True
    sc_.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    sc_.render.engine = "BLENDER_EEVEE"
    sc_.eevee.taa_render_samples = 8
    sc_.render.resolution_x, sc_.render.resolution_y = 300, 300
    name = os.path.basename(os.path.dirname(os.path.dirname(path))) or os.path.basename(path)
    sc_.render.filepath = os.path.join(out_dir, f"{i:02d}_{name}.png")
    bpy.ops.render.render(write_still=True)
    print("SHEET", sc_.render.filepath)
