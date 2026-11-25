import bpy, bmesh, math
from mathutils import Vector, Matrix
src = "/home/dj-vryt/lmu-replay-studio/models/toyota-gr010/source/Toyota GR010 Hybrid.glb"
dst = "/home/dj-vryt/lmu-replay-studio/models/toyota-gr010/source/gr010_single.glb"
bpy.ops.import_scene.gltf(filepath=src)


def bbox(o):
    pts = [o.matrix_world @ Vector(b) for b in o.bound_box]
    return Vector([min(p[i] for p in pts) for i in range(3)]), Vector([max(p[i] for p in pts) for i in range(3)])


# 1. keep only the car at x~0 (a second copy sits ~3 m to the side)
for o in list(bpy.data.objects):
    if o.type == "MESH" and (sum(bbox(o), Vector()) / 2).x > 1.6:
        bpy.data.objects.remove(o, do_unlink=True)
# 2. the model is upside down: roll it 180 degrees about its length axis
flip = Matrix.Rotation(math.pi, 4, "Y")
for o in bpy.data.objects:
    if o.parent is None:
        o.matrix_world = flip @ o.matrix_world
bpy.context.view_layer.update()
rims = [o for o in bpy.data.objects if o.type == "MESH" and o.name.lower().startswith("rim part")]
ground = min(bbox(o)[0].z for o in rims)
print("ground z", ground)
# 3. remove the stray box under the car
removed = 0
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    bm = bmesh.new()
    bm.from_mesh(o.data)
    mw = o.matrix_world
    seen, kill = set(), []
    for v0 in bm.verts:
        if v0.index in seen:
            continue
        stack, island = [v0], []
        seen.add(v0.index)
        while stack:
            v = stack.pop()
            island.append(v)
            for e in v.link_edges:
                w = e.other_vert(v)
                if w.index not in seen:
                    seen.add(w.index)
                    stack.append(w)
        zs = [(mw @ v.co).z for v in island]
        if len(island) < 500 and min(zs) < ground - 0.15:
            kill.extend(island)
    if kill:
        bmesh.ops.delete(bm, geom=kill, context="VERTS")
        bm.to_mesh(o.data)
        removed += len(kill)
    bm.free()
print("removed verts", removed)
# 4. wheels on the ground
for o in bpy.data.objects:
    if o.parent is None:
        o.location.z -= ground
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_yup=True)
