"""Distance from the nearest road / run-off / pit surface on a 1 m grid, as a
16-bit image the render samples by world position (mowing stripes on the
trackside grass run parallel to the track).

Writes models/terrain/<track>_roaddist.png (value = metres * 300, so 0..218 m)
and <track>_roaddist.json {"x0", "y0", "cell", "nx", "ny", "scale"} (Blender X/Y).
python3 tools/road_distance.py Spa_2023
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tree_placements import load_glb, accessor, node_mat  # noqa: E402

M = os.path.join(HERE, "..", "models")
track = sys.argv[1]
CELL = 1.0
g, b, bin0 = load_glb(os.path.join(M, "lmu", "tracks", f"{track}.lite.glb"))
mats = [m.get("name", "") for m in g["materials"]]
tris = []


def walk(i, T):
    nd = g["nodes"][i]
    T = T @ node_mat(nd)
    if "mesh" in nd:
        for pr in g["meshes"][nd["mesh"]]["primitives"]:
            mn = mats[pr.get("material", 0)].upper()
            if mn.startswith(("ROAD", "RD", "PIT", "CONCIL", "RMBL", "CRETECURB", "DRAIN_CURB", "TRACK", "CONCPITROAD", "CONCRETEROAD", "CMWL_PITROAD", "RUMBLE", "KERB", "CURB")) and not mn.startswith("TRACKSIDE") and "indices" in pr:
                V = accessor(g, b, bin0, pr["attributes"]["POSITION"]).astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                I = accessor(g, b, bin0, pr["indices"]).ravel().astype(np.int64).reshape(-1, 3)
                XY = np.c_[V[:, 0], -V[:, 2]]
                tris.append(XY[I])
    for ch in nd.get("children", []):
        walk(ch, T)


for r in g["scenes"][g.get("scene", 0)]["nodes"]:
    walk(r, np.eye(4))
T = np.concatenate(tris)
lo, hi = T.reshape(-1, 2).min(0) - 250, T.reshape(-1, 2).max(0) + 250
nx, ny = int((hi[0] - lo[0]) / CELL) + 1, int((hi[1] - lo[1]) / CELL) + 1
img = Image.new("1", (nx, ny), 0)
dr = ImageDraw.Draw(img)
P = (T - lo) / CELL
for t in P:
    dr.polygon([tuple(p) for p in t], fill=1)
road = np.asarray(img, dtype=bool)
dist = ndi.distance_transform_edt(~road) * CELL
SCALE = 300.0
out = np.clip(dist * SCALE, 0, 65535).astype(np.uint16)
Image.fromarray(out).save(os.path.join(M, "terrain", f"{track}_roaddist.png"))
json.dump({"x0": float(lo[0]), "y0": float(lo[1]), "cell": CELL, "nx": nx, "ny": ny, "scale": SCALE},
          open(os.path.join(M, "terrain", f"{track}_roaddist.json"), "w"))
print(f"{track}: {len(T)} road triangles, {nx}x{ny} m distance map")
prev = (np.sin(dist / 4.5 * np.pi) > 0) & (dist < 40) & ~road
v = np.zeros((ny, nx, 3), np.uint8)
v[road] = 255
v[prev] = (60, 140, 60)
Image.fromarray(v[::-1][::4, ::4]).save(os.path.join(HERE, "..", "docs", "tmp_preview", "terrain", f"{track}_stripes.png"))
